//! Installs the bundle files that a configured model needs.
//!
//! A bundle lives in the directory of its `manifest.toml`. When the manifest
//! is missing, the node writes the copy built into it. Each missing file is
//! fetched into a `.part` file beside its destination, resumed with an HTTP
//! range after an interruption, checked against its SHA-256, and then renamed
//! into place, so a file at its final path is always complete.

use std::{
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
    time::Duration,
};

use lumi_config::{
    ConfiguredModel, Download, catalog,
    manifest::{self, FileRef, Target},
};
use reqwest::{StatusCode, header};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncWriteExt, BufWriter};

/// The Hugging Face account that publishes Lumi bundles. A bundle file is at
/// `<id>/<revision>/<path>` in the repository `<id>`, tagged `<revision>`.
pub const ORGANIZATION: &str = "edvv1n";
/// The lock that keeps two processes from installing one bundle at a time.
const LOCK_FILE: &str = ".lumid-install.lock";
const ATTEMPTS: u32 = 4;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// The longest wait for the next bytes of a response.
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const WRITE_BUFFER: usize = 1 << 20;

/// Receives the progress of one model's installation.
pub trait Observer: Sync {
    /// Reports the bytes of the bundle on disk so far, out of `total` when
    /// the manifest records every file size.
    fn progress(&self, done: u64, total: Option<u64>);
    fn warn(&self, message: String);
    /// Whether the node is stopping, which cancels the installation.
    fn stopping(&self) -> bool;
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{0}")]
    Bundle(String),
    #[error("another process is installing the bundle in {0}")]
    Busy(PathBuf),
    #[error("download of {url} failed: {reason}")]
    Http {
        url: String,
        reason: String,
        retry: bool,
    },
    #[error("{0} does not match the SHA-256 in the manifest")]
    Checksum(PathBuf),
    #[error("the node stopped")]
    Stopped,
}

impl Error {
    fn retry(&self) -> bool {
        match self {
            Self::Http { retry, .. } => *retry,
            Self::Checksum(_) => true,
            _ => false,
        }
    }
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub struct Downloader {
    client: reqwest::Client,
    base_url: String,
    /// The wait before the first retry, which doubles with each retry.
    retry_delay: Duration,
}

impl Downloader {
    pub fn new(download: &Download) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .user_agent(concat!("lumid/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self {
            client,
            base_url: download.base_url().to_owned(),
            retry_delay: Duration::from_secs(1),
        })
    }

    pub fn url(&self, model: &ConfiguredModel, file: &FileRef) -> String {
        let revision = encode(&model.revision);
        format!(
            "{}/{ORGANIZATION}/{}/resolve/{revision}/{revision}/{}",
            self.base_url,
            encode(&model.id),
            encode(&file.path)
        )
    }

    /// Fetches one file to `target` and returns its length.
    async fn fetch(
        &self,
        model: &ConfiguredModel,
        file: &FileRef,
        target: &Path,
        observer: &dyn Observer,
        on_bytes: &(dyn Fn(u64) + Sync),
    ) -> Result<u64, Error> {
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(io(parent))?;
        }
        let part = part_path(target);
        let url = self.url(model, file);
        let mut attempt = 1;
        loop {
            match self.attempt(&url, file, &part, observer, on_bytes).await {
                Ok(length) => {
                    tokio::fs::rename(&part, target).await.map_err(io(target))?;
                    return Ok(length);
                }
                Err(err) if err.retry() && attempt < ATTEMPTS => {
                    let delay = self.retry_delay * 2u32.pow(attempt - 1);
                    observer.warn(format!("{err}; retrying in {}s", delay.as_secs()));
                    tokio::time::sleep(delay).await;
                    attempt += 1;
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Makes one request for the rest of a file and checks the result.
    async fn attempt(
        &self,
        url: &str,
        file: &FileRef,
        part: &Path,
        observer: &dyn Observer,
        on_bytes: &(dyn Fn(u64) + Sync),
    ) -> Result<u64, Error> {
        let mut offset = match tokio::fs::metadata(part).await {
            Ok(metadata) => metadata.len(),
            Err(err) if err.kind() == ErrorKind::NotFound => 0,
            Err(err) => return Err(io(part)(err)),
        };
        if file.size.is_some_and(|size| offset > size) {
            offset = 0;
        }
        let mut hasher = if offset > 0 {
            hash_prefix(part, offset).await?
        } else {
            Sha256::new()
        };
        if file.size == Some(offset) && offset > 0 {
            return finish(part, file, hasher, offset).await;
        }
        let http = |reason: String, retry: bool| Error::Http {
            url: url.to_owned(),
            reason,
            retry,
        };
        let mut request = self.client.get(url);
        if offset > 0 {
            request = request.header(header::RANGE, format!("bytes={offset}-"));
        }
        let mut response = request
            .send()
            .await
            .map_err(|err| http(error_chain(&err), true))?;
        let append = match response.status() {
            StatusCode::PARTIAL_CONTENT if offset > 0 => {
                let range = response
                    .headers()
                    .get(header::CONTENT_RANGE)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default();
                if !range.starts_with(&format!("bytes {offset}-")) {
                    remove(part).await?;
                    return Err(http(format!("unexpected content range {range:?}"), true));
                }
                true
            }
            StatusCode::OK => false,
            StatusCode::RANGE_NOT_SATISFIABLE => {
                remove(part).await?;
                return Err(http("the partial download is invalid".into(), true));
            }
            status => {
                let retry = status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS;
                return Err(http(format!("HTTP {status}"), retry));
            }
        };
        if !append {
            offset = 0;
            hasher = Sha256::new();
        }
        let output = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(part)
            .await
            .map_err(io(part))?;
        let mut output = BufWriter::with_capacity(WRITE_BUFFER, output);
        let mut written = offset;
        on_bytes(written);
        loop {
            if observer.stopping() {
                output.flush().await.map_err(io(part))?;
                return Err(Error::Stopped);
            }
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(err) => {
                    output.flush().await.map_err(io(part))?;
                    return Err(http(error_chain(&err), true));
                }
            };
            hasher.update(&chunk);
            output.write_all(&chunk).await.map_err(io(part))?;
            written += chunk.len() as u64;
            if file.size.is_some_and(|size| written > size) {
                drop(output);
                remove(part).await?;
                return Err(http(
                    "the server sent more bytes than the manifest records".into(),
                    true,
                ));
            }
            on_bytes(written);
        }
        output.flush().await.map_err(io(part))?;
        output.into_inner().sync_all().await.map_err(io(part))?;
        if file.size.is_some_and(|size| written != size) {
            return Err(http("the response ended early".into(), true));
        }
        finish(part, file, hasher, written).await
    }
}

/// Makes sure that every file `model` needs is on disk.
pub async fn ensure(
    model: &ConfiguredModel,
    downloader: Option<&Downloader>,
    observer: &dyn Observer,
) -> Result<(), Error> {
    let manifest_path = &model.manifest;
    let root = manifest_path.parent().ok_or_else(|| {
        Error::Bundle(format!(
            "{} has no parent directory",
            manifest_path.display()
        ))
    })?;
    let text = match tokio::fs::read_to_string(manifest_path).await {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            let bundle = catalog::bundle(&model.id, &model.revision).ok_or_else(|| {
                Error::Bundle(format!(
                    "{} is missing, and {} revision {} is not a bundle that lumid can install",
                    manifest_path.display(),
                    model.id,
                    model.revision
                ))
            })?;
            if downloader.is_none() {
                return Err(Error::Bundle(format!(
                    "{} is missing; add a [download] section to install the bundle",
                    manifest_path.display()
                )));
            }
            write_atomic(manifest_path, bundle.manifest.as_bytes()).await?;
            bundle.manifest.to_owned()
        }
        Err(err) => return Err(io(manifest_path)(err)),
    };
    let files = manifest::required_files(
        &text,
        &Target::host(model.backend),
        model.dataset.as_deref(),
    )
    .map_err(|err| Error::Bundle(format!("{}: {err}", manifest_path.display())))?;
    let total = files.iter().map(|file| file.size).sum::<Option<u64>>();
    let mut done = 0;
    let mut missing = Vec::new();
    for file in files {
        let target = root.join(&file.path);
        match tokio::fs::metadata(&target).await {
            Ok(metadata)
                if metadata.is_file() && file.size.is_none_or(|size| size == metadata.len()) =>
            {
                done += metadata.len();
            }
            Ok(_) => missing.push((file, target)),
            Err(err) if err.kind() == ErrorKind::NotFound => missing.push((file, target)),
            Err(err) => return Err(io(&target)(err)),
        }
    }
    let Some((first, _)) = missing.first() else {
        return Ok(());
    };
    let Some(downloader) = downloader else {
        return Err(Error::Bundle(format!(
            "{} of the bundle files in {} are missing or incomplete, such as {}; \
             add a [download] section to install them",
            missing.len(),
            root.display(),
            first.path
        )));
    };
    let _lock = lock(root)?;
    observer.progress(done, total);
    for (file, target) in &missing {
        if observer.stopping() {
            return Err(Error::Stopped);
        }
        if let Some(length) = reuse_cached(model, root, file, target).await? {
            done += length;
            observer.progress(done, total);
            continue;
        }
        let on_bytes = |bytes| observer.progress(done + bytes, total);
        done += downloader
            .fetch(model, file, target, observer, &on_bytes)
            .await?;
    }
    observer.progress(done, total);
    Ok(())
}

/// Only look in sibling revisions of a standard cache directory. Verify the
/// copied bytes before publishing and keep interrupted HTTP downloads intact.
async fn reuse_cached(
    model: &ConfiguredModel,
    root: &Path,
    file: &FileRef,
    target: &Path,
) -> Result<Option<u64>, Error> {
    let (Some(parent), Some(size)) = (root.parent(), file.size) else {
        return Ok(None);
    };
    if root.file_name() != Some(model.revision.as_ref())
        || parent.file_name() != Some(model.id.as_ref())
    {
        return Ok(None);
    }
    for old in catalog::previous(&model.id, &model.revision) {
        let source = parent.join(old.revision).join(&file.path);
        if !tokio::fs::symlink_metadata(&source)
            .await
            .is_ok_and(|m| m.is_file() && m.len() == size)
        {
            continue;
        }
        let dir = target.parent().expect("bundle files have a parent");
        tokio::fs::create_dir_all(dir).await.map_err(io(dir))?;
        let tmp = dir.join(format!(".reuse-{}", uuid::Uuid::new_v4()));
        let valid = matches!(tokio::fs::copy(&source, &tmp).await, Ok(n) if n==size)
            && hash_prefix(&tmp, size)
                .await
                .is_ok_and(|h| format!("{:x}", h.finalize()) == file.sha256);
        if !valid {
            remove(&tmp).await?;
            continue;
        }
        if let Err(err) = tokio::fs::rename(&tmp, target).await {
            remove(&tmp).await?;
            return Err(io(target)(err));
        }
        remove(&part_path(target)).await?;
        return Ok(Some(size));
    }
    Ok(None)
}

/// Takes the install lock of a bundle directory for as long as the returned
/// file is open.
fn lock(root: &Path) -> Result<std::fs::File, Error> {
    std::fs::create_dir_all(root).map_err(io(root))?;
    let path = root.join(LOCK_FILE);
    let file = std::fs::File::create(&path).map_err(io(&path))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => Err(Error::Busy(root.to_path_buf())),
        Err(std::fs::TryLockError::Error(err)) => Err(io(&path)(err)),
    }
}

async fn finish(part: &Path, file: &FileRef, hasher: Sha256, length: u64) -> Result<u64, Error> {
    let digest = format!("{:x}", hasher.finalize());
    if digest != file.sha256 {
        remove(part).await?;
        return Err(Error::Checksum(PathBuf::from(&file.path)));
    }
    Ok(length)
}

/// Hashes the first `length` bytes of a partial download.
async fn hash_prefix(part: &Path, length: u64) -> Result<Sha256, Error> {
    let path = part.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut hasher = Sha256::new();
        let mut reader = std::fs::File::open(&path).map_err(io(&path))?.take(length);
        let mut buffer = vec![0; 1 << 20];
        loop {
            let read = reader.read(&mut buffer).map_err(io(&path))?;
            if read == 0 {
                return Ok(hasher);
            }
            hasher.update(&buffer[..read]);
        }
    })
    .await
    .map_err(|err| Error::Bundle(format!("hashing {} failed: {err}", part.display())))?
}

async fn write_atomic(path: &Path, contents: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(io(parent))?;
    }
    let temporary = part_path(path);
    tokio::fs::write(&temporary, contents)
        .await
        .map_err(io(&temporary))?;
    tokio::fs::rename(&temporary, path).await.map_err(io(path))
}

async fn remove(path: &Path) -> Result<(), Error> {
    match tokio::fs::remove_file(path).await {
        Err(err) if err.kind() != ErrorKind::NotFound => Err(io(path)(err)),
        _ => Ok(()),
    }
}

fn part_path(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    target.with_file_name(name)
}

/// Percent-encodes everything in a URL path except unreserved characters and
/// `/`.
fn encode(path: &str) -> String {
    let mut encoded = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

/// An error with its causes, which carry the useful detail of a request or
/// inference runtime error.
pub(crate) fn error_chain(err: &dyn std::error::Error) -> String {
    let mut message = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

#[cfg(test)]
mod tests;
