//! `lumi update`: downloads a release from the site that the installer uses
//! and replaces lumi and lumid with it.
//!
//! The site serves `/latest` (the newest tag) and
//! `/download/<tag>/lumi-<target>.tar.gz` (`.zip` on Windows), each archive
//! with a `.sha256` beside it. An archive holds `lumi-<target>/lumi` and
//! `lumi-<target>/lumid`.

use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use semver::Version;
use sha2::{Digest, Sha256};

use crate::{Error, daemon};

/// Overrides the download site, as it does for the installer.
pub const BASE_ENV: &str = "LUMI_DOWNLOAD_BASE";
pub const DEFAULT_BASE: &str = "https://lumi.lumilio.org";
/// The target this lumi was built for, which names its release asset.
pub const TARGET: &str = env!("LUMI_TARGET");
pub const BINARIES: [&str; 2] = ["lumid", "lumi"];

pub fn base_url() -> String {
    std::env::var(BASE_ENV)
        .ok()
        .map(|base| base.trim().trim_end_matches('/').to_owned())
        .filter(|base| !base.is_empty())
        .unwrap_or_else(|| DEFAULT_BASE.to_owned())
}

pub fn asset_name(target: &str) -> String {
    if target.contains("windows") {
        format!("lumi-{target}.zip")
    } else {
        format!("lumi-{target}.tar.gz")
    }
}

/// A binary's file name on this platform.
pub fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// The tag for a version that the user typed, with or without the `v`.
pub fn tag(version: &str) -> Result<String, Error> {
    let version = version.trim();
    let tag = if version.starts_with('v') {
        version.to_owned()
    } else {
        format!("v{version}")
    };
    parse_tag(&tag)?;
    Ok(tag)
}

/// The version of a release tag such as `v0.1.1`.
pub fn parse_tag(tag: &str) -> Result<Version, Error> {
    tag.strip_prefix('v')
        .and_then(|version| Version::parse(version).ok())
        .ok_or_else(|| Error::Update(format!("{tag:?} is not a release tag such as v0.1.0")))
}

/// The version in the output of `<name> --version`, such as `lumid 0.1.0`.
fn parse_version_line(text: &str, name: &str) -> Option<Version> {
    let rest = text.trim().strip_prefix(name)?;
    Version::parse(rest.trim()).ok()
}

/// The version that a binary reports, or `None` when it does not run.
pub fn binary_version(path: &Path, name: &str) -> Option<Version> {
    run_version(path, name).ok()
}

/// The version that a binary reports, or why it reports none.
fn run_version(path: &Path, name: &str) -> Result<Version, String> {
    // A virus scanner may hold a binary that was just unpacked for a moment.
    let mut attempt = 1;
    let output = loop {
        match Command::new(path).arg("--version").output() {
            Ok(output) => break output,
            Err(_) if attempt < 5 && path.is_file() => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(err) => return Err(format!("{}: {err}", path.display())),
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        return Err(format!(
            "{} --version exited with {}: {}",
            path.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    parse_version_line(&stdout, name)
        .ok_or_else(|| format!("{} --version printed {:?}", path.display(), stdout.trim()))
}

/// What is installed: this lumi, and the lumid beside it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Installed {
    pub lumi: Version,
    pub lumid: Option<Version>,
}

/// Whether installing `release` changes anything. Without an explicit
/// version, only a newer release counts, so update never downgrades by
/// itself.
pub fn needed(installed: &Installed, release: &Version, explicit: bool) -> bool {
    let stale = |version: &Version| {
        if explicit {
            version != release
        } else {
            version < release
        }
    };
    stale(&installed.lumi) || installed.lumid.as_ref().is_none_or(stale)
}

/// The directory that holds lumi and lumid, and the files update keeps
/// beside them: `<binary>.new` while installing, `<binary>.old` until the
/// new one runs.
#[derive(Clone, Debug)]
pub struct Install {
    dir: PathBuf,
}

impl Install {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// The directory of the running lumi.
    pub fn current() -> Result<Self, Error> {
        if std::env::var_os(daemon::BINARY_ENV).is_some() {
            return Err(Error::Invalid(format!(
                "{} is set, so lumi does not manage that lumid; unset it to update",
                daemon::BINARY_ENV
            )));
        }
        let exe = std::env::current_exe().map_err(|source| Error::io("lumi", source))?;
        // Through a symlink, update the binaries it points at. (Windows would
        // return a \\?\ path, and lumi is not linked there.)
        #[cfg(unix)]
        let exe = exe.canonicalize().unwrap_or(exe);
        let dir = exe
            .parent()
            .ok_or_else(|| Error::Update(format!("{} has no directory", exe.display())))?;
        Ok(Self::new(dir.to_path_buf()))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(exe(name))
    }

    fn with_suffix(&self, name: &str, suffix: &str) -> PathBuf {
        self.dir.join(format!("{}.{suffix}", exe(name)))
    }

    pub fn installed(&self) -> Installed {
        Installed {
            lumi: Version::parse(env!("CARGO_PKG_VERSION")).expect("the crate version"),
            lumid: binary_version(&self.path("lumid"), "lumid"),
        }
    }

    /// Copies an unpacked binary into the directory as `<binary>.new`, so
    /// that moving it in is a rename on the same disk.
    pub fn stage(&self, name: &str, from: &Path) -> Result<(), Error> {
        let to = self.with_suffix(name, "new");
        std::fs::copy(from, &to).map_err(|source| Error::io(&to, source))?;
        Ok(())
    }

    /// Moves the installed binary aside as `<binary>.old` and the staged one
    /// in. A running executable can be renamed on every platform, though
    /// Windows cannot delete or overwrite it.
    pub fn swap(&self, name: &str) -> Result<(), Error> {
        let current = self.path(name);
        let old = self.with_suffix(name, "old");
        let new = self.with_suffix(name, "new");
        // An earlier update may have left one behind.
        let _ = std::fs::remove_file(&old);
        let had_current = current.exists();
        if had_current {
            std::fs::rename(&current, &old).map_err(|source| Error::io(&current, source))?;
        }
        if let Err(source) = std::fs::rename(&new, &current) {
            if had_current {
                let _ = std::fs::rename(&old, &current);
            }
            return Err(Error::io(&current, source));
        }
        Ok(())
    }

    /// Puts back the binary that [`swap`](Self::swap) moved aside.
    pub fn restore(&self, name: &str) -> Result<(), Error> {
        let current = self.path(name);
        let old = self.with_suffix(name, "old");
        std::fs::rename(&old, &current).map_err(|source| Error::io(&current, source))
    }

    /// Removes what update leaves behind. On Windows the `lumi.exe.old` of a
    /// running lumi stays until the next update.
    pub fn clean(&self) {
        for name in BINARIES {
            for suffix in ["old", "new"] {
                let _ = std::fs::remove_file(self.with_suffix(name, suffix));
            }
        }
    }
}

/// The download site.
pub struct Source {
    client: reqwest::Client,
    base: String,
}

/// A release that was downloaded, checked, and unpacked.
#[derive(Debug)]
pub struct Unpacked {
    /// The directory to remove once the binaries are installed.
    pub dir: PathBuf,
    pub lumi: PathBuf,
    pub lumid: PathBuf,
}

impl Source {
    pub fn new(base: String) -> Result<Self, Error> {
        // lumi has no other TLS clients, so a failure means a provider is
        // already installed.
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(60))
            .user_agent(concat!("lumi/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|err| Error::Update(format!("cannot set up downloads: {err}")))?;
        Ok(Self { client, base })
    }

    async fn get(&self, path: &str) -> Result<Vec<u8>, Error> {
        let url = format!("{}/{path}", self.base);
        let failed = |err: reqwest::Error| {
            // reqwest says only "error sending request"; the cause is below.
            let mut message = format!("cannot download {url}: {err}");
            let mut source = std::error::Error::source(&err);
            while let Some(cause) = source {
                message.push_str(&format!(": {cause}"));
                source = cause.source();
            }
            Error::Update(message)
        };
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(failed)?;
        Ok(response.bytes().await.map_err(failed)?.to_vec())
    }

    /// The newest release tag.
    pub async fn latest(&self) -> Result<String, Error> {
        let body = self.get("latest").await?;
        let tag = String::from_utf8_lossy(&body).trim().to_owned();
        parse_tag(&tag)?;
        Ok(tag)
    }

    /// Downloads the release asset of `target` into `dir`, checks its
    /// checksum, unpacks it, and checks that both binaries run and report
    /// the release's version.
    pub async fn fetch(&self, tag: &str, target: &str, dir: &Path) -> Result<Unpacked, Error> {
        let version = parse_tag(tag)?;
        let asset = asset_name(target);
        let archive = self.get(&format!("download/{tag}/{asset}")).await?;
        let checksum = self.get(&format!("download/{tag}/{asset}.sha256")).await?;
        verify(&archive, &checksum, &asset)?;

        let dir = dir.join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|source| Error::io(&dir, source))?;
        let path = dir.join(&asset);
        std::fs::write(&path, &archive).map_err(|source| Error::io(&path, source))?;
        let files = dir.join("files");
        std::fs::create_dir_all(&files).map_err(|source| Error::io(&files, source))?;
        unpack(&path, &files)?;
        let find = |name: &str| {
            find_file(&files, &exe(name), 3)
                .ok_or_else(|| Error::Update(format!("{asset} of {tag} holds no {}", exe(name))))
        };
        let unpacked = Unpacked {
            lumi: find("lumi")?,
            lumid: find("lumid")?,
            dir,
        };
        for (name, path) in [("lumi", &unpacked.lumi), ("lumid", &unpacked.lumid)] {
            match run_version(path, name) {
                Ok(found) if found == version => {}
                Ok(found) => {
                    return Err(Error::Update(format!(
                        "{asset} of {tag} holds {name} {found}"
                    )));
                }
                Err(reason) => {
                    return Err(Error::Update(format!(
                        "the {name} in {asset} of {tag} does not run here: {reason}"
                    )));
                }
            }
        }
        Ok(unpacked)
    }
}

/// Checks an archive against the first word of its `.sha256` file.
fn verify(archive: &[u8], checksum: &[u8], asset: &str) -> Result<(), Error> {
    let text = String::from_utf8_lossy(checksum);
    let expected = text.split_whitespace().next().unwrap_or_default();
    let actual = Sha256::digest(archive)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if expected.len() == 64 && expected.eq_ignore_ascii_case(&actual) {
        Ok(())
    } else {
        Err(Error::Update(format!(
            "the checksum of {asset} does not match; nothing was installed"
        )))
    }
}

/// The tar that unpacks a release. On Windows that is the bsdtar in
/// System32, which reads zip; a GNU tar earlier in `PATH`, such as Git's,
/// does not.
fn tar() -> Command {
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot")
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        Command::new(root.join("System32").join("tar.exe"))
    } else {
        Command::new("tar")
    }
}

fn unpack(archive: &Path, into: &Path) -> Result<(), Error> {
    let output = tar()
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .output()
        .map_err(|source| Error::io(archive, source))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(Error::Update(format!(
            "cannot unpack {}: {}",
            archive.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )))
    }
}

/// The first file named `name` in `dir`, looking `depth` directories down.
fn find_file(dir: &Path, name: &str, depth: usize) -> Option<PathBuf> {
    let path = dir.join(name);
    if path.is_file() {
        return Some(path);
    }
    if depth == 0 {
        return None;
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs.iter().find_map(|dir| find_file(dir, name, depth - 1))
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::collections::HashMap;

    #[cfg(unix)]
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    fn version(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("lumi-update-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tags_and_versions_parse() {
        assert_eq!(tag("0.1.1").unwrap(), "v0.1.1");
        assert_eq!(tag(" v0.2.0 ").unwrap(), "v0.2.0");
        assert!(tag("latest").is_err());
        assert_eq!(parse_tag("v1.2.3").unwrap(), version("1.2.3"));
        assert!(parse_tag("1.2.3").is_err());
        assert_eq!(
            parse_version_line("lumid 0.1.0\n", "lumid"),
            Some(version("0.1.0"))
        );
        assert_eq!(parse_version_line("lumi 0.1.0", "lumid"), None);
        assert_eq!(parse_version_line("lumid", "lumid"), None);
    }

    #[test]
    fn asset_names_follow_the_release() {
        assert_eq!(
            asset_name("aarch64-apple-darwin"),
            "lumi-aarch64-apple-darwin.tar.gz"
        );
        assert_eq!(
            asset_name("x86_64-pc-windows-msvc"),
            "lumi-x86_64-pc-windows-msvc.zip"
        );
    }

    #[test]
    fn only_newer_releases_are_needed_unless_asked() {
        let installed = |lumi, lumid: Option<&str>| Installed {
            lumi: version(lumi),
            lumid: lumid.map(version),
        };
        let current = installed("0.1.1", Some("0.1.1"));
        assert!(!needed(&current, &version("0.1.1"), false));
        assert!(needed(&current, &version("0.1.2"), false));
        assert!(!needed(&current, &version("0.1.0"), false));
        assert!(needed(&current, &version("0.1.0"), true));
        assert!(!needed(&current, &version("0.1.1"), true));
        // A lumid left behind, or none at all.
        assert!(needed(
            &installed("0.1.1", Some("0.1.0")),
            &version("0.1.1"),
            false
        ));
        assert!(needed(&installed("0.1.1", None), &version("0.1.1"), false));
    }

    #[test]
    fn checksums_must_match() {
        let archive = b"archive";
        let hash = "8b0f4d01d1d4dd2d2a3c3b3c8f7d6c0ce5e0cff4bb7de3bb23b9e92f43d7aa3c";
        let actual: String = Sha256::digest(archive)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        verify(archive, format!("{actual}  lumi.tar.gz\n").as_bytes(), "a").unwrap();
        verify(archive, actual.to_uppercase().as_bytes(), "a").unwrap();
        assert!(verify(archive, format!("{hash}  lumi.tar.gz").as_bytes(), "a").is_err());
        assert!(verify(archive, b"", "a").is_err());
    }

    #[test]
    fn swapping_keeps_the_old_binary_until_cleaned() {
        let dir = temp_dir("swap");
        let install = Install::new(dir.clone());
        std::fs::write(install.path("lumid"), "old").unwrap();
        let unpacked = dir.join("unpacked");
        std::fs::write(&unpacked, "new").unwrap();

        install.stage("lumid", &unpacked).unwrap();
        install.swap("lumid").unwrap();
        assert_eq!(
            std::fs::read_to_string(install.path("lumid")).unwrap(),
            "new"
        );
        install.restore("lumid").unwrap();
        assert_eq!(
            std::fs::read_to_string(install.path("lumid")).unwrap(),
            "old"
        );

        // A first install has nothing to move aside.
        install.stage("lumi", &unpacked).unwrap();
        install.swap("lumi").unwrap();
        assert_eq!(
            std::fs::read_to_string(install.path("lumi")).unwrap(),
            "new"
        );

        install.stage("lumid", &unpacked).unwrap();
        install.swap("lumid").unwrap();
        install.clean();
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, [exe("lumi"), exe("lumid"), "unpacked".into()]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_swap_leaves_the_installed_binary() {
        let dir = temp_dir("failed-swap");
        let install = Install::new(dir.clone());
        std::fs::write(install.path("lumid"), "old").unwrap();
        // Nothing was staged.
        assert!(install.swap("lumid").is_err());
        assert_eq!(
            std::fs::read_to_string(install.path("lumid")).unwrap(),
            "old"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A zip on Windows, as the release makes it there, and a gzipped tar
    /// elsewhere.
    #[test]
    fn unpacks_a_release_archive_and_finds_its_binaries() {
        let dir = temp_dir("unpack");
        let target = TARGET;
        let root = dir.join("build").join(format!("lumi-{target}"));
        std::fs::create_dir_all(&root).unwrap();
        for name in BINARIES {
            std::fs::write(root.join(exe(name)), name).unwrap();
        }
        let archive = dir.join(asset_name(target));
        let mut command = tar();
        if cfg!(windows) {
            command.arg("-a").arg("-cf");
        } else {
            command.arg("-czf");
        }
        let status = command
            .arg(&archive)
            .arg("-C")
            .arg(dir.join("build"))
            .arg(format!("lumi-{target}"))
            .status()
            .unwrap();
        assert!(status.success());

        let into = dir.join("files");
        std::fs::create_dir_all(&into).unwrap();
        unpack(&archive, &into).unwrap();
        for name in BINARIES {
            let found = find_file(&into, &exe(name), 3).unwrap();
            assert_eq!(std::fs::read_to_string(found).unwrap(), name);
        }
        assert_eq!(find_file(&into, "nothing", 3), None);
        assert!(unpack(&dir.join("missing.zip"), &into).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Serves `files` over HTTP until the test ends.
    #[cfg(unix)]
    async fn serve(files: HashMap<String, Vec<u8>>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut request = Vec::new();
                let mut buffer = [0; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    match stream.read(&mut buffer).await {
                        Ok(0) | Err(_) => break,
                        Ok(read) => request.extend_from_slice(&buffer[..read]),
                    }
                }
                let text = String::from_utf8_lossy(&request);
                let path = text.split_whitespace().nth(1).unwrap_or("/");
                let response = match files.get(path) {
                    Some(body) => {
                        let mut response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        response.extend_from_slice(body);
                        response
                    }
                    None => {
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_vec()
                    }
                };
                let _ = stream.write_all(&response).await;
            }
        });
        base
    }

    /// A release archive whose binaries are scripts that print `version`.
    #[cfg(unix)]
    fn release_archive(dir: &Path, target: &str, version: &str) -> Vec<u8> {
        use std::os::unix::fs::PermissionsExt;
        let root = dir.join(format!("lumi-{target}"));
        std::fs::create_dir_all(&root).unwrap();
        for name in BINARIES {
            let path = root.join(name);
            std::fs::write(&path, format!("#!/bin/sh\necho \"{name} {version}\"\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let archive = dir.join("release.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(dir)
            .arg(format!("lumi-{target}"))
            .status()
            .unwrap();
        assert!(status.success());
        std::fs::read(archive).unwrap()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn fetches_checks_and_unpacks_a_release() {
        let dir = temp_dir("fetch");
        let target = "x86_64-unknown-linux-gnu";
        let asset = asset_name(target);
        let archive = release_archive(&dir.join("build"), target, "0.9.0");
        let checksum: String = Sha256::digest(&archive)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let wrong = release_archive(&dir.join("wrong"), target, "0.8.0");
        let wrong_checksum: String = Sha256::digest(&wrong)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let files = HashMap::from([
            ("/latest".to_owned(), b"v0.9.0\n".to_vec()),
            (format!("/download/v0.9.0/{asset}"), archive.clone()),
            (
                format!("/download/v0.9.0/{asset}.sha256"),
                format!("{checksum}  {asset}\n").into_bytes(),
            ),
            // A checksum that does not match.
            (format!("/download/v0.8.0/{asset}"), archive),
            (
                format!("/download/v0.8.0/{asset}.sha256"),
                format!("{wrong_checksum}  {asset}\n").into_bytes(),
            ),
            // A release that holds other versions than its tag.
            (format!("/download/v0.7.0/{asset}"), wrong),
            (
                format!("/download/v0.7.0/{asset}.sha256"),
                format!("{wrong_checksum}  {asset}\n").into_bytes(),
            ),
        ]);
        let source = Source::new(serve(files).await).unwrap();

        assert_eq!(source.latest().await.unwrap(), "v0.9.0");
        let staging = dir.join("staging");
        let unpacked = source.fetch("v0.9.0", target, &staging).await.unwrap();
        assert_eq!(
            binary_version(&unpacked.lumid, "lumid"),
            Some(version("0.9.0"))
        );
        assert!(unpacked.lumi.is_file());

        let mismatch = source.fetch("v0.8.0", target, &staging).await.unwrap_err();
        assert!(mismatch.to_string().contains("checksum"), "{mismatch}");
        let other = source.fetch("v0.7.0", target, &staging).await.unwrap_err();
        assert!(other.to_string().contains("holds lumi 0.8.0"), "{other}");
        let missing = source.fetch("v0.6.0", target, &staging).await.unwrap_err();
        assert!(missing.to_string().contains("404"), "{missing}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
