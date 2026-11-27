use std::{
    fs::{self, File},
    path::{Component, Path, PathBuf},
};

use iree_runtime::Session;
use memmap2::Mmap;
use serde::{Deserialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use crate::{Backend, Error, InferenceDevice};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Manifest {
    pub schema_version: u32,
    pub model_id: String,
    pub default_dataset: String,
    pub vision: Vec<ModelBuild>,
    pub datasets: Vec<DatasetFiles>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelBuild {
    pub backend: Backend,
    os: PlatformFilter,
    arch: Option<PlatformFilter>,
    pub max_batch: std::num::NonZeroUsize,
    pub vmfb: Artifact,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PlatformFilter {
    One(String),
    Many(Vec<String>),
}

impl PlatformFilter {
    fn contains(&self, value: &str) -> bool {
        match self {
            Self::One(item) => item == value,
            Self::Many(items) => items.iter().any(|item| item == value),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DatasetFiles {
    pub id: String,
    pub embeddings: Artifact,
    pub labels: Artifact,
    pub hnsw: Artifact,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Artifact {
    path: PathBuf,
    sha256: String,
    /// The length in bytes, when the manifest records it.
    #[serde(default)]
    size: Option<u64>,
}

impl Manifest {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let manifest: Self = read_manifest(path)?;
        require_v1(path, manifest.schema_version)?;
        Ok(manifest)
    }

    pub fn select_vision(&self, path: &Path, backend: Backend) -> Result<&ModelBuild, Error> {
        ModelBuild::select(&self.vision, path, backend)
    }

    pub fn select_dataset(&self, path: &Path, id: Option<&str>) -> Result<&DatasetFiles, Error> {
        let id = id.unwrap_or(&self.default_dataset);
        let mut datasets = self.datasets.iter().filter(|dataset| dataset.id == id);
        let dataset = datasets.next().ok_or_else(|| {
            repository_error(path, format!("dataset {id:?} is missing from the manifest"))
        })?;
        if datasets.next().is_some() {
            return Err(repository_error(path, format!("duplicate dataset {id:?}")));
        }
        Ok(dataset)
    }
}

impl ModelBuild {
    pub fn select<'a>(
        builds: &'a [Self],
        path: &Path,
        backend: Backend,
    ) -> Result<&'a Self, Error> {
        let mut builds = builds.iter().filter(|build| {
            build.backend == backend
                && build.os.contains(std::env::consts::OS)
                && build
                    .arch
                    .as_ref()
                    .is_none_or(|arch| arch.contains(std::env::consts::ARCH))
        });
        let build = builds.next().ok_or_else(|| {
            repository_error(
                path,
                format!(
                    "no {backend:?} VMFB for {}-{}",
                    std::env::consts::OS,
                    std::env::consts::ARCH
                ),
            )
        })?;
        if builds.next().is_some() {
            return Err(repository_error(
                path,
                "multiple VMFBs match this backend and platform",
            ));
        }
        Ok(build)
    }

    /// Loads a batch-one build and checks the calling convention of `entry`.
    /// A GPU build must also export the `$async` form that GPU sessions call.
    pub fn load_batch_one(
        &self,
        device: &InferenceDevice,
        root: &Path,
        entry: &str,
        abi: &str,
    ) -> Result<Session, Error> {
        if self.max_batch.get() != 1 {
            return Err(Error::IncompatibleModel(format!(
                "{} requires batch one",
                self.vmfb.path.display()
            )));
        }
        let (path, verified) = self.vmfb.open(root)?;
        let load_error = |source| Error::LoadModel {
            path: path.clone(),
            source,
        };
        let session = Session::from_file(&device.device, &path).map_err(load_error)?;
        let function = session.lookup_function(entry).map_err(load_error)?;
        if function.calling_convention() != abi {
            return Err(Error::IncompatibleModel(format!(
                "unexpected calling convention for {entry} in {}",
                path.display()
            )));
        }
        if self.backend != Backend::Cpu {
            session.lookup_async_function(entry).map_err(load_error)?;
        }
        drop(verified);
        Ok(session)
    }
}

pub(crate) fn read_manifest<T: DeserializeOwned>(path: &Path) -> Result<T, Error> {
    let text = fs::read_to_string(path).map_err(|err| repository_error(path, err))?;
    toml::from_str(&text).map_err(|err| repository_error(path, err))
}

pub(crate) fn require_v1(path: &Path, version: u32) -> Result<(), Error> {
    if version != 1 {
        return Err(repository_error(
            path,
            "unsupported manifest schema version",
        ));
    }
    Ok(())
}

impl Artifact {
    pub fn open(&self, root: &Path) -> Result<(PathBuf, Mmap), Error> {
        if self.path.as_os_str().is_empty()
            || self
                .path
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(repository_error(
                root,
                format!("invalid artifact path {:?}", self.path),
            ));
        }
        let path = root.join(&self.path);
        let file = File::open(&path).map_err(|err| repository_error(&path, err))?;
        // SAFETY: a published bundle is immutable. Install another revision in
        // a new directory so a running process can keep its existing mappings.
        let contents = unsafe { Mmap::map(&file) }.map_err(|err| repository_error(&path, err))?;
        if self.size.is_some_and(|size| size != contents.len() as u64) {
            return Err(repository_error(
                &path,
                "the file size does not match the manifest",
            ));
        }
        let digest = format!("{:x}", Sha256::digest(&contents));
        if !digest.eq_ignore_ascii_case(&self.sha256) {
            return Err(repository_error(
                &path,
                "SHA-256 does not match the manifest",
            ));
        }
        Ok((path, contents))
    }
}

pub(crate) fn repository_error(path: &Path, reason: impl std::fmt::Display) -> Error {
    Error::Repository {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    }
}
