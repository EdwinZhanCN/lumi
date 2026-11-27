//! The files that a bundle manifest requires on one platform.
//!
//! Every manifest lists its files as tables with a `path` and a `sha256`,
//! and an optional `size` in bytes. A table with a `backend` key is one build
//! of a component; an array of builds needs exactly the one that matches the
//! target. A top-level `datasets` array needs only the selected dataset.

use std::path::{Component, Path};

use toml::{Table, Value};

use crate::Backend;

/// The platform that runs a bundle.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub backend: Backend,
    /// An OS name as in [`std::env::consts::OS`].
    pub os: &'a str,
    /// An architecture name as in [`std::env::consts::ARCH`].
    pub arch: &'a str,
}

impl Target<'static> {
    /// The platform this process runs on.
    pub fn host(backend: Backend) -> Self {
        Self {
            backend,
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
}

/// One file of a bundle, relative to the directory of its manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FileRef {
    /// A relative path with `/` separators.
    pub path: String,
    pub sha256: String,
    pub size: Option<u64>,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("invalid manifest: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("{0}")]
    Invalid(String),
}

/// Lists the files that `target` needs from a manifest, with the manifest's
/// default dataset unless `dataset` names another.
pub fn required_files(
    manifest: &str,
    target: &Target<'_>,
    dataset: Option<&str>,
) -> Result<Vec<FileRef>, ManifestError> {
    let table: Table = toml::from_str(manifest)?;
    if table.get("schema_version").and_then(Value::as_integer) != Some(1) {
        return Err(invalid("unsupported manifest schema version"));
    }
    let dataset = dataset.or_else(|| table.get("default_dataset").and_then(Value::as_str));
    let mut files = Vec::new();
    let mut has_datasets = false;
    for (key, value) in &table {
        if key != "datasets" {
            collect(value, target, &mut files)?;
            continue;
        }
        has_datasets = true;
        let id = dataset.ok_or_else(|| invalid("the manifest has no default dataset"))?;
        let mut matching = value
            .as_array()
            .ok_or_else(|| invalid("datasets must be an array"))?
            .iter()
            .filter(|item| item.get("id").and_then(Value::as_str) == Some(id));
        let selected = matching
            .next()
            .ok_or_else(|| invalid(format!("dataset {id:?} is missing from the manifest")))?;
        if matching.next().is_some() {
            return Err(invalid(format!("duplicate dataset {id:?}")));
        }
        collect(selected, target, &mut files)?;
    }
    if !has_datasets && dataset.is_some() {
        return Err(invalid("the manifest has no datasets"));
    }
    Ok(files)
}

/// Lists every file that a manifest names, for any platform or dataset.
pub fn all_files(manifest: &str) -> Result<Vec<FileRef>, ManifestError> {
    fn walk(value: &Value, files: &mut Vec<FileRef>) -> Result<(), ManifestError> {
        match value {
            Value::Table(table) => {
                if let Some(file) = file_ref(table)? {
                    if !files.iter().any(|known| known.path == file.path) {
                        files.push(file);
                    }
                    return Ok(());
                }
                table.values().try_for_each(|value| walk(value, files))
            }
            Value::Array(items) => items.iter().try_for_each(|value| walk(value, files)),
            _ => Ok(()),
        }
    }
    let table: Table = toml::from_str(manifest)?;
    let mut files = Vec::new();
    walk(&Value::Table(table), &mut files)?;
    Ok(files)
}

fn collect(
    value: &Value,
    target: &Target<'_>,
    files: &mut Vec<FileRef>,
) -> Result<(), ManifestError> {
    match value {
        Value::Table(table) => {
            if let Some(file) = file_ref(table)? {
                if !files.iter().any(|known| known.path == file.path) {
                    files.push(file);
                }
                return Ok(());
            }
            for value in table.values() {
                collect(value, target, files)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            let builds = items
                .iter()
                .filter(|item| item.get("backend").is_some())
                .count();
            if builds == 0 {
                for item in items {
                    collect(item, target, files)?;
                }
                return Ok(());
            }
            if builds != items.len() {
                return Err(invalid("an array mixes builds with other entries"));
            }
            let mut selected = None;
            for item in items {
                if matches(item, target)? {
                    if selected.is_some() {
                        return Err(invalid(format!(
                            "multiple {} builds match {}-{}",
                            target.backend, target.os, target.arch
                        )));
                    }
                    selected = Some(item);
                }
            }
            let build = selected.ok_or_else(|| {
                invalid(format!(
                    "no {} build for {}-{}",
                    target.backend, target.os, target.arch
                ))
            })?;
            collect(build, target, files)
        }
        _ => Ok(()),
    }
}

fn file_ref(table: &Table) -> Result<Option<FileRef>, ManifestError> {
    let (Some(path), Some(sha256)) = (
        table.get("path").and_then(Value::as_str),
        table.get("sha256").and_then(Value::as_str),
    ) else {
        return Ok(None);
    };
    if path.is_empty()
        || path.contains('\\')
        || Path::new(path)
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(invalid(format!("invalid file path {path:?}")));
    }
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid(format!("invalid SHA-256 for {path}")));
    }
    let size = match table.get("size") {
        None => None,
        Some(value) => Some(
            value
                .as_integer()
                .and_then(|size| u64::try_from(size).ok())
                .ok_or_else(|| invalid(format!("invalid size for {path}")))?,
        ),
    };
    Ok(Some(FileRef {
        path: path.to_owned(),
        sha256: sha256.to_ascii_lowercase(),
        size,
    }))
}

fn matches(build: &Value, target: &Target<'_>) -> Result<bool, ManifestError> {
    let backend = build
        .get("backend")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("backend must be a string"))?;
    let os = build
        .get("os")
        .ok_or_else(|| invalid("a build has no os"))?;
    Ok(backend == target.backend.as_str()
        && contains(os, target.os)?
        && build
            .get("arch")
            .map_or(Ok(true), |arch| contains(arch, target.arch))?)
}

fn contains(filter: &Value, wanted: &str) -> Result<bool, ManifestError> {
    match filter {
        Value::String(value) => Ok(value == wanted),
        Value::Array(values) => Ok(values.iter().any(|value| value.as_str() == Some(wanted))),
        _ => Err(invalid(
            "os and arch must be a string or an array of strings",
        )),
    }
}

fn invalid(reason: impl Into<String>) -> ManifestError {
    ManifestError::Invalid(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "00de7304a338740a41d8caf4d4dddb548598f8fd8a90030959f707ff553485f7";

    fn target(backend: Backend, os: &'static str) -> Target<'static> {
        Target {
            backend,
            os,
            arch: "aarch64",
        }
    }

    fn manifest(body: &str) -> String {
        format!(
            "schema_version = 1\nmodel_id = \"m\"\n{}",
            body.replace("SHA", SHA)
        )
    }

    fn paths(files: &[FileRef]) -> Vec<&str> {
        files.iter().map(|file| file.path.as_str()).collect()
    }

    #[test]
    fn selects_the_build_for_the_target() {
        let text = manifest(
            r#"
tokenizer = { path = "tokenizer.json", sha256 = "SHA", size = 3 }

[[encoder]]
backend = "cpu"
os = ["macos", "linux"]
vmfb = { path = "encoder/cpu.vmfb", sha256 = "SHA", size = 10 }

[[encoder]]
backend = "metal"
os = "macos"
arch = "aarch64"
vmfb = { path = "encoder/metal.vmfb", sha256 = "SHA" }
"#,
        );
        let metal = required_files(&text, &target(Backend::Metal, "macos"), None).unwrap();
        assert_eq!(paths(&metal), ["encoder/metal.vmfb", "tokenizer.json"]);
        assert_eq!(metal[0].size, None);
        assert_eq!(metal[1].size, Some(3));
        let cpu = required_files(&text, &target(Backend::Cpu, "linux"), None).unwrap();
        assert_eq!(paths(&cpu), ["encoder/cpu.vmfb", "tokenizer.json"]);
        let error = required_files(&text, &target(Backend::Metal, "linux"), None).unwrap_err();
        assert_eq!(error.to_string(), "no metal build for linux-aarch64");
    }

    #[test]
    fn selects_one_build_per_nested_group() {
        let text = manifest(
            r#"
[[detector]]
width = 800
[[detector.builds]]
backend = "cpu"
os = "linux"
vmfb = { path = "det-800-cpu.vmfb", sha256 = "SHA" }
[[detector.builds]]
backend = "cuda"
os = "linux"
vmfb = { path = "det-800-cuda.vmfb", sha256 = "SHA" }

[[detector]]
width = 608
[[detector.builds]]
backend = "cpu"
os = "linux"
vmfb = { path = "det-608-cpu.vmfb", sha256 = "SHA" }
"#,
        );
        let files = required_files(&text, &target(Backend::Cpu, "linux"), None).unwrap();
        assert_eq!(paths(&files), ["det-800-cpu.vmfb", "det-608-cpu.vmfb"]);
        assert!(required_files(&text, &target(Backend::Cuda, "linux"), None).is_err());
    }

    #[test]
    fn selects_one_dataset() {
        let text = manifest(
            r#"
default_dataset = "core"

[[datasets]]
id = "core"
labels = { path = "datasets/core.json", sha256 = "SHA" }

[[datasets]]
id = "full"
labels = { path = "datasets/full.json", sha256 = "SHA" }
"#,
        );
        let cpu = target(Backend::Cpu, "linux");
        assert_eq!(
            paths(&required_files(&text, &cpu, None).unwrap()),
            ["datasets/core.json"]
        );
        assert_eq!(
            paths(&required_files(&text, &cpu, Some("full")).unwrap()),
            ["datasets/full.json"]
        );
        assert!(required_files(&text, &cpu, Some("other")).is_err());
        assert_eq!(
            paths(&all_files(&text).unwrap()),
            ["datasets/core.json", "datasets/full.json"]
        );
        let plain = manifest(r#"dictionary = { path = "d.txt", sha256 = "SHA" }"#);
        assert!(required_files(&plain, &cpu, Some("full")).is_err());
    }

    #[test]
    fn rejects_unsafe_paths_and_bad_values() {
        let cpu = target(Backend::Cpu, "linux");
        for body in [
            r#"f = { path = "../escape", sha256 = "SHA" }"#,
            r#"f = { path = "/abs", sha256 = "SHA" }"#,
            r#"f = { path = "a\\b", sha256 = "SHA" }"#,
            r#"f = { path = "", sha256 = "SHA" }"#,
            r#"f = { path = "f", sha256 = "abc" }"#,
            r#"f = { path = "f", sha256 = "SHA", size = -1 }"#,
        ] {
            assert!(
                required_files(&manifest(body), &cpu, None).is_err(),
                "{body}"
            );
        }
        assert!(required_files("schema_version = 2", &cpu, None).is_err());
    }
}
