//! Finding and removing the bundle files that the settings no longer need.
//!
//! Only files that a known bundle manifest names are candidates, so licenses,
//! notes, and anything else in the cache stay where they are.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use lumi_config::{catalog, manifest};

use crate::{
    Error,
    capability::{self, Capability},
    settings::Settings,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Candidate {
    pub path: PathBuf,
    pub bytes: u64,
}

/// The files in the cache that the settings do not use.
pub fn candidates(settings: &Settings) -> Vec<Candidate> {
    candidates_with_config(settings, None)
}

/// A binary update can leave lumid.toml pinned to an older revision until apply.
pub fn candidates_with_config(
    settings: &Settings,
    current: Option<&lumi_config::Config>,
) -> Vec<Candidate> {
    let mut found = Vec::new();
    for bundle in catalog::BUNDLES {
        let dir = settings.cache_dir.join(bundle.id).join(bundle.revision);
        if current.is_some_and(|config| {
            config.models.iter().any(|model| {
                model.id == bundle.id
                    && model.revision == bundle.revision
                    && model.revision != crate::settings::revision(bundle.id)
            })
        }) {
            continue;
        }
        if !dir.is_dir() {
            continue;
        }
        // The installed manifest names the files on disk; a missing or
        // damaged one falls back on the manifest built into lumi.
        let Ok(files) = std::fs::read_to_string(dir.join("manifest.toml"))
            .ok()
            .and_then(|text| manifest::all_files(&text).ok())
            .map_or_else(|| manifest::all_files(bundle.manifest), Ok)
        else {
            continue;
        };
        let used = Capability::ALL
            .into_iter()
            .find(|capability| {
                settings.enabled(*capability) && settings.model_id(*capability) == bundle.id
            })
            .filter(|_| crate::settings::revision(bundle.id) == bundle.revision);
        let needed: HashSet<String> = used
            .map(|capability| {
                capability::required_files(
                    bundle.id,
                    settings.runtime,
                    settings.dataset(capability),
                )
                .into_iter()
                .map(|file| file.path)
                .collect()
            })
            .unwrap_or_default();
        for file in &files {
            if needed.contains(&file.path) {
                continue;
            }
            let path = dir.join(&file.path);
            for candidate in [path.clone(), part_path(&path)] {
                if let Ok(metadata) = std::fs::metadata(&candidate)
                    && metadata.is_file()
                {
                    found.push(Candidate {
                        path: candidate,
                        bytes: metadata.len(),
                    });
                }
            }
        }
        if used.is_none() {
            for name in ["manifest.toml", ".lumid-install.lock"] {
                let path = dir.join(name);
                if let Ok(metadata) = std::fs::metadata(&path) {
                    found.push(Candidate {
                        path,
                        bytes: metadata.len(),
                    });
                }
            }
        }
    }
    found
}

pub fn total(candidates: &[Candidate]) -> u64 {
    candidates.iter().map(|candidate| candidate.bytes).sum()
}

/// Removes the candidates, then the directories they leave empty inside the
/// cache.
pub fn remove(cache_dir: &Path, candidates: &[Candidate]) -> Result<u64, Error> {
    let mut removed = 0;
    for candidate in candidates {
        std::fs::remove_file(&candidate.path)
            .map_err(|source| Error::io(&candidate.path, source))?;
        removed += candidate.bytes;
        let mut dir = candidate.path.parent();
        while let Some(current) = dir {
            if current == cache_dir || !current.starts_with(cache_dir) {
                break;
            }
            if std::fs::remove_dir(current).is_err() {
                break;
            }
            dir = current.parent();
        }
    }
    Ok(removed)
}

fn part_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Region;
    use lumi_config::Backend;

    #[test]
    fn keeps_what_the_settings_use_and_unlisted_files() {
        let cache = std::env::temp_dir().join(format!("lumi-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let mut settings =
            Settings::defaults(Region::Other, Backend::Cpu, cache.clone(), "n".into());
        settings.capabilities.ocr.enabled = false;
        let write = |relative: &str| {
            let path = cache.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"x").unwrap();
            path
        };
        // Semantic analysis is on with the CPU runtime.
        let used = write("siglip2-base-patch16-224/v1/encoder/cpu.vmfb");
        let resumable = write("siglip2-base-patch16-224/v1/tokenizer.json.part");
        let other_backend = write("siglip2-base-patch16-224/v1/encoder/metal.vmfb");
        let license = write("siglip2-base-patch16-224/v1/SigLIP2-LICENSE");
        // OCR is off.
        let ocr = write("pp-ocrv6-tiny/v1/dictionary.txt");
        let ocr_manifest = write("pp-ocrv6-tiny/v1/manifest.toml");
        let ocr_part = write("pp-ocrv6-tiny/v1/encoder/det-800x800-cpu.vmfb.part");

        let mut pinned = settings.render();
        pinned.models[0].id = catalog::PP_OCRV6_TINY.into();
        pinned.models[0].revision = "v1".into();
        assert!(
            !candidates_with_config(&settings, Some(&pinned))
                .iter()
                .any(|c| c.path == ocr)
        );
        let found = candidates(&settings);
        let paths: HashSet<_> = found.iter().map(|c| c.path.clone()).collect();
        assert_eq!(
            paths,
            HashSet::from([other_backend, ocr.clone(), ocr_manifest, ocr_part])
        );
        assert_eq!(total(&found), 4);
        remove(&cache, &found).unwrap();
        assert!(used.exists() && resumable.exists() && license.exists());
        assert!(!cache.join("pp-ocrv6-tiny").exists());
        assert!(candidates(&settings).is_empty());
        std::fs::remove_dir_all(cache).unwrap();
    }
}
