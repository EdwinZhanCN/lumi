//! The models that Lumi serves and the bundle manifests built into it.

/// SigLIP 2 Base, patch 16, 224 × 224 images.
pub const SIGLIP2_BASE: &str = "siglip2-base-patch16-224";
/// SigLIP 2 SO400M, patch 14, 384 × 384 images.
pub const SIGLIP2_SO400M: &str = "siglip2-so400m-patch14-384";
/// YuNet face detection with SFace recognition.
pub const YUNET_SFACE: &str = "yunet-sface";
/// PP-OCRv6 tiny text detection and recognition.
pub const PP_OCRV6_TINY: &str = "pp-ocrv6-tiny";
/// BioCLIP 2 species classification.
pub const BIOCLIP_2: &str = "bioclip-2";

/// What the configuration needs to know about a model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelInfo {
    pub id: &'static str,
    /// The model produces vectors, so its configuration names an embedding
    /// space.
    pub embeds: bool,
    /// The model takes a label dataset.
    pub datasets: bool,
}

pub const MODELS: [ModelInfo; 5] = [
    ModelInfo {
        id: SIGLIP2_BASE,
        embeds: true,
        datasets: false,
    },
    ModelInfo {
        id: SIGLIP2_SO400M,
        embeds: true,
        datasets: false,
    },
    ModelInfo {
        id: YUNET_SFACE,
        embeds: true,
        datasets: false,
    },
    ModelInfo {
        id: PP_OCRV6_TINY,
        embeds: false,
        datasets: false,
    },
    ModelInfo {
        id: BIOCLIP_2,
        embeds: false,
        datasets: true,
    },
];

pub fn model(id: &str) -> Option<&'static ModelInfo> {
    MODELS.iter().find(|model| model.id == id)
}

/// A published model bundle whose manifest is built into Lumi.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bundle {
    pub id: &'static str,
    pub revision: &'static str,
    /// The text of the bundle's `manifest.toml`.
    pub manifest: &'static str,
}

/// List each model's revisions oldest first. Published entries remain immutable.
pub const BUNDLES: [Bundle; 6] = [
    Bundle {
        id: SIGLIP2_BASE,
        revision: "v1",
        manifest: include_str!("../../../model-repository/siglip2-base-v1.toml"),
    },
    Bundle {
        id: SIGLIP2_SO400M,
        revision: "v1",
        manifest: include_str!("../../../model-repository/siglip2-so400m-v1.toml"),
    },
    Bundle {
        id: YUNET_SFACE,
        revision: "v1",
        manifest: include_str!("../../../model-repository/yunet-sface-v1.toml"),
    },
    Bundle {
        id: PP_OCRV6_TINY,
        revision: "v1",
        manifest: include_str!("../../../model-repository/pp-ocrv6-tiny-v1.toml"),
    },
    Bundle {
        id: PP_OCRV6_TINY,
        revision: "v2",
        manifest: include_str!("../../../model-repository/pp-ocrv6-tiny-v2.toml"),
    },
    Bundle {
        id: BIOCLIP_2,
        revision: "v1",
        manifest: include_str!("../../../model-repository/bioclip-2-v1.toml"),
    },
];

pub fn latest(id: &str) -> Option<&'static Bundle> {
    BUNDLES.iter().rev().find(|bundle| bundle.id == id)
}

/// Earlier revisions of the same published bundle, newest first.
pub fn previous<'a>(id: &'a str, revision: &'a str) -> impl Iterator<Item = &'static Bundle> + 'a {
    BUNDLES
        .iter()
        .rev()
        .filter(move |b| b.id == id)
        .skip_while(move |b| b.revision != revision)
        .skip(1)
}

pub fn bundle(id: &str, revision: &str) -> Option<&'static Bundle> {
    BUNDLES
        .iter()
        .find(|bundle| bundle.id == id && bundle.revision == revision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, manifest};

    #[test]
    fn ocr_v2_changes_only_cuda_recognition() {
        let files =
            |rev| manifest::all_files(bundle(PP_OCRV6_TINY, rev).unwrap().manifest).unwrap();
        let old = files("v1");
        let new = files("v2");
        assert_eq!(old.len(), new.len());
        let mut changed = Vec::new();
        for file in new {
            let prior = old.iter().find(|f| f.path == file.path).unwrap();
            if prior != &file {
                changed.push(file.path);
            }
        }
        changed.sort();
        assert_eq!(
            changed,
            [1280, 320, 3200, 640].map(|width| format!("encoder/rec-{width}-cuda.vmfb"))
        );
    }

    #[test]
    fn every_model_has_a_bundle_with_sized_files() {
        for info in MODELS {
            assert!(latest(info.id).is_some());
        }
        for bundle in BUNDLES {
            let info = model(bundle.id).unwrap();
            let table: toml::Table = toml::from_str(bundle.manifest).unwrap();
            assert_eq!(table["model_id"].as_str(), Some(info.id));
            assert_eq!(table.contains_key("default_dataset"), info.datasets);
            for backend in [Backend::Cpu, Backend::Vulkan, Backend::Cuda] {
                for (os, arch) in [
                    ("linux", "x86_64"),
                    ("linux", "aarch64"),
                    ("windows", "x86_64"),
                    ("windows", "aarch64"),
                ] {
                    let files = manifest::required_files(
                        bundle.manifest,
                        &manifest::Target { backend, os, arch },
                        None,
                    )
                    .unwrap();
                    assert!(!files.is_empty());
                    assert!(files.iter().all(|file| file.size.is_some()), "{}", info.id);
                }
            }
            for backend in [Backend::Cpu, Backend::Metal] {
                let target = manifest::Target {
                    backend,
                    os: "macos",
                    arch: "aarch64",
                };
                assert!(manifest::required_files(bundle.manifest, &target, None).is_ok());
            }
        }
    }
}
