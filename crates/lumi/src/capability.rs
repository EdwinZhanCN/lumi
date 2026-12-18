//! The four capabilities that a user turns on, and what each one costs.

use std::path::Path;

use lumi_config::{
    Backend, catalog,
    manifest::{self, FileRef, Target},
};

use crate::{
    i18n::Lang,
    settings::{BIOCLIP_FULL, Settings},
};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Capability {
    Siglip,
    Face,
    Ocr,
    Bioclip,
}

/// Memory is counted in binary units, as operating systems report it.
const MIB: u64 = 1 << 20;
/// The memory lumid uses before it loads a model.
pub const BASE_MEMORY: u64 = 200 * MIB;

impl Capability {
    pub const ALL: [Self; 4] = [Self::Siglip, Self::Face, Self::Ocr, Self::Bioclip];

    /// The ID that commands and Lumen Hub use.
    pub fn id(self) -> &'static str {
        match self {
            Self::Siglip => "siglip",
            Self::Face => "face",
            Self::Ocr => "ocr",
            Self::Bioclip => "bioclip",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|capability| capability.id() == id)
    }

    /// The capability that a model serves.
    pub fn of_model(id: &str) -> Option<Self> {
        match id {
            catalog::SIGLIP2_BASE | catalog::SIGLIP2_SO400M => Some(Self::Siglip),
            catalog::YUNET_SFACE => Some(Self::Face),
            catalog::PP_OCRV6_TINY => Some(Self::Ocr),
            catalog::BIOCLIP_2 => Some(Self::Bioclip),
            _ => None,
        }
    }

    /// The product name, which must be used exactly as written.
    pub fn label(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::Siglip, Lang::Zh) => "图像语义分析",
            (Self::Siglip, Lang::En) => "Image Semantic Analysis",
            (Self::Face, Lang::Zh) => "人物识别",
            (Self::Face, Lang::En) => "Person Recognition",
            (Self::Ocr, Lang::Zh) => "OCR文字识别",
            (Self::Ocr, Lang::En) => "OCR Text Recognition",
            (Self::Bioclip, Lang::Zh) => "BioCLIP物种识别",
            (Self::Bioclip, Lang::En) => "BioCLIP Species Recognition",
        }
    }

    /// What the capability does in Lumilio Photos.
    pub fn description(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::Siglip, Lang::Zh) => "用自然语言搜索照片、以图搜图，并给照片打美学评分。",
            (Self::Siglip, Lang::En) => {
                "Search photos in natural language, find similar images, and score aesthetics."
            }
            (Self::Face, Lang::Zh) => "检测照片中的人脸，并把同一个人归到一起。",
            (Self::Face, Lang::En) => "Detect faces in photos and group them by person.",
            (Self::Ocr, Lang::Zh) => "识别照片和截图中的文字，让文字也能被搜索。",
            (Self::Ocr, Lang::En) => "Read text in photos and screenshots so you can search it.",
            (Self::Bioclip, Lang::Zh) => "识别照片中的鸟类、植物、昆虫等物种。",
            (Self::Bioclip, Lang::En) => "Identify birds, plants, insects, and other species.",
        }
    }

    /// The licenses of the model weights and data.
    pub fn licenses(self) -> &'static str {
        match self {
            Self::Siglip => "SigLIP 2 Apache-2.0 · Aesthetic head MIT",
            Self::Face => "YuNet MIT · SFace Apache-2.0",
            Self::Ocr => "PaddleOCR Apache-2.0",
            Self::Bioclip => "BioCLIP 2 MIT · TreeOfLife-200M CC0-1.0",
        }
    }
}

/// A short name for a model or dataset choice.
pub fn option_label(id: &str) -> &str {
    match id {
        catalog::SIGLIP2_BASE => "SigLIP 2 Base",
        catalog::SIGLIP2_SO400M => "SigLIP 2 SO400M",
        other => other,
    }
}

/// The estimated peak resident memory of a model after warmup. These are
/// estimates from the weight, activation, and index sizes, not measurements.
pub fn memory_estimate(id: &str, dataset: Option<&str>) -> u64 {
    match id {
        catalog::SIGLIP2_BASE => 1_536 * MIB,
        catalog::SIGLIP2_SO400M => 3_584 * MIB,
        catalog::YUNET_SFACE => 300 * MIB,
        catalog::PP_OCRV6_TINY => 512 * MIB,
        catalog::BIOCLIP_2 if dataset == Some(BIOCLIP_FULL) => 5_632 * MIB,
        catalog::BIOCLIP_2 => 4_608 * MIB,
        _ => 1_024 * MIB,
    }
}

/// The files a model needs on this machine with a backend.
pub fn required_files(id: &str, backend: Backend, dataset: Option<&str>) -> Vec<FileRef> {
    let Some(bundle) = catalog::latest(id) else {
        return Vec::new();
    };
    manifest::required_files(bundle.manifest, &Target::host(backend), dataset).unwrap_or_default()
}

/// The disk cost of one capability with the current settings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Footprint {
    /// Every file the capability needs.
    pub disk: u64,
    /// Additional space needed for downloads and verified local copies.
    pub additional: u64,
    /// Estimated network transfer after reusing older revisions.
    pub missing: u64,
    pub memory: u64,
}

impl std::ops::AddAssign for Footprint {
    fn add_assign(&mut self, other: Self) {
        self.disk += other.disk;
        self.additional += other.additional;
        self.missing += other.missing;
        self.memory += other.memory;
    }
}

pub fn footprint(settings: &Settings, capability: Capability) -> Footprint {
    let id = settings.model_id(capability);
    let dataset = settings.dataset(capability);
    let root = settings.bundle_dir(id);
    let mut footprint = Footprint {
        memory: memory_estimate(id, dataset),
        ..Footprint::default()
    };
    for file in required_files(id, settings.runtime, dataset) {
        let size = file.size.unwrap_or_default();
        footprint.disk += size;
        // Estimate by size. The installer verifies hashes before reusing files.
        if installed(&root, &file) {
            continue;
        }
        footprint.additional += size;
        if !catalog::previous(id, crate::settings::revision(id))
            .any(|old| installed(&settings.cache_dir.join(id).join(old.revision), &file))
        {
            footprint.missing += size;
        }
    }
    footprint
}

/// The total cost of the enabled capabilities, with lumid's own memory.
pub fn total(settings: &Settings) -> Footprint {
    let mut total = Footprint {
        memory: BASE_MEMORY,
        ..Footprint::default()
    };
    for capability in settings.enabled_capabilities() {
        total += footprint(settings, capability);
    }
    total
}

fn installed(root: &Path, file: &FileRef) -> bool {
    std::fs::metadata(root.join(&file.path))
        .is_ok_and(|metadata| metadata.is_file() && file.size.is_none_or(|s| s == metadata.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Region;

    const GB: u64 = 1_000_000_000;
    const MB: u64 = 1_000_000;

    #[test]
    fn every_model_has_a_capability_and_files() {
        for model in catalog::MODELS {
            assert!(Capability::of_model(model.id).is_some());
            assert!(!required_files(model.id, Backend::Cpu, None).is_empty());
        }
        for capability in Capability::ALL {
            assert_eq!(Capability::from_id(capability.id()), Some(capability));
        }
    }

    #[test]
    fn footprints_follow_the_choices() {
        let mut settings = Settings::defaults(
            Region::Other,
            Backend::Cpu,
            std::env::temp_dir().join("lumi-empty-cache"),
            "node".into(),
        );
        let base = footprint(&settings, Capability::Siglip);
        assert!(base.disk > 700 * MB && base.disk < 900 * MB, "{base:?}");
        assert_eq!(base.missing, base.disk);
        settings.capabilities.siglip.model = catalog::SIGLIP2_SO400M.into();
        assert!(footprint(&settings, Capability::Siglip).disk > 2 * GB);

        let core = footprint(&settings, Capability::Bioclip);
        settings.capabilities.bioclip.dataset = BIOCLIP_FULL.into();
        let full = footprint(&settings, Capability::Bioclip);
        assert!(full.disk > core.disk && full.memory > core.memory);

        let total = total(&settings);
        assert_eq!(
            total.memory,
            BASE_MEMORY
                + settings
                    .enabled_capabilities()
                    .map(|c| footprint(&settings, c).memory)
                    .sum::<u64>()
        );
    }
}
