//! `lumi.toml`: the user's choices, and the `lumid.toml` rendered from them.

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

use lumi_config::{Backend, Config, ConfiguredModel, Download, catalog};
use serde::{Deserialize, Serialize};

use crate::{Error, capability::Capability, home};

pub const SCHEMA_VERSION: u32 = 1;
/// Overrides the download endpoint of either region, for tests.
pub const ENDPOINT_ENV: &str = "LUMI_MODEL_ENDPOINT";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Region {
    /// Mainland China, served by hf-mirror.com.
    Cn,
    Other,
}

impl Region {
    pub fn endpoint(self) -> &'static str {
        match self {
            Self::Cn => "https://hf-mirror.com",
            Self::Other => "https://huggingface.co",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema_version: u32,
    pub region: Region,
    pub runtime: Backend,
    pub cache_dir: PathBuf,
    pub capabilities: Capabilities,
    pub network: Network,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    pub siglip: Siglip,
    pub face: Toggle,
    pub ocr: Toggle,
    pub bioclip: Bioclip,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Siglip {
    pub enabled: bool,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Toggle {
    pub enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Bioclip {
    pub enabled: bool,
    pub dataset: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    /// Advertise the node on the LAN with mDNS.
    pub discovery: bool,
    pub node_name: String,
    pub inference_addr: SocketAddr,
    pub control_addr: SocketAddr,
}

pub const SIGLIP_MODELS: [&str; 2] = [catalog::SIGLIP2_BASE, catalog::SIGLIP2_SO400M];
pub const BIOCLIP_CORE: &str = "TreeOfLife200MCore";
pub const BIOCLIP_FULL: &str = "TreeOfLife200M";
pub const BIOCLIP_DATASETS: [&str; 2] = [BIOCLIP_CORE, BIOCLIP_FULL];
pub const INFERENCE_PORT: u16 = 50051;
pub const CONTROL_PORT: u16 = 50052;

impl Settings {
    /// The first-run choices for this machine.
    pub fn defaults(
        region: Region,
        runtime: Backend,
        cache_dir: PathBuf,
        node_name: String,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            region,
            runtime,
            cache_dir,
            capabilities: Capabilities {
                siglip: Siglip {
                    enabled: true,
                    model: catalog::SIGLIP2_BASE.into(),
                },
                face: Toggle { enabled: true },
                ocr: Toggle { enabled: true },
                bioclip: Bioclip {
                    enabled: false,
                    dataset: BIOCLIP_CORE.into(),
                },
            },
            network: Network {
                discovery: true,
                node_name,
                inference_addr: SocketAddr::from(([0, 0, 0, 0], INFERENCE_PORT)),
                control_addr: SocketAddr::from(([127, 0, 0, 1], CONTROL_PORT)),
            },
        }
    }

    /// Reads the settings, or `None` before the first configuration.
    pub fn load(path: &Path) -> Result<Option<Self>, Error> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(Error::io(path, source)),
        };
        let settings: Self = toml::from_str(&text)
            .map_err(|err| Error::Invalid(format!("{}: {err}", path.display())))?;
        settings.validate()?;
        Ok(Some(settings))
    }

    pub fn to_toml(&self) -> String {
        toml::to_string(self).expect("settings serialize as TOML")
    }

    pub fn enabled(&self, capability: Capability) -> bool {
        match capability {
            Capability::Siglip => self.capabilities.siglip.enabled,
            Capability::Face => self.capabilities.face.enabled,
            Capability::Ocr => self.capabilities.ocr.enabled,
            Capability::Bioclip => self.capabilities.bioclip.enabled,
        }
    }

    pub fn set_enabled(&mut self, capability: Capability, enabled: bool) {
        match capability {
            Capability::Siglip => self.capabilities.siglip.enabled = enabled,
            Capability::Face => self.capabilities.face.enabled = enabled,
            Capability::Ocr => self.capabilities.ocr.enabled = enabled,
            Capability::Bioclip => self.capabilities.bioclip.enabled = enabled,
        }
    }

    pub fn enabled_capabilities(&self) -> impl Iterator<Item = Capability> + '_ {
        Capability::ALL
            .into_iter()
            .filter(|capability| self.enabled(*capability))
    }

    /// The model that serves a capability with these settings.
    pub fn model_id(&self, capability: Capability) -> &str {
        match capability {
            Capability::Siglip => &self.capabilities.siglip.model,
            Capability::Face => catalog::YUNET_SFACE,
            Capability::Ocr => catalog::PP_OCRV6_TINY,
            Capability::Bioclip => catalog::BIOCLIP_2,
        }
    }

    pub fn dataset(&self, capability: Capability) -> Option<&str> {
        (capability == Capability::Bioclip).then_some(self.capabilities.bioclip.dataset.as_str())
    }

    /// The embedding space of the semantic analysis model, if it is enabled.
    pub fn semantic_space(&self) -> Option<String> {
        self.capabilities
            .siglip
            .enabled
            .then(|| space_id(&self.capabilities.siglip.model))
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(Error::Invalid(format!(
                "lumi.toml schema_version must be {SCHEMA_VERSION}"
            )));
        }
        if !SIGLIP_MODELS.contains(&self.capabilities.siglip.model.as_str()) {
            return Err(Error::Invalid(format!(
                "unknown semantic analysis model {}",
                self.capabilities.siglip.model
            )));
        }
        if !BIOCLIP_DATASETS.contains(&self.capabilities.bioclip.dataset.as_str()) {
            return Err(Error::Invalid(format!(
                "unknown BioCLIP dataset {}",
                self.capabilities.bioclip.dataset
            )));
        }
        if !self.cache_dir.is_absolute() {
            return Err(Error::Invalid("cache_dir must be an absolute path".into()));
        }
        if self.enabled_capabilities().next().is_none() {
            return Err(Error::Invalid("enable at least one capability".into()));
        }
        self.render()
            .validate()
            .map_err(|err| Error::Invalid(err.to_string()))
    }

    /// The lumid configuration for these settings.
    pub fn render(&self) -> Config {
        let models = self
            .enabled_capabilities()
            .map(|capability| {
                let id = self.model_id(capability);
                let info = catalog::model(id).expect("catalog model");
                ConfiguredModel {
                    id: id.to_owned(),
                    revision: revision(id).to_owned(),
                    space_id: info.embeds.then(|| space_id(id)),
                    dataset: self.dataset(capability).map(str::to_owned),
                    manifest: self.manifest_path(id),
                    backend: self.runtime,
                }
            })
            .collect();
        let endpoint = std::env::var(ENDPOINT_ENV)
            .ok()
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| self.region.endpoint().to_owned());
        Config {
            inference_addr: self.network.inference_addr,
            control_addr: self.network.control_addr,
            default_model: self
                .capabilities
                .siglip
                .enabled
                .then(|| self.capabilities.siglip.model.clone()),
            node_name: self
                .network
                .discovery
                .then(|| self.network.node_name.clone()),
            download: Some(Download { endpoint }),
            models,
        }
    }

    /// The bundle directory of a model in the cache.
    pub fn bundle_dir(&self, id: &str) -> PathBuf {
        self.cache_dir.join(id).join(revision(id))
    }

    pub fn manifest_path(&self, id: &str) -> PathBuf {
        self.bundle_dir(id).join("manifest.toml")
    }

    pub fn save(&self, path: &Path) -> Result<(), Error> {
        home::write_atomic(path, self.to_toml().as_bytes())
    }
}

/// The bundle revision that lumi installs for a model.
pub fn revision(id: &str) -> &'static str {
    catalog::latest(id)
        .map(|bundle| bundle.revision)
        .expect("every catalog model has a bundle")
}

pub fn space_id(id: &str) -> String {
    format!("{id}/{}", revision(id))
}

/// Renders `lumid.toml` with a header that marks it as generated.
pub fn render_lumid_toml(config: &Config) -> String {
    format!(
        "# Generated by lumi from lumi.toml. Run `lumi` to change it.\n{}",
        config
            .to_toml()
            .expect("lumid configuration serializes as TOML")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An absolute cache directory on every platform.
    fn cache_dir() -> PathBuf {
        if cfg!(windows) {
            PathBuf::from(r"D:\lumi\models")
        } else {
            PathBuf::from("/data/lumi/models")
        }
    }

    pub fn sample() -> Settings {
        Settings::defaults(Region::Cn, Backend::Metal, cache_dir(), "studio".into())
    }

    #[test]
    fn defaults_render_a_valid_discoverable_node() {
        let settings = sample();
        settings.validate().unwrap();
        let config = settings.render();
        assert_eq!(config.node_name.as_deref(), Some("studio"));
        assert!(config.inference_addr.ip().is_unspecified());
        assert_eq!(config.models[2].revision, "v2");
        assert_eq!(
            config.models[2].manifest,
            cache_dir().join("pp-ocrv6-tiny/v2/manifest.toml")
        );
        assert_eq!(config.default_model.as_deref(), Some(catalog::SIGLIP2_BASE));
        assert_eq!(config.download.unwrap().endpoint, "https://hf-mirror.com");
        let ids: Vec<_> = config.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                catalog::SIGLIP2_BASE,
                catalog::YUNET_SFACE,
                catalog::PP_OCRV6_TINY
            ]
        );
        assert_eq!(
            config.models[0].manifest,
            cache_dir()
                .join("siglip2-base-patch16-224")
                .join("v1")
                .join("manifest.toml")
        );
        assert_eq!(
            config.models[0].space_id.as_deref(),
            Some("siglip2-base-patch16-224/v1")
        );
        assert!(config.models.iter().all(|m| m.backend == Backend::Metal));
    }

    #[test]
    fn rendering_is_deterministic_and_round_trips() {
        let mut settings = sample();
        settings.capabilities.bioclip.enabled = true;
        settings.capabilities.bioclip.dataset = BIOCLIP_FULL.into();
        let text = render_lumid_toml(&settings.render());
        assert_eq!(text, render_lumid_toml(&settings.render()));
        let parsed: Config = toml::from_str(&text).unwrap();
        assert_eq!(parsed, settings.render());
        assert_eq!(parsed.models[3].dataset.as_deref(), Some(BIOCLIP_FULL));

        let reloaded: Settings = toml::from_str(&settings.to_toml()).unwrap();
        assert_eq!(reloaded, settings);
    }

    #[test]
    fn optional_parts_follow_the_choices() {
        let mut settings = sample();
        settings.capabilities.siglip.enabled = false;
        settings.network.discovery = false;
        let config = settings.render();
        assert_eq!(config.default_model, None);
        assert_eq!(config.node_name, None);
        settings.validate().unwrap();
        // Options of a disabled capability are kept.
        assert_eq!(settings.capabilities.siglip.model, catalog::SIGLIP2_BASE);
    }

    #[test]
    fn rejects_invalid_choices() {
        let mut none = sample();
        for capability in Capability::ALL {
            none.set_enabled(capability, false);
        }
        assert!(none.validate().is_err());

        let mut relative = sample();
        relative.cache_dir = "models".into();
        assert!(relative.validate().is_err());

        let mut name = sample();
        name.network.node_name = "my mac".into();
        assert!(
            name.validate()
                .unwrap_err()
                .to_string()
                .contains("node_name")
        );

        let mut loopback = sample();
        loopback.network.inference_addr = "127.0.0.1:50051".parse().unwrap();
        assert!(loopback.validate().is_err());
        loopback.network.discovery = false;
        loopback.validate().unwrap();

        let mut model = sample();
        model.capabilities.siglip.model = "other".into();
        assert!(model.validate().is_err());
    }
}
