//! The `lumid.toml` configuration that `lumi` writes and `lumid` reads, and
//! the catalog of models that both know.

pub mod catalog;
pub mod manifest;

use std::{
    collections::HashSet,
    fmt,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

/// Execution backend of a model.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Metal,
    Cuda,
    Vulkan,
}

impl Backend {
    pub const ALL: [Self; 4] = [Self::Cpu, Self::Metal, Self::Cuda, Self::Vulkan];

    /// The name that configurations and manifests use.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Backend {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|backend| backend.as_str() == value)
            .ok_or_else(|| format!("unknown backend {value:?}"))
    }
}

/// A `lumid` configuration file.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub inference_addr: SocketAddr,
    /// The local control listener. It must use a loopback IP.
    pub control_addr: SocketAddr,
    /// The default model of the embedding contracts. It may be absent when
    /// at most one SigLIP 2 model is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// The DNS-SD instance name that the node advertises on the LAN.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_name: Option<String>,
    /// Where to fetch the bundle files that are missing from disk. Without
    /// it, every bundle must already be installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download: Option<Download>,
    pub models: Vec<ConfiguredModel>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Download {
    /// A Hugging Face compatible endpoint, such as `https://huggingface.co`
    /// or `https://hf-mirror.com`.
    pub endpoint: String,
}

impl Download {
    /// The endpoint without a trailing slash.
    pub fn base_url(&self) -> &str {
        self.endpoint.trim_end_matches('/')
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConfiguredModel {
    pub id: String,
    pub revision: String,
    /// The embedding space of a model that produces embeddings. Other models
    /// have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_id: Option<String>,
    /// The BioCLIP label dataset; the manifest's default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    /// The bundle's `manifest.toml`. The bundle files live beside it.
    pub manifest: PathBuf,
    pub backend: Backend,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid configuration {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("{0}")]
    Invalid(String),
}

impl Config {
    /// Reads and validates a configuration file. Relative manifest paths are
    /// resolved against the directory of the file.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let mut config: Self = toml::from_str(&text).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        for model in &mut config.models {
            if model.manifest.is_relative() {
                model.manifest = base.join(&model.manifest);
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        toml::to_string(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.control_addr.ip().is_loopback() {
            return Err(invalid("control_addr must use a loopback IP"));
        }
        if self.models.is_empty() {
            return Err(invalid("models must list at least one model"));
        }
        let mut ids = HashSet::new();
        let mut spaces = HashSet::new();
        for model in &self.models {
            let info = catalog::model(&model.id)
                .ok_or_else(|| invalid(format!("unknown model {}", model.id)))?;
            if !ids.insert(model.id.as_str()) {
                return Err(invalid(format!("duplicate model {}", model.id)));
            }
            if model.revision.is_empty() {
                return Err(invalid(format!("{} has no revision", model.id)));
            }
            match (&model.space_id, info.embeds) {
                (Some(space), true) if !space.is_empty() => {
                    if !spaces.insert(space.as_str()) {
                        return Err(invalid(format!("duplicate space_id {space}")));
                    }
                }
                (_, true) => return Err(invalid(format!("{} needs a space_id", model.id))),
                (Some(_), false) => {
                    return Err(invalid(format!("{} takes no space_id", model.id)));
                }
                (None, false) => {}
            }
            if model.dataset.is_some() && !info.datasets {
                return Err(invalid(format!("{} takes no dataset", model.id)));
            }
            if model.manifest.as_os_str().is_empty() {
                return Err(invalid(format!("{} has no manifest", model.id)));
            }
        }
        match &self.default_model {
            Some(id) if !ids.contains(id.as_str()) => {
                return Err(invalid("default_model must name a configured model"));
            }
            Some(_) => {}
            None if self.siglip_models().count() > 1 => {
                return Err(invalid(
                    "default_model is required when several SigLIP 2 models are configured",
                ));
            }
            None => {}
        }
        if let Some(name) = &self.node_name {
            if self.inference_addr.ip().is_loopback() {
                return Err(invalid("mDNS requires a non-loopback inference address"));
            }
            if !is_node_name(name) {
                return Err(invalid(
                    "node_name must be a DNS label of at most 50 letters, digits or hyphens",
                ));
            }
        }
        if let Some(download) = &self.download {
            let url = download.base_url();
            let host = url
                .strip_prefix("https://")
                .or_else(|| url.strip_prefix("http://"));
            if host.is_none_or(|host| host.is_empty()) {
                return Err(invalid("download.endpoint must be an http or https URL"));
            }
        }
        Ok(())
    }

    /// The default model of the embedding contracts: the configured default,
    /// or else the only SigLIP 2 model.
    pub fn default_embedding_model(&self) -> Option<&str> {
        self.default_model
            .as_deref()
            .or_else(|| self.siglip_models().next())
    }

    fn siglip_models(&self) -> impl Iterator<Item = &str> {
        self.models
            .iter()
            .map(|model| model.id.as_str())
            .filter(|id| matches!(*id, catalog::SIGLIP2_BASE | catalog::SIGLIP2_SO400M))
    }
}

/// Whether `name` can be the DNS-SD instance name of a node.
pub fn is_node_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 50
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn invalid(reason: impl Into<String>) -> ConfigError {
    ConfigError::Invalid(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: &str) -> ConfiguredModel {
        let info = catalog::model(id).unwrap();
        ConfiguredModel {
            id: id.into(),
            revision: "v1".into(),
            space_id: info.embeds.then(|| format!("{id}/v1")),
            dataset: None,
            manifest: format!("/models/{id}/v1/manifest.toml").into(),
            backend: Backend::Cpu,
        }
    }

    fn config(models: Vec<ConfiguredModel>) -> Config {
        Config {
            inference_addr: "0.0.0.0:50051".parse().unwrap(),
            control_addr: "127.0.0.1:50052".parse().unwrap(),
            default_model: None,
            node_name: Some("studio".into()),
            download: Some(Download {
                endpoint: "https://hf-mirror.com/".into(),
            }),
            models,
        }
    }

    fn error(config: &Config) -> String {
        config.validate().unwrap_err().to_string()
    }

    #[test]
    fn round_trips_through_toml() {
        let mut bioclip = model(catalog::BIOCLIP_2);
        bioclip.dataset = Some("TreeOfLife200M".into());
        let config = config(vec![
            model(catalog::SIGLIP2_BASE),
            model(catalog::YUNET_SFACE),
            bioclip,
        ]);
        config.validate().unwrap();
        let text = config.to_toml().unwrap();
        assert!(text.contains("[download]"), "{text}");
        assert_eq!(toml::from_str::<Config>(&text).unwrap(), config);
        assert_eq!(
            config.download.as_ref().unwrap().base_url(),
            "https://hf-mirror.com"
        );
    }

    #[test]
    fn default_model_is_optional_with_one_siglip_model() {
        let only_face = config(vec![model(catalog::YUNET_SFACE)]);
        only_face.validate().unwrap();
        assert_eq!(only_face.default_embedding_model(), None);

        let base = config(vec![
            model(catalog::SIGLIP2_BASE),
            model(catalog::PP_OCRV6_TINY),
        ]);
        base.validate().unwrap();
        assert_eq!(base.default_embedding_model(), Some(catalog::SIGLIP2_BASE));

        let mut both = config(vec![
            model(catalog::SIGLIP2_BASE),
            model(catalog::SIGLIP2_SO400M),
        ]);
        assert!(error(&both).contains("default_model is required"));
        both.default_model = Some(catalog::SIGLIP2_SO400M.into());
        both.validate().unwrap();
        assert_eq!(
            both.default_embedding_model(),
            Some(catalog::SIGLIP2_SO400M)
        );
        both.default_model = Some(catalog::BIOCLIP_2.into());
        assert!(error(&both).contains("must name a configured model"));
    }

    #[test]
    fn rejects_invalid_models() {
        let mut unknown = model(catalog::SIGLIP2_BASE);
        unknown.id = "other".into();
        assert!(error(&config(vec![unknown])).contains("unknown model"));

        let duplicate = config(vec![
            model(catalog::YUNET_SFACE),
            model(catalog::YUNET_SFACE),
        ]);
        assert!(error(&duplicate).contains("duplicate model"));

        let mut no_space = model(catalog::SIGLIP2_BASE);
        no_space.space_id = None;
        assert!(error(&config(vec![no_space])).contains("needs a space_id"));

        let mut shared = model(catalog::SIGLIP2_SO400M);
        shared.space_id = model(catalog::SIGLIP2_BASE).space_id;
        let mut both = config(vec![model(catalog::SIGLIP2_BASE), shared]);
        both.default_model = Some(catalog::SIGLIP2_BASE.into());
        assert!(error(&both).contains("duplicate space_id"));

        let mut dataset = model(catalog::PP_OCRV6_TINY);
        dataset.dataset = Some("x".into());
        assert!(error(&config(vec![dataset])).contains("takes no dataset"));

        assert!(error(&config(Vec::new())).contains("at least one model"));
    }

    #[test]
    fn checks_the_network_settings() {
        let mut node = config(vec![model(catalog::YUNET_SFACE)]);
        node.control_addr = "0.0.0.0:50052".parse().unwrap();
        assert!(error(&node).contains("control_addr"));

        let mut node = config(vec![model(catalog::YUNET_SFACE)]);
        node.inference_addr = "127.0.0.1:50051".parse().unwrap();
        assert!(error(&node).contains("non-loopback"));
        node.node_name = None;
        node.validate().unwrap();

        for name in ["", "with space", "dot.local", &"a".repeat(51)] {
            let mut node = config(vec![model(catalog::YUNET_SFACE)]);
            node.node_name = Some(name.into());
            assert!(error(&node).contains("node_name"), "{name:?}");
        }

        for endpoint in ["hf-mirror.com", "ftp://x", "https://", ""] {
            let mut node = config(vec![model(catalog::YUNET_SFACE)]);
            node.download = Some(Download {
                endpoint: endpoint.into(),
            });
            assert!(error(&node).contains("download.endpoint"), "{endpoint:?}");
        }
    }

    #[test]
    fn load_resolves_relative_manifests_and_rejects_unknown_fields() {
        let dir = std::env::temp_dir().join(format!("lumi-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lumid.toml");
        std::fs::write(
            &path,
            r#"
inference_addr = "127.0.0.1:50051"
control_addr = "127.0.0.1:50052"

[[models]]
id = "pp-ocrv6-tiny"
revision = "v1"
manifest = "models/pp-ocrv6-tiny/v1/manifest.toml"
backend = "cpu"
"#,
        )
        .unwrap();
        let config = Config::load(&path).unwrap();
        assert_eq!(
            config.models[0].manifest,
            dir.join("models/pp-ocrv6-tiny/v1/manifest.toml")
        );
        std::fs::write(&path, "inference_addr = \"127.0.0.1:1\"\nport = 1\n").unwrap();
        assert!(matches!(
            Config::load(&path),
            Err(ConfigError::Parse { .. })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
