use std::{
    collections::{BTreeMap, VecDeque},
    num::NonZeroUsize,
    pin::Pin,
    sync::{Arc, Mutex},
    time::SystemTime,
};

use serde::Serialize;
use tokio::sync::{broadcast, watch};
use tokio_stream::{
    Stream, StreamExt,
    wrappers::{BroadcastStream, WatchStream},
};
use tonic::{Request, Response, Status, Streaming};

use lumi_config::ConfiguredModel;

use crate::{
    MAX_IMAGE, MAX_TEXT,
    control::{
        DownloadProgress, LogEntry, ModelPhase, ModelStatus, Phase, Severity, ShutdownRequest,
        StatusSnapshot, TailLogsRequest, control_server,
    },
    home_native::v2::{
        DescribeRequest, InvokeRequest, InvokeResponse, ModelRef, NodeDescriptor, NodeInfo,
        Offering, RequestHeader, ResponseHeader, home_native_server,
    },
    models::{
        CLASSIFY_IMAGE, EMBED_IMAGE, EMBED_TEXT, FACE_RECOGNIZE, Input, OCR, Output, Worker,
        contracts, embedding_dim,
    },
};

type StreamResult<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;
const LOG_CAPACITY: usize = 200;
pub const PROTOCOL_VERSION: &str = "2.0";
/// Encoded image types the decoders accept.
const IMAGE_TYPES: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];
const RESPONSE_TYPE: &str = "application/json";
/// `hn.classify.image/1` returns five labels unless `top_k` says otherwise.
const DEFAULT_TOP_K: usize = 5;
const MAX_TOP_K: u64 = 100;

struct Model {
    config: ConfiguredModel,
    status: ModelStatus,
    worker: Option<Worker>,
}

/// The reference that requests and responses use for a configured model.
pub fn model_ref(config: &ConfiguredModel) -> ModelRef {
    ModelRef {
        id: config.id.clone(),
        revision: config.revision.clone(),
    }
}

pub struct State {
    /// The default model of the embedding contracts, if any.
    default_model: Option<String>,
    models: Mutex<BTreeMap<String, Model>>,
    pub descriptor: watch::Sender<NodeDescriptor>,
    status: watch::Sender<StatusSnapshot>,
    logs: Mutex<VecDeque<LogEntry>>,
    live_logs: broadcast::Sender<LogEntry>,
    /// The secret that authorizes control calls that change the node. Without
    /// one, those calls are refused.
    token: Option<String>,
    stop_requested: watch::Sender<bool>,
}

impl State {
    pub fn new(
        instance_id: String,
        started_at: prost_types::Timestamp,
        node_name: String,
        default_model: Option<String>,
        configs: &[ConfiguredModel],
        token: Option<String>,
    ) -> Self {
        let models: BTreeMap<_, _> = configs
            .iter()
            .cloned()
            .map(|config| {
                let status = ModelStatus {
                    model: Some(model_ref(&config)),
                    phase: ModelPhase::Loading as i32,
                    backend: config.backend.to_string(),
                    ..Default::default()
                };
                (
                    config.id.clone(),
                    Model {
                        config,
                        status,
                        worker: None,
                    },
                )
            })
            .collect();
        Self {
            default_model,
            descriptor: watch::Sender::new(NodeDescriptor {
                instance_id: instance_id.clone(),
                generation: 1,
                protocol_version: PROTOCOL_VERSION.into(),
                node: Some(NodeInfo {
                    name: node_name,
                    software: concat!("lumi/", env!("CARGO_PKG_VERSION")).into(),
                }),
                offerings: Vec::new(),
            }),
            status: watch::Sender::new(StatusSnapshot {
                instance_id,
                sequence: 1,
                phase: Phase::Starting as i32,
                started_at: Some(started_at),
                version: env!("CARGO_PKG_VERSION").to_owned(),
                models: models.values().map(|m| m.status.clone()).collect(),
                pid: std::process::id(),
                ..Default::default()
            }),
            models: Mutex::new(models),
            logs: Mutex::new(VecDeque::with_capacity(LOG_CAPACITY)),
            live_logs: broadcast::channel(LOG_CAPACITY).0,
            token,
            stop_requested: watch::Sender::new(false),
        }
    }

    /// Reports the bytes of a model's bundle on disk while it downloads.
    pub fn model_download(&self, id: &str, done: u64, total: Option<u64>) {
        let mut models = self.models.lock().unwrap();
        if self.stopping() {
            return;
        }
        let model = models.get_mut(id).expect("configured model");
        let entering = model.status.phase != ModelPhase::Downloading as i32;
        model.status.phase = ModelPhase::Downloading as i32;
        model.status.download = Some(DownloadProgress {
            bytes_done: done,
            bytes_total: total,
        });
        self.status.send_modify(|status| {
            status.sequence += 1;
            status.models = models.values().map(|m| m.status.clone()).collect();
        });
        drop(models);
        if entering {
            self.log(
                Severity::Info,
                format!("{id}: {}", ModelPhase::Downloading.as_str_name()),
            );
        }
    }

    /// Asks the node to stop, as a termination signal does.
    pub fn request_stop(&self) {
        self.stop_requested.send_replace(true);
    }

    pub fn stop_requested(&self) -> watch::Receiver<bool> {
        self.stop_requested.subscribe()
    }

    fn authorized<T>(&self, request: &Request<T>) -> bool {
        let Some(token) = &self.token else {
            return false;
        };
        request
            .metadata()
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            .is_some_and(|given| constant_time_eq(given.as_bytes(), token.as_bytes()))
    }

    pub fn model_phase(
        &self,
        id: &str,
        phase: ModelPhase,
        error: Option<String>,
        worker: Option<Worker>,
    ) {
        let mut models = self.models.lock().unwrap();
        if self.stopping() {
            return;
        }
        let model = models.get_mut(id).expect("configured model");
        model.status.phase = phase as i32;
        model.status.error = error.clone().unwrap_or_default();
        model.status.download = None;
        model.worker = worker;
        let offerings: Vec<_> = models
            .values()
            .filter_map(|model| Some((model, model.worker.as_ref()?)))
            .flat_map(|(model, worker)| {
                contracts(&model.config.id).iter().map(|&contract| {
                    offering(
                        &model.config,
                        contract,
                        self.default_for(contract) == model.config.id,
                        worker.label_set(),
                    )
                })
            })
            .collect();
        let ready = !offerings.is_empty();
        self.descriptor.send_if_modified(|descriptor| {
            if descriptor.offerings == offerings {
                return false;
            }
            descriptor.generation += 1;
            descriptor.offerings = offerings;
            true
        });
        let failed = models
            .values()
            .all(|m| m.status.phase == ModelPhase::Failed as i32);
        self.status.send_modify(|status| {
            status.sequence += 1;
            status.models = models.values().map(|m| m.status.clone()).collect();
            status.phase = if ready {
                Phase::Ready
            } else if failed {
                Phase::Failed
            } else {
                Phase::Starting
            } as i32;
            if failed {
                status.error = "no model could load".into();
            }
        });
        if let Some(error) = error {
            self.log(Severity::Error, format!("{id}: {error}"));
        } else {
            self.log(Severity::Info, format!("{id}: {}", phase.as_str_name()));
        }
    }

    fn default_for(&self, contract: &str) -> &str {
        match contract {
            FACE_RECOGNIZE => lumi_core::face::MODEL_ID,
            CLASSIFY_IMAGE => lumi_core::bioclip::MODEL_ID,
            OCR => lumi_core::ocr::MODEL_ID,
            _ => self.default_model.as_deref().unwrap_or_default(),
        }
    }

    /// Picks the worker for a contract and an optional model selector.
    fn select(
        &self,
        contract: &str,
        selector: Option<&ModelRef>,
    ) -> Result<(Worker, ConfiguredModel), Status> {
        let models = self.models.lock().unwrap();
        if self.stopping() {
            return Err(Status::unavailable("node is stopping"));
        }
        let (id, revision) = match selector {
            Some(model) if model.id.is_empty() => {
                return Err(Status::invalid_argument("model id is missing"));
            }
            Some(model) => (model.id.as_str(), model.revision.as_str()),
            None => (self.default_for(contract), ""),
        };
        let model = models
            .get(id)
            .filter(|model| contracts(&model.config.id).contains(&contract))
            .ok_or_else(|| Status::not_found(format!("{id} does not serve {contract}")))?;
        if !revision.is_empty() && revision != model.config.revision {
            return Err(Status::not_found(format!(
                "{id} revision {revision} is not served"
            )));
        }
        let worker = model
            .worker
            .clone()
            .ok_or_else(|| Status::unavailable(format!("{id} is not ready")))?;
        Ok((worker, model.config.clone()))
    }

    pub fn stop(&self) {
        let mut models = self.models.lock().unwrap();
        self.status.send_modify(|status| {
            status.sequence += 1;
            status.phase = Phase::Stopping as i32;
        });
        for model in models.values_mut() {
            model.worker = None;
        }
        self.descriptor.send_modify(|descriptor| {
            descriptor.generation += 1;
            descriptor.offerings.clear();
        });
        self.log(Severity::Info, "Inference stopping".into());
    }

    pub fn stopping(&self) -> bool {
        self.status.borrow().phase == Phase::Stopping as i32
    }

    pub fn log(&self, severity: Severity, message: String) {
        eprintln!("{message}");
        let log = LogEntry {
            timestamp: Some(SystemTime::now().into()),
            severity: severity as i32,
            message,
            target: "lumi".into(),
        };
        let mut logs = self.logs.lock().unwrap();
        if logs.len() == LOG_CAPACITY {
            logs.pop_front();
        }
        logs.push_back(log.clone());
        let _ = self.live_logs.send(log);
    }
}

/// Compares two secrets in time that does not depend on where they differ.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

/// The offering that a ready model publishes for one of its contracts.
fn offering(
    config: &ConfiguredModel,
    contract: &str,
    is_default: bool,
    label_set: Option<&str>,
) -> Offering {
    let mut attributes = BTreeMap::new();
    if contract == CLASSIFY_IMAGE {
        attributes.insert("classify.domain".to_owned(), "species".to_owned());
        attributes.insert(
            "classify.label_set".to_owned(),
            label_set.unwrap_or_default().to_owned(),
        );
    } else if contract == OCR {
        attributes.insert(
            "ocr.languages".to_owned(),
            lumi_core::ocr::LANGUAGES.to_owned(),
        );
    } else {
        attributes.insert(
            "embedding.space".to_owned(),
            config.space_id.clone().unwrap_or_default(),
        );
        attributes.insert(
            "embedding.dim".to_owned(),
            embedding_dim(&config.id).to_string(),
        );
    }
    if contract == EMBED_IMAGE {
        attributes.insert("image.scores".into(), "aesthetic".into());
    }
    // Clients send work to GPU offerings first. Metal, CUDA, and Vulkan share
    // the one GPU path.
    let device = match config.backend {
        lumi_core::Backend::Cpu => "cpu",
        _ => "gpu",
    };
    attributes.insert("exec.device".into(), device.into());
    let image = contract != EMBED_TEXT;
    Offering {
        contract: contract.into(),
        model: Some(model_ref(config)),
        is_default,
        // The text contract fixes its content type.
        accepts: if image {
            IMAGE_TYPES.map(String::from).to_vec()
        } else {
            Vec::new()
        },
        max_body_bytes: body_limit(contract) as u64,
        attributes: attributes.into_iter().collect(),
    }
}

fn body_limit(contract: &str) -> usize {
    if contract == EMBED_TEXT {
        MAX_TEXT
    } else {
        MAX_IMAGE
    }
}

/// The contract parameters of one request.
#[derive(Debug, PartialEq)]
struct Params {
    top_k: NonZeroUsize,
}

/// Checks the parts of a request header that do not depend on a model and
/// returns its parameters.
fn check_header(header: &RequestHeader) -> Result<Params, Status> {
    if !matches!(
        header.contract.as_str(),
        EMBED_TEXT | EMBED_IMAGE | FACE_RECOGNIZE | CLASSIFY_IMAGE | OCR
    ) {
        return Err(Status::not_found(format!(
            "{} is not offered",
            header.contract
        )));
    }
    let mut params = Params {
        top_k: NonZeroUsize::new(DEFAULT_TOP_K).unwrap(),
    };
    if !header.params.trim().is_empty() {
        let values: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&header.params)
                .map_err(|_| Status::invalid_argument("params must be a JSON object"))?;
        for (name, value) in values {
            match (header.contract.as_str(), name.as_str()) {
                (CLASSIFY_IMAGE, "top_k") => {
                    // As in JSON Schema, 3.0 is the integer 3.
                    params.top_k = value
                        .as_f64()
                        .filter(|top_k| {
                            top_k.fract() == 0.0 && (1.0..=MAX_TOP_K as f64).contains(top_k)
                        })
                        .and_then(|top_k| NonZeroUsize::new(top_k as usize))
                        .ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "top_k must be an integer from 1 to {MAX_TOP_K}"
                            ))
                        })?;
                }
                _ => {
                    return Err(Status::invalid_argument(format!(
                        "{} has no parameter {name}",
                        header.contract
                    )));
                }
            }
        }
    }
    let content_type = header
        .content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let accepted = match header.contract.as_str() {
        EMBED_TEXT => {
            content_type.is_empty()
                || (content_type == "text/plain"
                    && header
                        .content_type
                        .split(';')
                        .skip(1)
                        .all(|param| param.trim().eq_ignore_ascii_case("charset=utf-8")))
        }
        _ => content_type.is_empty() || IMAGE_TYPES.contains(&content_type.as_str()),
    };
    if !accepted {
        return Err(Status::invalid_argument(format!(
            "{} does not accept {}",
            header.contract, header.content_type
        )));
    }
    Ok(params)
}

/// Reads the rest of the request body after the first message.
async fn read_body(
    mut body: Vec<u8>,
    rest: &mut Streaming<InvokeRequest>,
    limit: usize,
) -> Result<Vec<u8>, Status> {
    let too_large = || Status::invalid_argument(format!("body exceeds {limit} bytes"));
    if body.len() > limit {
        return Err(too_large());
    }
    while let Some(message) = rest.message().await? {
        if message.header.is_some() {
            return Err(Status::invalid_argument(
                "only the first message carries a header",
            ));
        }
        if body.len() + message.body.len() > limit {
            return Err(too_large());
        }
        body.extend(message.body);
    }
    if body.is_empty() {
        return Err(Status::invalid_argument("body is empty"));
    }
    Ok(body)
}

#[derive(Serialize)]
struct EmbeddingItem<'a> {
    embedding: &'a [f32],
    space: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    scores: Option<BTreeMap<&'static str, f32>>,
}

#[derive(Serialize)]
struct FacesItem<'a> {
    faces: Vec<FaceItem<'a>>,
    space: &'a str,
}

#[derive(Serialize)]
struct FaceItem<'a> {
    #[serde(rename = "box")]
    bounds: BoxItem,
    confidence: f32,
    landmarks: &'a [[f32; 2]; 5],
    embedding: &'a [f32],
}

#[derive(Serialize)]
struct LabelsItem<'a> {
    labels: Vec<LabelItem<'a>>,
    label_set: &'a str,
}

#[derive(Serialize)]
struct LabelItem<'a> {
    label: &'a str,
    score: f32,
}

#[derive(Serialize)]
struct RegionsItem<'a> {
    regions: Vec<RegionItem<'a>>,
}

#[derive(Serialize)]
struct RegionItem<'a> {
    text: &'a str,
    confidence: f32,
    polygon: [[f32; 2]; 4],
}

#[derive(Serialize)]
struct BoxItem {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

/// Encodes a model result as the contract's one response item.
fn encode(space: &str, output: &Output) -> Result<Vec<u8>, Status> {
    let item = match output {
        Output::TextEmbedding(embedding) => serde_json::to_vec(&EmbeddingItem {
            embedding,
            space,
            scores: None,
        }),
        Output::ImageEmbedding {
            embedding,
            aesthetic_score,
        } => serde_json::to_vec(&EmbeddingItem {
            embedding,
            space,
            scores: Some(BTreeMap::from([("aesthetic", *aesthetic_score)])),
        }),
        Output::Faces(faces) => serde_json::to_vec(&FacesItem {
            faces: faces
                .iter()
                .map(|face| {
                    let [x, y, width, height] = face.bounds;
                    FaceItem {
                        bounds: BoxItem {
                            x,
                            y,
                            width,
                            height,
                        },
                        confidence: face.confidence,
                        landmarks: &face.landmarks,
                        embedding: &face.embedding,
                    }
                })
                .collect(),
            space,
        }),
        Output::Labels { labels, label_set } => serde_json::to_vec(&LabelsItem {
            labels: labels
                .iter()
                .map(|prediction| LabelItem {
                    label: &prediction.label,
                    score: prediction.score,
                })
                .collect(),
            label_set,
        }),
        Output::TextRegions(regions) => serde_json::to_vec(&RegionsItem {
            regions: regions
                .iter()
                .map(|region| RegionItem {
                    text: &region.text,
                    confidence: region.confidence,
                    polygon: region.polygon.map(|point| point.map(|value| value as f32)),
                })
                .collect(),
        }),
    };
    item.map_err(|_| Status::internal("could not encode the result"))
}

pub struct HomeNative(pub Arc<State>);

#[tonic::async_trait]
impl home_native_server::HomeNative for HomeNative {
    type DescribeStream = StreamResult<NodeDescriptor>;
    type InvokeStream = StreamResult<InvokeResponse>;

    async fn describe(
        &self,
        request: Request<DescribeRequest>,
    ) -> Result<Response<Self::DescribeStream>, Status> {
        if !request.into_inner().watch {
            let descriptor = self.0.descriptor.borrow().clone();
            return Ok(Response::new(Box::pin(tokio_stream::once(Ok(descriptor)))));
        }
        // A watch ends when the node stops; the client then treats the
        // node's offerings as gone.
        let state = self.0.clone();
        let stream = WatchStream::new(self.0.descriptor.subscribe())
            .take_while(move |_| !state.stopping())
            .map(Ok);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn invoke(
        &self,
        request: Request<Streaming<InvokeRequest>>,
    ) -> Result<Response<Self::InvokeStream>, Status> {
        let mut messages = request.into_inner();
        let first = messages
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the request has no messages"))?;
        let header = first.header.ok_or_else(|| {
            Status::invalid_argument("the first message must carry the request header")
        })?;
        let params = check_header(&header)?;
        // Resolve the model before reading the body so a request that cannot
        // be served fails without uploading it.
        self.0.select(&header.contract, header.model.as_ref())?;
        let body = read_body(first.body, &mut messages, body_limit(&header.contract)).await?;
        let input = match header.contract.as_str() {
            EMBED_TEXT => Input::Text(
                String::from_utf8(body)
                    .map_err(|_| Status::invalid_argument("text must be UTF-8"))?,
            ),
            EMBED_IMAGE => Input::Image(body),
            CLASSIFY_IMAGE => Input::Classify {
                image: body,
                top_k: params.top_k,
            },
            OCR => Input::Ocr(body),
            _ => Input::Face(body),
        };
        let (worker, config) = self.0.select(&header.contract, header.model.as_ref())?;
        let output = worker.infer(input).await?;
        let response = InvokeResponse {
            header: Some(ResponseHeader {
                model: Some(model_ref(&config)),
                content_type: RESPONSE_TYPE.into(),
            }),
            body: encode(config.space_id.as_deref().unwrap_or_default(), &output)?,
        };
        Ok(Response::new(Box::pin(tokio_stream::once(Ok(response)))))
    }
}

pub struct Control(pub Arc<State>);

#[tonic::async_trait]
impl control_server::Control for Control {
    type WatchStatusStream = StreamResult<StatusSnapshot>;
    type TailLogsStream = StreamResult<LogEntry>;

    async fn get_status(&self, _: Request<()>) -> Result<Response<StatusSnapshot>, Status> {
        Ok(Response::new(self.0.status.borrow().clone()))
    }

    async fn watch_status(
        &self,
        _: Request<()>,
    ) -> Result<Response<Self::WatchStatusStream>, Status> {
        let state = self.0.clone();
        let final_status = tokio_stream::iter(std::iter::once_with(move || {
            Ok(state.status.borrow().clone())
        }));
        let stream = WatchStream::new(self.0.status.subscribe())
            .take_while(|status| status.phase != Phase::Stopping as i32)
            .map(Ok)
            .chain(final_status);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn tail_logs(
        &self,
        request: Request<TailLogsRequest>,
    ) -> Result<Response<Self::TailLogsStream>, Status> {
        let request = request.into_inner();
        let severity = Severity::try_from(request.min_severity)
            .map_err(|_| Status::invalid_argument("invalid log severity"))?;
        let min = if severity == Severity::Unspecified {
            Severity::Info as i32
        } else {
            severity as i32
        };
        let (rx, backlog) = {
            let logs = self.0.logs.lock().unwrap();
            let start = logs.len().saturating_sub(request.backlog_lines as usize);
            (
                self.0.live_logs.subscribe(),
                logs.iter()
                    .skip(start)
                    .filter(|log| log.severity >= min)
                    .cloned()
                    .collect::<Vec<_>>(),
            )
        };
        let history = tokio_stream::iter(backlog.into_iter().map(Ok));
        if request.follow {
            let state = self.0.clone();
            let live = BroadcastStream::new(rx)
                .take_while(move |_| !state.stopping())
                .filter_map(move |log| match log {
                    Ok(log) if log.severity >= min => Some(Ok(log)),
                    Ok(_) => None,
                    Err(_) => Some(Err(Status::resource_exhausted("log consumer fell behind"))),
                });
            Ok(Response::new(Box::pin(history.chain(live))))
        } else {
            Ok(Response::new(Box::pin(history)))
        }
    }

    async fn shutdown(&self, request: Request<ShutdownRequest>) -> Result<Response<()>, Status> {
        if !self.0.authorized(&request) {
            return Err(Status::permission_denied(
                "shutdown needs the token from lumid.token",
            ));
        }
        self.0.log(Severity::Info, "Shutdown requested".into());
        self.0.request_stop();
        Ok(Response::new(()))
    }
}

#[cfg(test)]
mod contract_files;

#[cfg(test)]
mod tests {
    use super::*;
    use lumi_core::Backend;

    fn header(contract: &str, content_type: &str, params: &str) -> RequestHeader {
        RequestHeader {
            contract: contract.into(),
            model: None,
            content_type: content_type.into(),
            params: params.into(),
        }
    }

    fn base() -> ConfiguredModel {
        ConfiguredModel {
            id: lumi_core::siglip2::MODEL_ID.into(),
            revision: "v1".into(),
            space_id: Some("siglip2-base-patch16-224/v1".into()),
            dataset: None,
            manifest: "unused".into(),
            backend: Backend::Cpu,
        }
    }

    fn bioclip() -> ConfiguredModel {
        ConfiguredModel {
            id: lumi_core::bioclip::MODEL_ID.into(),
            revision: "v1".into(),
            space_id: None,
            dataset: None,
            manifest: "unused".into(),
            backend: Backend::Cpu,
        }
    }

    #[test]
    fn headers_follow_the_contracts() {
        for valid in [
            header(EMBED_TEXT, "text/plain; charset=utf-8", ""),
            header(EMBED_TEXT, "TEXT/PLAIN", "{}"),
            header(EMBED_IMAGE, "image/webp", " {} "),
            header(FACE_RECOGNIZE, "image/jpeg", ""),
            header(FACE_RECOGNIZE, "", ""),
            header(CLASSIFY_IMAGE, "image/webp", ""),
            header(OCR, "image/png", ""),
        ] {
            assert!(check_header(&valid).is_ok(), "{valid:?}");
        }
        let top_k = |params: &str| {
            check_header(&header(CLASSIFY_IMAGE, "image/webp", params)).map(|p| p.top_k.get())
        };
        assert_eq!(top_k("").unwrap(), DEFAULT_TOP_K);
        assert_eq!(top_k(r#"{"top_k":100}"#).unwrap(), 100);
        for invalid in [
            r#"{"top_k":0}"#,
            r#"{"top_k":101}"#,
            r#"{"top_k":2.5}"#,
            r#"{"top_k":"3"}"#,
            r#"{"top_k":3,"threshold":0.5}"#,
        ] {
            assert_eq!(
                top_k(invalid).unwrap_err().code(),
                tonic::Code::InvalidArgument,
                "{invalid}"
            );
        }
        let code = |h: RequestHeader| check_header(&h).unwrap_err().code();
        assert_eq!(
            code(header("hn.ocr/2", "image/png", "")),
            tonic::Code::NotFound
        );
        assert_eq!(
            code(header(OCR, "image/png", r#"{"top_k":3}"#)),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            code(header(EMBED_TEXT, "text/plain; charset=latin1", "")),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            code(header(EMBED_IMAGE, "image/heic", "")),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            code(header(EMBED_IMAGE, "image/png", r#"{"top_k":3}"#)),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            code(header(EMBED_IMAGE, "image/png", "[]")),
            tonic::Code::InvalidArgument
        );
    }

    #[test]
    fn offerings_carry_the_selection_attributes() {
        let text = offering(&base(), EMBED_TEXT, true, None);
        assert!(text.is_default && text.accepts.is_empty());
        assert_eq!(text.max_body_bytes, MAX_TEXT as u64);
        assert_eq!(
            text.attributes["embedding.space"],
            "siglip2-base-patch16-224/v1"
        );
        assert_eq!(text.attributes["embedding.dim"], "768");
        assert_eq!(text.attributes["exec.device"], "cpu");
        assert!(!text.attributes.contains_key("image.scores"));

        let mut metal = base();
        metal.backend = Backend::Metal;
        let gpu = offering(&metal, EMBED_TEXT, true, None);
        assert_eq!(gpu.attributes["exec.device"], "gpu");

        let image = offering(&base(), EMBED_IMAGE, false, None);
        assert!(!image.is_default);
        assert_eq!(image.accepts, IMAGE_TYPES.map(String::from).to_vec());
        assert_eq!(image.attributes["image.scores"], "aesthetic");

        let species = offering(&bioclip(), CLASSIFY_IMAGE, true, Some("TreeOfLife200MCore"));
        assert_eq!(species.accepts, IMAGE_TYPES.map(String::from).to_vec());
        assert_eq!(species.attributes.len(), 3);
        assert_eq!(species.attributes["classify.domain"], "species");
        assert_eq!(
            species.attributes["classify.label_set"],
            "TreeOfLife200MCore"
        );

        let mut ocr = base();
        ocr.id = lumi_core::ocr::MODEL_ID.into();
        ocr.space_id = None;
        let text = offering(&ocr, OCR, true, None);
        assert_eq!(text.accepts, IMAGE_TYPES.map(String::from).to_vec());
        assert_eq!(text.attributes.len(), 2);
        assert_eq!(text.attributes["ocr.languages"], lumi_core::ocr::LANGUAGES);
    }

    #[test]
    fn results_encode_as_contract_items() {
        let text: serde_json::Value =
            serde_json::from_slice(&encode("s/v1", &Output::TextEmbedding(vec![0.5])).unwrap())
                .unwrap();
        assert_eq!(
            text,
            serde_json::json!({"embedding": [0.5], "space": "s/v1"})
        );

        let image: serde_json::Value = serde_json::from_slice(
            &encode(
                "s/v1",
                &Output::ImageEmbedding {
                    embedding: vec![0.25],
                    aesthetic_score: 5.5,
                },
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(image["scores"]["aesthetic"], 5.5);

        let face = lumi_core::face::Face {
            bounds: [10.0, 20.0, 30.0, 40.0],
            confidence: 0.9,
            landmarks: [[1.0, 2.0]; 5],
            embedding: [0.0; lumi_core::face::EMBEDDING_DIM],
        };
        let faces: serde_json::Value =
            serde_json::from_slice(&encode("yunet-sface/v1", &Output::Faces(vec![face])).unwrap())
                .unwrap();
        assert_eq!(
            faces["faces"][0]["box"],
            serde_json::json!({"x": 10.0, "y": 20.0, "width": 30.0, "height": 40.0})
        );
        assert_eq!(faces["faces"][0]["landmarks"].as_array().unwrap().len(), 5);
        assert_eq!(
            faces["faces"][0]["embedding"].as_array().unwrap().len(),
            lumi_core::face::EMBEDDING_DIM
        );
        assert_eq!(faces["space"], "yunet-sface/v1");

        let labels = Output::Labels {
            labels: vec![lumi_core::bioclip::Prediction {
                label: "Cardinalis cardinalis".into(),
                score: 0.75,
            }],
            label_set: "TreeOfLife200MCore".into(),
        };
        let labels: serde_json::Value =
            serde_json::from_slice(&encode("", &labels).unwrap()).unwrap();
        assert_eq!(
            labels,
            serde_json::json!({
                "labels": [{"label": "Cardinalis cardinalis", "score": 0.75}],
                "label_set": "TreeOfLife200MCore"
            })
        );

        let regions = Output::TextRegions(vec![lumi_core::ocr::TextRegion {
            text: "EXIT".into(),
            confidence: 0.5,
            polygon: [[10, 12], [80, 12], [80, 40], [10, 40]],
        }]);
        let regions: serde_json::Value =
            serde_json::from_slice(&encode("", &regions).unwrap()).unwrap();
        assert_eq!(
            regions,
            serde_json::json!({"regions": [{
                "text": "EXIT",
                "confidence": 0.5,
                "polygon": [[10.0, 12.0], [80.0, 12.0], [80.0, 40.0], [10.0, 40.0]]
            }]})
        );
    }

    #[test]
    fn selection_reports_protocol_statuses() {
        let state = State::new(
            "test".into(),
            SystemTime::now().into(),
            "lumi".into(),
            Some(lumi_core::siglip2::MODEL_ID.into()),
            &[base()],
            None,
        );
        let code = |contract: &str, model: Option<ModelRef>| {
            state
                .select(contract, model.as_ref())
                .err()
                .map(|s| s.code())
        };
        assert_eq!(code(EMBED_TEXT, None), Some(tonic::Code::Unavailable));
        assert_eq!(code(FACE_RECOGNIZE, None), Some(tonic::Code::NotFound));
        let other = ModelRef {
            id: "other".into(),
            revision: String::new(),
        };
        assert_eq!(code(EMBED_TEXT, Some(other)), Some(tonic::Code::NotFound));
        let stale = ModelRef {
            id: lumi_core::siglip2::MODEL_ID.into(),
            revision: "v0".into(),
        };
        assert_eq!(code(EMBED_TEXT, Some(stale)), Some(tonic::Code::NotFound));
        assert_eq!(state.descriptor.borrow().offerings.len(), 0);
        assert_eq!(state.descriptor.borrow().protocol_version, PROTOCOL_VERSION);
    }

    fn node(token: Option<&str>) -> Arc<State> {
        Arc::new(State::new(
            "test".into(),
            SystemTime::now().into(),
            "lumi".into(),
            None,
            &[base(), bioclip()],
            token.map(str::to_owned),
        ))
    }

    fn shutdown_request(authorization: Option<&str>) -> Request<ShutdownRequest> {
        let mut request = Request::new(ShutdownRequest {});
        if let Some(value) = authorization {
            request
                .metadata_mut()
                .insert("authorization", value.parse().unwrap());
        }
        request
    }

    #[tokio::test]
    async fn shutdown_needs_the_token() {
        use control_server::Control as _;
        let state = node(Some("secret"));
        let control = Control(state.clone());
        for denied in [
            None,
            Some("secret"),
            Some("Bearer other"),
            Some("Bearer secre"),
        ] {
            let status = control
                .shutdown(shutdown_request(denied))
                .await
                .unwrap_err();
            assert_eq!(status.code(), tonic::Code::PermissionDenied, "{denied:?}");
            assert!(!*state.stop_requested().borrow());
        }
        control
            .shutdown(shutdown_request(Some("Bearer secret")))
            .await
            .unwrap();
        assert!(*state.stop_requested().borrow());

        // Without a token, no caller can stop the node.
        let tokenless = Control(node(None));
        let status = tokenless
            .shutdown(shutdown_request(Some("Bearer ")))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::PermissionDenied);
    }

    #[test]
    fn status_reports_the_process_and_download_progress() {
        let state = node(None);
        let bioclip = lumi_core::bioclip::MODEL_ID;
        let model = |state: &State| {
            state
                .status
                .borrow()
                .models
                .iter()
                .find(|m| m.model.as_ref().unwrap().id == bioclip)
                .cloned()
                .unwrap()
        };
        assert_eq!(state.status.borrow().pid, std::process::id());
        assert_eq!(model(&state).phase, ModelPhase::Loading as i32);

        state.model_download(bioclip, 10, Some(100));
        let downloading = model(&state);
        assert_eq!(downloading.phase, ModelPhase::Downloading as i32);
        assert_eq!(
            downloading.download,
            Some(DownloadProgress {
                bytes_done: 10,
                bytes_total: Some(100)
            })
        );
        assert_eq!(state.status.borrow().phase, Phase::Starting as i32);

        state.model_phase(bioclip, ModelPhase::Loading, None, None);
        assert_eq!(model(&state).download, None);

        // Without a SigLIP 2 default, embedding requests find no model.
        let missing = state.select(EMBED_TEXT, None).err().map(|s| s.code());
        assert_eq!(missing, Some(tonic::Code::NotFound));
    }
}
