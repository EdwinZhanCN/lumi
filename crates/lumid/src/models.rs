use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel},
    },
    time::{Duration, Instant},
};

use lumi_core::{
    Backend, Error, SemaphoreRing,
    bioclip::{self, BioClip2Classifier, Prediction},
    face::{self, YuNetSFace},
    ocr::{self, PpOcrV6Tiny},
    siglip2::{
        self, MODEL_ID, PendingImageEmbedding, PendingTextEmbedding, SO400M_MODEL_ID, Siglip2,
        Siglip2Base, Siglip2So400m, preprocess_image,
    },
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};
use tonic::Status;

use lumi_config::ConfiguredModel;

const BASE_GPU_IN_FLIGHT: usize = 4;
const SO400M_GPU_IN_FLIGHT: usize = 2;

/// Home Native contracts that Lumi's models serve.
pub const EMBED_TEXT: &str = "hn.embed.text/1";
pub const EMBED_IMAGE: &str = "hn.embed.image/1";
pub const FACE_RECOGNIZE: &str = "hn.face.recognize/1";
pub const CLASSIFY_IMAGE: &str = "hn.classify.image/1";
pub const OCR: &str = "hn.ocr/1";

/// The contracts a configured model serves.
pub fn contracts(id: &str) -> &'static [&'static str] {
    match id {
        MODEL_ID | SO400M_MODEL_ID => &[EMBED_TEXT, EMBED_IMAGE],
        face::MODEL_ID => &[FACE_RECOGNIZE],
        bioclip::MODEL_ID => &[CLASSIFY_IMAGE],
        ocr::MODEL_ID => &[OCR],
        _ => &[],
    }
}

/// The length of the vectors a configured model produces, or zero for a
/// model that produces none.
pub fn embedding_dim(id: &str) -> usize {
    match id {
        MODEL_ID => siglip2::EMBEDDING_DIM,
        SO400M_MODEL_ID => siglip2::SO400M_EMBEDDING_DIM,
        face::MODEL_ID => face::EMBEDDING_DIM,
        _ => 0,
    }
}

/// One model result, before the contract encodes it.
pub enum Output {
    TextEmbedding(Vec<f32>),
    ImageEmbedding {
        embedding: Vec<f32>,
        aesthetic_score: f32,
    },
    Faces(Vec<face::Face>),
    TextRegions(Vec<ocr::TextRegion>),
    Labels {
        labels: Vec<Prediction>,
        label_set: String,
    },
}

pub enum Input {
    Text(String),
    Image(Vec<u8>),
    Face(Vec<u8>),
    Ocr(Vec<u8>),
    Classify { image: Vec<u8>, top_k: NonZeroUsize },
}

enum QueuedInput {
    Text(String),
    Image(Vec<u8>),
    PreparedImage(Vec<f32>),
    /// An encoded image for a model that finds things in it: faces or text.
    Detect(Vec<u8>),
}

struct Job {
    input: QueuedInput,
    result: oneshot::Sender<Result<Output, Status>>,
    _permit: OwnedSemaphorePermit,
}

#[derive(Clone)]
pub struct Worker {
    permits: Arc<Semaphore>,
    runner: Runner,
}

#[derive(Clone)]
enum Runner {
    /// A model thread that takes jobs from a queue.
    Queue {
        tx: SyncSender<Job>,
        image_size: Option<usize>,
    },
    /// A classifier that batches concurrent blocking callers itself.
    Classifier(Arc<BioClip2Classifier>),
}

impl Worker {
    /// The label vocabulary of a classifier.
    pub fn label_set(&self) -> Option<&str> {
        match &self.runner {
            Runner::Classifier(classifier) => Some(classifier.dataset_id()),
            Runner::Queue { .. } => None,
        }
    }

    pub async fn infer(&self, input: Input) -> Result<Output, Status> {
        let permit = Arc::clone(&self.permits)
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("model queue is full"))?;
        let (tx, image_size) = match &self.runner {
            Runner::Classifier(classifier) => {
                let Input::Classify { image, top_k } = input else {
                    return Err(Status::invalid_argument("expected an image to classify"));
                };
                let classifier = Arc::clone(classifier);
                return tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    classifier
                        .classify_image(&image, top_k)
                        .map(|labels| Output::Labels {
                            labels,
                            label_set: classifier.dataset_id().to_owned(),
                        })
                })
                .await
                .map_err(|_| Status::internal("classification task failed"))?
                .map_err(map_error);
            }
            Runner::Queue { tx, image_size } => (tx, *image_size),
        };
        let input = match input {
            Input::Image(bytes) => {
                if let Some(width) = image_size {
                    let pixels =
                        tokio::task::spawn_blocking(move || preprocess_image(&bytes, width))
                            .await
                            .map_err(|_| Status::internal("image preprocessing task failed"))?
                            .map_err(map_error)?;
                    QueuedInput::PreparedImage(pixels)
                } else {
                    QueuedInput::Image(bytes)
                }
            }
            Input::Text(text) => QueuedInput::Text(text),
            Input::Face(bytes) | Input::Ocr(bytes) => QueuedInput::Detect(bytes),
            Input::Classify { .. } => {
                return Err(Status::invalid_argument("model does not classify images"));
            }
        };
        let (result, response) = oneshot::channel();
        match tx.try_send(Job {
            input,
            result,
            _permit: permit,
        }) {
            Ok(()) => response
                .await
                .map_err(|_| Status::unavailable("model stopped"))?,
            Err(TrySendError::Full(_)) => Err(Status::resource_exhausted("model queue is full")),
            Err(TrySendError::Disconnected(_)) => Err(Status::unavailable("model stopped")),
        }
    }
}

enum Loaded {
    Base(Siglip2Base),
    So400m(Siglip2So400m),
    Face(YuNetSFace),
    Ocr(PpOcrV6Tiny),
    Species(BioClip2Classifier),
}

impl Loaded {
    fn load(config: &ConfiguredModel) -> Result<Self, Error> {
        match config.id.as_str() {
            MODEL_ID => Siglip2Base::load(&config.manifest, config.backend).map(Self::Base),
            SO400M_MODEL_ID => {
                Siglip2So400m::load(&config.manifest, config.backend).map(Self::So400m)
            }
            face::MODEL_ID => YuNetSFace::load(&config.manifest, config.backend).map(Self::Face),
            ocr::MODEL_ID => PpOcrV6Tiny::load(&config.manifest, config.backend).map(Self::Ocr),
            bioclip::MODEL_ID => BioClip2Classifier::load(
                &config.manifest,
                config.backend,
                config.dataset.as_deref(),
            )
            .map(Self::Species),
            _ => Err(Error::InvalidInput(format!("unknown model {}", config.id))),
        }
    }

    fn warmup(&mut self) -> Result<(), Error> {
        fn warm<const DIM: usize>(model: &mut Siglip2<DIM>) -> Result<(), Error> {
            model.encode_text("warmup")?;
            model.encode_image_tensor(&vec![0.0; 3 * model.image_size().pow(2)])?;
            Ok(())
        }
        match self {
            Self::Base(model) => warm(model),
            Self::So400m(model) => warm(model),
            Self::Face(model) => model.warmup(),
            Self::Ocr(model) => model.warmup(),
            Self::Species(classifier) => classifier
                .classify_tensor(&vec![0.0; bioclip::INPUT_ELEMENTS], NonZeroUsize::MIN)
                .map(drop),
        }
    }

    /// Serves the queue of a warm model on the current thread, after sending
    /// its handle through `ready`.
    fn serve(
        self,
        config: ConfiguredModel,
        queue_capacity: usize,
        ready: oneshot::Sender<Result<Worker, Error>>,
    ) {
        let permits = Arc::new(Semaphore::new(queue_capacity));
        // The classifier batches its blocking callers on its own thread, so
        // this thread has nothing left to do.
        let model = match self {
            Self::Species(classifier) => {
                let _ = ready.send(Ok(Worker {
                    permits,
                    runner: Runner::Classifier(Arc::new(classifier)),
                }));
                return;
            }
            model => model,
        };
        let image_size = match &model {
            Self::Base(model) => Some(model.image_size()),
            Self::So400m(model) => Some(model.image_size()),
            Self::Face(_) | Self::Ocr(_) | Self::Species(_) => None,
        };
        let (tx, rx) = sync_channel(queue_capacity);
        let worker = Worker {
            permits,
            runner: Runner::Queue { tx, image_size },
        };
        if ready.send(Ok(worker)).is_err() {
            return;
        }
        match model {
            Self::Base(model) => start_siglip2(model, config, rx, BASE_GPU_IN_FLIGHT),
            Self::So400m(model) => start_siglip2(model, config, rx, SO400M_GPU_IN_FLIGHT),
            Self::Face(mut model) => run_detector(rx, "a face image", |bytes| {
                model.recognize(bytes).map(Output::Faces)
            }),
            Self::Ocr(mut model) => run_detector(rx, "an image with text", |bytes| {
                model.recognize(bytes).map(Output::TextRegions)
            }),
            Self::Species(_) => unreachable!("the classifier runs on its own thread"),
        }
    }
}

impl Worker {
    /// Starts a thread that loads the model, warms it up and then serves its
    /// queue, and calls `warming_up` between the first two steps. The
    /// receiver resolves once the model is warm.
    ///
    /// The model stays on that one thread because IREE's CUDA driver makes a
    /// device's context current only on the thread that created the device.
    pub fn start(
        config: ConfiguredModel,
        queue_capacity: usize,
        warming_up: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<oneshot::Receiver<Result<Worker, Error>>> {
        let (ready, worker) = oneshot::channel();
        std::thread::Builder::new()
            .name(config.id.clone())
            .spawn(move || {
                let loaded = Loaded::load(&config).and_then(|mut loaded| {
                    warming_up();
                    loaded.warmup().map(|()| loaded)
                });
                match loaded {
                    Ok(loaded) => loaded.serve(config, queue_capacity, ready),
                    Err(err) => {
                        let _ = ready.send(Err(err));
                    }
                }
            })?;
        Ok(worker)
    }
}

fn start_siglip2<const DIM: usize>(
    model: Siglip2<DIM>,
    config: ConfiguredModel,
    rx: Receiver<Job>,
    gpu_in_flight: usize,
) {
    if config.backend != Backend::Cpu && model.supports_async() {
        run_gpu_async(model, config, rx, gpu_in_flight);
    } else {
        run(model, rx);
    }
}

enum PendingJob<const DIM: usize> {
    Image(PendingImageEmbedding<DIM>),
    Text(PendingTextEmbedding<DIM>),
}

fn run_gpu_async<const DIM: usize>(
    mut model: Siglip2<DIM>,
    config: ConfiguredModel,
    rx: Receiver<Job>,
    max_in_flight: usize,
) {
    let mut ring = match SemaphoreRing::new(model.device(), max_in_flight) {
        Ok(ring) => ring,
        Err(err) => {
            eprintln!("async GPU pipeline disabled for {}: {err}", config.id);
            run(model, rx);
            return;
        }
    };
    let mut in_flight: VecDeque<(PendingJob<DIM>, oneshot::Sender<Result<Output, Status>>)> =
        VecDeque::with_capacity(max_in_flight);
    loop {
        let next_job = if in_flight.is_empty() {
            match rx.recv() {
                Ok(job) => Some(job),
                Err(_) => break,
            }
        } else if in_flight.len() < max_in_flight {
            match rx.try_recv() {
                Ok(job) => Some(job),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => break,
            }
        } else {
            None
        };

        if let Some(job) = next_job {
            if job.result.is_closed() {
                continue;
            }
            let Job {
                input,
                result,
                _permit: _,
            } = job;
            match submit_async_job(&mut model, &mut ring, input) {
                Ok(call) => in_flight.push_back((call, result)),
                Err(err) => {
                    let _ = result.send(Err(map_error(err)));
                }
            }
            continue;
        }

        if let Some((call, reply)) = in_flight.pop_front() {
            send_pending_reply(call, reply);
        }
    }
    while let Some((call, reply)) = in_flight.pop_front() {
        send_pending_reply(call, reply);
    }
}

fn submit_async_job<const DIM: usize>(
    model: &mut Siglip2<DIM>,
    ring: &mut SemaphoreRing,
    input: QueuedInput,
) -> Result<PendingJob<DIM>, Error> {
    match input {
        QueuedInput::PreparedImage(pixels) => {
            let fence = ring.next_fence()?;
            model
                .encode_image_tensor_async(&pixels, fence)
                .map(PendingJob::Image)
        }
        QueuedInput::Image(bytes) => {
            let pixels = model.prepare_image(&bytes)?;
            let fence = ring.next_fence()?;
            model
                .encode_image_tensor_async(&pixels, fence)
                .map(PendingJob::Image)
        }
        QueuedInput::Text(text) => {
            let fence = ring.next_fence()?;
            model.encode_text_async(&text, fence).map(PendingJob::Text)
        }
        QueuedInput::Detect(_) => Err(Error::InvalidInput("expected an image or text".into())),
    }
}

fn send_pending_reply<const DIM: usize>(
    pending: PendingJob<DIM>,
    reply: oneshot::Sender<Result<Output, Status>>,
) {
    let output = match pending {
        PendingJob::Image(call) => call.wait().map(|image| Output::ImageEmbedding {
            embedding: image.embedding.to_vec(),
            aesthetic_score: image.aesthetic_score,
        }),
        PendingJob::Text(call) => call
            .wait()
            .map(|values| Output::TextEmbedding(values.to_vec())),
    };
    let _ = reply.send(output.map_err(map_error));
}

fn run<const DIM: usize>(mut model: Siglip2<DIM>, rx: Receiver<Job>) {
    let mut deferred = None;
    while let Some(job) = deferred.take().or_else(|| rx.recv().ok()) {
        if job.result.is_closed() {
            continue;
        }
        if matches!(job.input, QueuedInput::Detect(_)) {
            let _ = job
                .result
                .send(Err(Status::invalid_argument("expected an image or text")));
            continue;
        }
        let is_image = matches!(
            job.input,
            QueuedInput::Image(_) | QueuedInput::PreparedImage(_)
        );
        let mut batch = vec![job];
        let deadline = Instant::now() + Duration::from_millis(2);
        while batch.len() < model.max_batch_size() {
            let Ok(next) = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            else {
                break;
            };
            if next.result.is_closed() {
                continue;
            }
            if matches!(next.input, QueuedInput::Detect(_)) {
                let _ = next
                    .result
                    .send(Err(Status::invalid_argument("expected an image or text")));
                continue;
            }
            if matches!(
                next.input,
                QueuedInput::Image(_) | QueuedInput::PreparedImage(_)
            ) != is_image
            {
                deferred = Some(next);
                break;
            }
            batch.push(next);
        }
        if is_image {
            let mut pixels = Vec::new();
            let mut replies = Vec::new();
            for job in batch {
                match job.input {
                    QueuedInput::PreparedImage(image) => {
                        pixels.extend(image);
                        replies.push(job.result);
                    }
                    QueuedInput::Image(bytes) => match model.prepare_image(&bytes) {
                        Ok(image) => {
                            pixels.extend(image);
                            replies.push(job.result);
                        }
                        Err(err) => {
                            let _ = job.result.send(Err(map_error(err)));
                        }
                    },
                    QueuedInput::Text(_) | QueuedInput::Detect(_) => {
                        let _ = job
                            .result
                            .send(Err(Status::invalid_argument("expected an image")));
                    }
                }
            }
            if !replies.is_empty() {
                finish(replies, model.encode_image_tensors(&pixels), |image| {
                    Output::ImageEmbedding {
                        embedding: image.embedding.to_vec(),
                        aesthetic_score: image.aesthetic_score,
                    }
                });
            }
        } else {
            let (texts, replies): (Vec<_>, Vec<_>) = batch
                .into_iter()
                .filter_map(|job| match job.input {
                    QueuedInput::Text(text) => Some((text, job.result)),
                    QueuedInput::Image(_)
                    | QueuedInput::PreparedImage(_)
                    | QueuedInput::Detect(_) => None,
                })
                .unzip();
            let inputs: Vec<_> = texts.iter().map(String::as_str).collect();
            finish(replies, model.encode_text_batch(&inputs), |values| {
                Output::TextEmbedding(values.to_vec())
            });
        }
    }
}

/// Runs a model that takes one encoded image per job.
fn run_detector(
    rx: Receiver<Job>,
    expected: &str,
    mut infer: impl FnMut(&[u8]) -> Result<Output, Error>,
) {
    while let Ok(job) = rx.recv() {
        if job.result.is_closed() {
            continue;
        }
        let QueuedInput::Detect(bytes) = job.input else {
            let _ = job.result.send(Err(Status::invalid_argument(format!(
                "expected {expected}"
            ))));
            continue;
        };
        let _ = job.result.send(infer(&bytes).map_err(map_error));
    }
}

fn finish<T>(
    replies: Vec<oneshot::Sender<Result<Output, Status>>>,
    result: Result<Vec<T>, Error>,
    output: impl Fn(T) -> Output,
) {
    match result {
        Ok(batch) if batch.len() == replies.len() => {
            for (value, reply) in batch.into_iter().zip(replies) {
                let _ = reply.send(Ok(output(value)));
            }
        }
        result => {
            let status = result.err().map_or_else(
                || Status::internal("model returned the wrong batch size"),
                map_error,
            );
            for reply in replies {
                let _ = reply.send(Err(status.clone()));
            }
        }
    }
}

fn map_error(err: Error) -> Status {
    match err {
        Error::InvalidInput(reason) => Status::invalid_argument(reason),
        Error::QueueFull => Status::resource_exhausted("model queue is full"),
        Error::WorkerStopped => Status::unavailable("model stopped"),
        _ => {
            eprintln!("inference failed: {err}");
            Status::internal("model inference failed")
        }
    }
}
