//! Dynamic batching for requests to one loaded BioCLIP 2 encoder.

use std::{
    num::NonZeroUsize,
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
    thread,
    time::{Duration, Instant},
};

use half::f16;
use tokio::sync::oneshot;

use crate::{
    Error,
    bioclip::{BioClip2Vision, Embedding, INPUT_ELEMENTS, prepare_image},
};

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    /// Maximum batch supported by the loaded VMFB and available device memory.
    pub max_batch_size: NonZeroUsize,
    /// Number of waiting requests allowed behind the worker.
    pub queue_capacity: NonZeroUsize,
    /// How long to wait for more requests, measured from the oldest admission.
    /// Time spent waiting for an active inference can exceed this value.
    pub max_queue_delay: Duration,
}

pub struct BatchedEmbedding {
    pub embedding: Embedding,
    pub batch_size: usize,
}

pub struct PendingEmbedding(oneshot::Receiver<Result<BatchedEmbedding, Error>>);

impl PendingEmbedding {
    pub async fn resolve(self) -> Result<BatchedEmbedding, Error> {
        self.0.await.map_err(|_| Error::WorkerStopped)?
    }

    /// Waits for the result on a blocking thread.
    pub fn blocking_resolve(self) -> Result<BatchedEmbedding, Error> {
        self.0.blocking_recv().map_err(|_| Error::WorkerStopped)?
    }
}

/// A FIFO queue feeding one blocking IREE worker. Dropping the queue closes
/// admission. The worker exits after processing any requests still waiting.
pub struct BioClipBatcher {
    sender: SyncSender<Request>,
}

struct Request {
    pixels: Vec<f16>,
    admitted_at: Instant,
    reply: oneshot::Sender<Result<BatchedEmbedding, Error>>,
}

impl BioClipBatcher {
    /// Starts the worker thread, which loads the encoder with `load` and then
    /// serves the queue. Returns once the encoder is loaded.
    ///
    /// Every IREE call for the encoder must happen on one thread: IREE's CUDA
    /// driver makes the device's context current only on the thread that
    /// created the device, so `load` should open the device too.
    pub fn start(
        load: impl FnOnce() -> Result<BioClip2Vision, Error> + Send + 'static,
        config: BatchConfig,
    ) -> Result<Self, Error> {
        let (sender, receiver) = mpsc::sync_channel(config.queue_capacity.get());
        let (loaded, result) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("lumi-bioclip".into())
            .spawn(move || match load() {
                Ok(model) => {
                    let _ = loaded.send(Ok(()));
                    run(model, receiver, config);
                }
                Err(err) => {
                    let _ = loaded.send(Err(err));
                }
            })
            .map_err(|err| Error::StartWorker(err.to_string()))?;
        result.recv().map_err(|_| Error::WorkerStopped)??;
        Ok(Self { sender })
    }

    /// Queues one preprocessed image without waiting for capacity. Dropping the
    /// returned receiver lets the worker skip that request before dispatch.
    pub fn submit(&self, pixels: &[f32]) -> Result<PendingEmbedding, Error> {
        let pixels = prepare_image(pixels)?;
        let (reply, result) = oneshot::channel();
        let request = Request {
            pixels,
            admitted_at: Instant::now(),
            reply,
        };
        self.sender.try_send(request).map_err(|error| match error {
            TrySendError::Full(_) => Error::QueueFull,
            TrySendError::Disconnected(_) => Error::WorkerStopped,
        })?;
        Ok(PendingEmbedding(result))
    }
}

fn run(mut model: BioClip2Vision, queue: Receiver<Request>, config: BatchConfig) {
    let mut batch = Vec::new();
    let mut pixels = Vec::new();
    while let Ok(first) = queue.recv() {
        if first.reply.is_closed() {
            continue;
        }
        let admitted_at = first.admitted_at;
        batch.push(first);
        while batch.len() < config.max_batch_size.get() {
            let next = match queue.try_recv() {
                Ok(next) => next,
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let remaining = config.max_queue_delay.saturating_sub(admitted_at.elapsed());
                    if remaining.is_zero() {
                        break;
                    }
                    match queue.recv_timeout(remaining) {
                        Ok(next) => next,
                        Err(_) => break,
                    }
                }
            };
            if !next.reply.is_closed() {
                batch.push(next);
            }
        }

        batch.retain(|request| !request.reply.is_closed());
        let batch_size = batch.len();
        if batch_size == 0 {
            continue;
        }
        pixels.clear();
        pixels.reserve(batch_size * INPUT_ELEMENTS);
        for request in &batch {
            pixels.extend_from_slice(&request.pixels);
        }
        match model.encode_half_batch(&pixels) {
            Ok(embeddings) => {
                for (request, embedding) in batch.drain(..).zip(embeddings) {
                    let _ = request.reply.send(Ok(BatchedEmbedding {
                        embedding,
                        batch_size,
                    }));
                }
            }
            Err(error) => {
                for request in batch.drain(..) {
                    let _ = request.reply.send(Err(error.clone()));
                }
            }
        }
    }
}
