//! Local model inference for Lumi.

pub mod batching;
pub mod bioclip;
pub mod face;
mod imaging;
pub mod ocr;
mod repository;
pub mod siglip2;

use std::collections::VecDeque;

use iree_runtime::{BufferView, Device, Fence, Instance, PendingCall, Semaphore, Session};

/// Calls in flight on a GPU for the models that submit one input at a time.
const GPU_IN_FLIGHT: usize = 4;

/// Invokes `entry` once for each of `count` inputs, in input order.
///
/// Without a ring, each call runs synchronously, which is how CPU sessions
/// run. With a ring, the calls are `$async` submissions with at most
/// `ring.slots()` in flight, which is how GPU sessions run.
pub(crate) fn invoke_each<T>(
    session: &Session,
    entry: &str,
    ring: Option<&mut SemaphoreRing>,
    count: usize,
    mut input: impl FnMut(usize) -> Result<BufferView, Error>,
    mut output: impl FnMut(usize, Vec<BufferView>) -> Result<T, Error>,
) -> Result<Vec<T>, Error> {
    let mut results = Vec::with_capacity(count);
    let Some(ring) = ring else {
        for index in 0..count {
            let view = input(index)?;
            results.push(output(index, session.call(entry)?.invoke_with(&[&view])?)?);
        }
        return Ok(results);
    };
    let mut in_flight: VecDeque<(usize, PendingCall)> = VecDeque::with_capacity(ring.slots());
    for index in 0..count {
        if in_flight.len() == ring.slots()
            && let Some((done, call)) = in_flight.pop_front()
        {
            results.push(output(done, call.wait()?)?);
        }
        let view = input(index)?;
        let call = session
            .call_async(entry)?
            .invoke_async(&[&view], None, ring.next_fence()?)?;
        in_flight.push_back((index, call));
    }
    while let Some((done, call)) = in_flight.pop_front() {
        results.push(output(done, call.wait()?)?);
    }
    Ok(results)
}

/// Fixed-size ring of per-slot semaphores for bounded in-flight `$async` calls.
///
/// Using one [`Semaphore`] per slot ensures out-of-order completions across slots
/// never race on a shared timeline value.
pub struct SemaphoreRing {
    semaphores: Vec<Semaphore>,
    values: Vec<u64>,
    next_slot: usize,
}

impl SemaphoreRing {
    pub fn new(device: &Device, slots: usize) -> Result<Self, Error> {
        let count = slots.max(1);
        let mut semaphores = Vec::with_capacity(count);
        for _ in 0..count {
            semaphores.push(Semaphore::new(device, 0)?);
        }
        Ok(Self {
            semaphores,
            values: vec![0; count],
            next_slot: 0,
        })
    }

    pub fn slots(&self) -> usize {
        self.semaphores.len()
    }

    /// Returns a signal [`Fence`] for the next slot and advances its timeline counter.
    ///
    /// Callers must wait on the previous [`PendingCall`](iree_runtime::PendingCall)
    /// from the same slot before reusing it once `slots` calls are in flight.
    pub fn next_fence(&mut self) -> Result<Fence, Error> {
        let idx = self.next_slot;
        self.next_slot = (idx + 1) % self.semaphores.len();
        self.values[idx] += 1;
        Ok(Fence::at(&self.semaphores[idx], self.values[idx])?)
    }
}

/// Execution backend. The linked IREE runtime must include the corresponding driver.
pub use lumi_config::Backend;

fn driver(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "local-task",
        Backend::Metal => "metal",
        Backend::Cuda => "cuda",
        Backend::Vulkan => "vulkan",
    }
}

/// A local device that can be shared when loading several model sessions.
pub struct InferenceDevice {
    device: Device,
}

impl InferenceDevice {
    pub fn open(backend: Backend) -> Result<Self, Error> {
        let driver = driver(backend);
        let device = Instance::new()
            .and_then(|instance| instance.create_device(driver))
            .map_err(|source| Error::OpenDevice { backend, source })?;
        Ok(Self { device })
    }
}

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to open {backend:?} inference device")]
    OpenDevice {
        backend: Backend,
        #[source]
        source: iree_runtime::Error,
    },
    #[error("failed to load model from {path}")]
    LoadModel {
        path: std::path::PathBuf,
        #[source]
        source: iree_runtime::Error,
    },
    #[error("invalid model input: {0}")]
    InvalidInput(String),
    #[error("incompatible model: {0}")]
    IncompatibleModel(String),
    #[error("model execution failed")]
    Execution(#[from] iree_runtime::Error),
    #[error("inference queue is full")]
    QueueFull,
    #[error("inference worker stopped")]
    WorkerStopped,
    #[error("model repository at {path}: {reason}")]
    Repository {
        path: std::path::PathBuf,
        reason: String,
    },
    #[error("failed to start inference worker: {0}")]
    StartWorker(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semaphore_ring_creates_independent_monotonic_fences() {
        let device = InferenceDevice::open(Backend::Cpu).unwrap();
        let mut ring = SemaphoreRing::new(&device.device, 3).unwrap();
        assert_eq!(ring.slots(), 3);

        let fences: Vec<_> = (0..6).map(|_| ring.next_fence().unwrap()).collect();
        for fence in &fences {
            assert!(!fence.is_signaled().unwrap());
        }
        // Out-of-order signaling across slots succeeds without backward-timeline errors.
        for index in [2, 0, 1, 5, 3, 4] {
            fences[index].signal().unwrap();
            assert!(fences[index].is_signaled().unwrap());
        }
    }
}
