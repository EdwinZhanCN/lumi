//! BioCLIP 2 vision inference and zero-shot classification.

mod dataset;
mod preprocess;

use std::{num::NonZeroUsize, path::Path, time::Duration};

use half::f16;
use iree_runtime::{BufferView, ElementType, Session};

use crate::{
    Backend, Error, InferenceDevice,
    batching::{BatchConfig, BioClipBatcher},
    repository::{Manifest, repository_error},
};

pub const IMAGE_SHAPE: [usize; 3] = [3, 224, 224];
pub const INPUT_ELEMENTS: usize = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * IMAGE_SHAPE[2];
pub const EMBEDDING_DIM: usize = 768;
pub type Embedding = [f32; EMBEDDING_DIM];

const ENTRY_POINT: &str = "module.main";
pub const MODEL_ID: &str = lumi_config::catalog::BIOCLIP_2;

#[derive(Debug)]
pub struct Prediction {
    pub label: String,
    /// Softmax probability over the reranked HNSW candidates.
    pub score: f32,
}

/// Zero-shot species classification against one indexed TreeOfLife dataset.
pub struct BioClip2Classifier {
    dataset_id: String,
    dataset: dataset::Dataset,
    batcher: BioClipBatcher,
}

impl BioClip2Classifier {
    /// Loads the selected backend and the requested dataset, or the manifest default.
    pub fn load(
        manifest_path: &Path,
        backend: Backend,
        dataset_id: Option<&str>,
    ) -> Result<Self, Error> {
        let root = manifest_path.parent().unwrap_or_else(|| Path::new(""));
        let manifest = Manifest::read(manifest_path)?;
        if manifest.model_id != MODEL_ID {
            return Err(repository_error(
                manifest_path,
                "expected a BioCLIP 2 model bundle",
            ));
        }
        let build = manifest.select_vision(manifest_path, backend)?;
        let files = manifest.select_dataset(manifest_path, dataset_id)?;
        let (max_batch_size, max_queue_delay) = match backend {
            Backend::Cpu => (build.max_batch, Duration::from_millis(2)),
            Backend::Metal | Backend::Cuda | Backend::Vulkan => (NonZeroUsize::MIN, Duration::ZERO),
        };
        let device = InferenceDevice::open(backend)?;
        let (vmfb, verified) = build.vmfb.open(root)?;
        drop(verified);
        let vision = BioClip2Vision::load(&device, &vmfb)?;
        let dataset = dataset::Dataset::load(root, files)?;
        let batcher = BioClipBatcher::start(
            vision,
            BatchConfig {
                max_batch_size,
                queue_capacity: NonZeroUsize::new(32).unwrap(),
                max_queue_delay,
            },
        )
        .map_err(|err| Error::StartWorker(err.to_string()))?;
        Ok(Self {
            dataset_id: files.id.clone(),
            dataset,
            batcher,
        })
    }

    pub fn model_id(&self) -> &'static str {
        MODEL_ID
    }

    pub fn dataset_id(&self) -> &str {
        &self.dataset_id
    }

    /// Decodes the image and classifies it on a blocking caller thread.
    /// Callers can submit different images concurrently to share CPU batches.
    /// Returns up to 200 candidates in descending score order.
    pub fn classify_image(
        &self,
        image: &[u8],
        top_k: NonZeroUsize,
    ) -> Result<Vec<Prediction>, Error> {
        self.classify_tensor(&preprocess::decode(image)?, top_k)
    }

    /// Classifies one normalized RGB image in NCHW order.
    pub fn classify_tensor(
        &self,
        pixels: &[f32],
        top_k: NonZeroUsize,
    ) -> Result<Vec<Prediction>, Error> {
        let result = self.batcher.submit(pixels)?.blocking_resolve()?;
        self.dataset.predict(&result.embedding, top_k.get())
    }
}

/// One loaded vision session. Each session runs one call at a time.
pub struct BioClip2Vision {
    session: Session,
}

impl BioClip2Vision {
    /// Loads a VMFB compiled for the selected device.
    pub fn load(device: &InferenceDevice, path: &Path) -> Result<Self, Error> {
        let load_error = |source| Error::LoadModel {
            path: path.to_path_buf(),
            source,
        };
        let session = Session::from_file(&device.device, path).map_err(load_error)?;
        let function = session.lookup_function(ENTRY_POINT).map_err(load_error)?;
        if function.calling_convention() != "0r_r" {
            return Err(Error::IncompatibleModel(format!(
                "{ENTRY_POINT} must take one tensor and return one tensor"
            )));
        }
        Ok(Self { session })
    }

    /// Encodes one preprocessed RGB image in NCHW layout.
    ///
    /// The input values are already resized, cropped, and normalized according
    /// to the BioCLIP 2 image transform. Returns the raw image embedding.
    pub fn encode(&mut self, pixels: &[f32]) -> Result<Embedding, Error> {
        let pixels = prepare_image(pixels)?;
        let mut embeddings = self.encode_half_batch(&pixels)?;
        Ok(embeddings.remove(0))
    }

    /// Encodes contiguous images in `[B, 3, 224, 224]` order. The loaded
    /// VMFB must support the requested batch size.
    pub fn encode_batch(&mut self, pixels: &[f32]) -> Result<Vec<Embedding>, Error> {
        if pixels.is_empty() || !pixels.len().is_multiple_of(INPUT_ELEMENTS) {
            return Err(Error::InvalidInput(format!(
                "BioCLIP 2 expects a nonempty batch of {INPUT_ELEMENTS}-element images, got {} values",
                pixels.len()
            )));
        }
        self.encode_half_batch(&to_half(pixels)?)
    }

    pub(crate) fn encode_half_batch(&mut self, pixels: &[f16]) -> Result<Vec<Embedding>, Error> {
        let batch_size = pixels.len() / INPUT_ELEMENTS;
        let [channels, height, width] = IMAGE_SHAPE;
        let input = BufferView::from_slice(
            self.session.device(),
            &[batch_size, channels, height, width],
            pixels,
        )?;
        let mut call = self.session.call(ENTRY_POINT)?;
        let outputs = call.invoke_with(&[&input])?;
        let [output] = outputs.as_slice() else {
            return Err(Error::IncompatibleModel(format!(
                "BioCLIP 2 must return one tensor, got {}",
                outputs.len()
            )));
        };
        let shape = output.shape();
        let element_type = output.element_type();
        let expected = [batch_size, EMBEDDING_DIM];
        if shape != expected || element_type != ElementType::FLOAT16 {
            return Err(Error::IncompatibleModel(format!(
                "expected BioCLIP 2 output f16{expected:?}, got {element_type}{shape:?}"
            )));
        }

        let values = output.to_vec::<f16>()?;
        let mut embeddings = Vec::with_capacity(batch_size);
        for row in values.as_chunks::<EMBEDDING_DIM>().0 {
            let embedding = row.map(f16::to_f32);
            if embedding.iter().any(|value| !value.is_finite())
                || embedding.iter().all(|&v| v == 0.0)
            {
                return Err(Error::IncompatibleModel(
                    "BioCLIP 2 returned a non-finite or zero embedding".into(),
                ));
            }
            embeddings.push(embedding);
        }
        Ok(embeddings)
    }
}

pub(crate) fn prepare_image(pixels: &[f32]) -> Result<Vec<f16>, Error> {
    if pixels.len() != INPUT_ELEMENTS {
        return Err(Error::InvalidInput(format!(
            "BioCLIP 2 expects {INPUT_ELEMENTS} NCHW values, got {}",
            pixels.len()
        )));
    }
    to_half(pixels)
}

fn to_half(pixels: &[f32]) -> Result<Vec<f16>, Error> {
    let pixels: Vec<_> = pixels.iter().copied().map(f16::from_f32).collect();
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(
            "BioCLIP 2 pixels must convert to finite FP16 values".into(),
        ));
    }
    Ok(pixels)
}
