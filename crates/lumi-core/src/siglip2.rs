//! SigLIP 2 encoders for a shared text and image embedding space.

use std::{io::Cursor, path::Path};

use half::f16;
use image::{ImageReader, imageops};
use iree_runtime::{BufferView, Fence, PendingCall, Session};
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams};

use crate::{
    Backend, Error, InferenceDevice,
    repository::{Artifact, ModelBuild, read_manifest, repository_error, require_v1},
};

pub const MODEL_ID: &str = lumi_config::catalog::SIGLIP2_BASE;
pub const EMBEDDING_DIM: usize = 768;
pub const SO400M_MODEL_ID: &str = lumi_config::catalog::SIGLIP2_SO400M;
pub const SO400M_EMBEDDING_DIM: usize = 1152;
pub const TOKEN_COUNT: usize = 64;
pub type Embedding<const DIM: usize = EMBEDDING_DIM> = [f32; DIM];

/// SigLIP 2 Base with 224 × 224 images and 768-dimensional embeddings.
pub type Siglip2Base = Siglip2<EMBEDDING_DIM>;
/// SigLIP 2 SO400M with 384 × 384 images and 1152-dimensional embeddings.
pub type Siglip2So400m = Siglip2<SO400M_EMBEDDING_DIM>;
const TEXT_FUNCTION: &str = "module.encode_text";
const IMAGE_FUNCTION: &str = "module.encode_image";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    model_id: String,
    tokenizer: Artifact,
    encoder: Vec<ModelBuild>,
}

#[derive(Debug)]
pub struct ImageEmbedding<const DIM: usize = EMBEDDING_DIM> {
    pub embedding: Embedding<DIM>,
    pub aesthetic_score: f32,
}

/// One IREE session hosting both towers and the vision tower's aesthetic head.
pub struct Siglip2<const DIM: usize> {
    session: Session,
    tokenizer: Tokenizer,
    max_batch_size: usize,
    image_size: usize,
    supports_async: bool,
}

/// An in-flight async SigLIP 2 image encoding request.
pub struct PendingImageEmbedding<const DIM: usize = EMBEDDING_DIM> {
    call: PendingCall,
}

impl<const DIM: usize> PendingImageEmbedding<DIM> {
    pub fn is_ready(&self) -> Result<bool, Error> {
        Ok(self.call.is_ready()?)
    }

    pub fn wait(self) -> Result<ImageEmbedding<DIM>, Error> {
        let outputs = self.call.wait()?;
        Ok(parse_image_outputs(&outputs, 1)?.remove(0))
    }
}

/// An in-flight async SigLIP 2 text encoding request.
pub struct PendingTextEmbedding<const DIM: usize = EMBEDDING_DIM> {
    call: PendingCall,
}

impl<const DIM: usize> PendingTextEmbedding<DIM> {
    pub fn is_ready(&self) -> Result<bool, Error> {
        Ok(self.call.is_ready()?)
    }

    pub fn wait(self) -> Result<Embedding<DIM>, Error> {
        let outputs = self.call.wait()?;
        Ok(parse_text_outputs(&outputs, 1)?.remove(0))
    }
}

impl<const DIM: usize> Siglip2<DIM> {
    pub fn load(path: &Path, backend: Backend) -> Result<Self, Error> {
        let (model_id, image_size) = match DIM {
            EMBEDDING_DIM => (MODEL_ID, 224),
            SO400M_EMBEDDING_DIM => (SO400M_MODEL_ID, 384),
            _ => {
                return Err(Error::IncompatibleModel(format!(
                    "unsupported SigLIP 2 embedding dimension {DIM}"
                )));
            }
        };
        let manifest: Manifest = read_manifest(path)?;
        require_v1(path, manifest.schema_version)?;
        if manifest.model_id != model_id {
            return Err(repository_error(path, format!("expected {model_id}")));
        }
        let build = ModelBuild::select(&manifest.encoder, path, backend)?;
        let root = path.parent().unwrap_or_else(|| Path::new(""));
        let (tokenizer_path, bytes) = manifest.tokenizer.open(root)?;
        let mut tokenizer =
            Tokenizer::from_bytes(&bytes).map_err(|err| repository_error(&tokenizer_path, err))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: TOKEN_COUNT,
                ..TruncationParams::default()
            }))
            .map_err(|err| repository_error(&tokenizer_path, err))?;
        drop(bytes);

        let device = InferenceDevice::open(backend)?;
        let (vmfb, verified) = build.vmfb.open(root)?;
        drop(verified);
        let load_error = |source| Error::LoadModel {
            path: vmfb.clone(),
            source,
        };
        let session = Session::from_file(&device.device, &vmfb).map_err(load_error)?;
        for (name, convention) in [(TEXT_FUNCTION, "0r_r"), (IMAGE_FUNCTION, "0r_rr")] {
            let function = session.lookup_function(name).map_err(load_error)?;
            if function.calling_convention() != convention {
                return Err(Error::IncompatibleModel(format!(
                    "unexpected SigLIP calling convention for {name}"
                )));
            }
        }
        let supports_async = session.lookup_async_function(TEXT_FUNCTION).is_ok()
            && session.lookup_async_function(IMAGE_FUNCTION).is_ok();
        Ok(Self {
            session,
            tokenizer,
            max_batch_size: build.max_batch.get(),
            image_size,
            supports_async,
        })
    }

    pub fn device(&self) -> &iree_runtime::Device {
        self.session.device()
    }

    pub fn supports_async(&self) -> bool {
        self.supports_async
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn image_size(&self) -> usize {
        self.image_size
    }

    pub fn token_ids(&self, text: &str) -> Result<[i32; TOKEN_COUNT], Error> {
        let tokens = self
            .tokenizer
            .encode(text, true)
            .map_err(|err| Error::InvalidInput(format!("SigLIP tokenization failed: {err}")))?;
        let ids: &[u32; TOKEN_COUNT] = tokens.get_ids().try_into().map_err(|_| {
            Error::IncompatibleModel(format!(
                "SigLIP tokenizer must produce {TOKEN_COUNT} tokens"
            ))
        })?;
        Ok(ids.map(|id| id as i32))
    }

    pub fn encode_text(&mut self, text: &str) -> Result<Embedding<DIM>, Error> {
        Ok(self.encode_text_batch(&[text])?.remove(0))
    }

    pub fn encode_text_batch(&mut self, texts: &[&str]) -> Result<Vec<Embedding<DIM>>, Error> {
        let batch = texts.len();
        self.check_batch(batch)?;
        let mut tokens = Vec::with_capacity(batch * TOKEN_COUNT);
        for text in texts {
            tokens.extend(self.token_ids(text)?);
        }
        let input = BufferView::from_slice(self.session.device(), &[batch, TOKEN_COUNT], &tokens)?;
        let outputs = self.session.call(TEXT_FUNCTION)?.invoke_with(&[&input])?;
        parse_text_outputs(&outputs, batch)
    }

    /// Enqueues one text encoding call onto the `$async` entry point.
    pub fn encode_text_async(
        &mut self,
        text: &str,
        signal: Fence,
    ) -> Result<PendingTextEmbedding<DIM>, Error> {
        let tokens = self.token_ids(text)?;
        let input = BufferView::from_slice(self.session.device(), &[1, TOKEN_COUNT], &tokens)?;
        let call = self
            .session
            .call_async(TEXT_FUNCTION)?
            .invoke_async(&[&input], None, signal)?;
        Ok(PendingTextEmbedding { call })
    }

    pub fn encode_image(&mut self, image: &[u8]) -> Result<ImageEmbedding<DIM>, Error> {
        self.encode_image_tensor(&self.prepare_image(image)?)
    }

    /// Decodes an image into the normalized NCHW tensor for this model.
    pub fn prepare_image(&self, image: &[u8]) -> Result<Vec<f32>, Error> {
        preprocess_image(image, self.image_size)
    }

    pub fn encode_image_tensor(&mut self, pixels: &[f32]) -> Result<ImageEmbedding<DIM>, Error> {
        let elements = 3 * self.image_size * self.image_size;
        if pixels.len() != elements {
            return Err(Error::InvalidInput(format!(
                "SigLIP expects {elements} values for one image"
            )));
        }
        Ok(self.encode_image_tensors(pixels)?.remove(0))
    }

    /// Encodes contiguous normalized RGB images in `[B, 3, H, W]` order.
    pub fn encode_image_tensors(
        &mut self,
        pixels: &[f32],
    ) -> Result<Vec<ImageEmbedding<DIM>>, Error> {
        let width = self.image_size;
        let elements = 3 * width * width;
        if !pixels.len().is_multiple_of(elements) {
            return Err(Error::InvalidInput(format!(
                "SigLIP expects {elements} NCHW values per image"
            )));
        }
        let batch = pixels.len() / elements;
        self.check_batch(batch)?;
        let pixels = prepare_image_f16(pixels, self.image_size)?;
        let input =
            BufferView::from_slice(self.session.device(), &[batch, 3, width, width], &pixels)?;
        let outputs = self.session.call(IMAGE_FUNCTION)?.invoke_with(&[&input])?;
        parse_image_outputs(&outputs, batch)
    }

    /// Enqueues one normalized `[3, H, W]` RGB image onto the `$async` entry point.
    pub fn encode_image_tensor_async(
        &mut self,
        pixels: &[f32],
        signal: Fence,
    ) -> Result<PendingImageEmbedding<DIM>, Error> {
        let width = self.image_size;
        let elements = 3 * width * width;
        if pixels.len() != elements {
            return Err(Error::InvalidInput(format!(
                "SigLIP expects {elements} values for one image"
            )));
        }
        let pixels = prepare_image_f16(pixels, width)?;
        let input = BufferView::from_slice(self.session.device(), &[1, 3, width, width], &pixels)?;
        let call =
            self.session
                .call_async(IMAGE_FUNCTION)?
                .invoke_async(&[&input], None, signal)?;
        Ok(PendingImageEmbedding { call })
    }

    fn check_batch(&self, batch: usize) -> Result<(), Error> {
        if !(1..=self.max_batch_size).contains(&batch) {
            return Err(Error::InvalidInput(format!(
                "SigLIP batch size {batch} is outside 1..={}",
                self.max_batch_size
            )));
        }
        Ok(())
    }
}

fn prepare_image_f16(pixels: &[f32], _width: usize) -> Result<Vec<f16>, Error> {
    let pixels: Vec<_> = pixels.iter().copied().map(f16::from_f32).collect();
    if pixels.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "SigLIP pixels must be finite in FP16".into(),
        ));
    }
    Ok(pixels)
}

fn parse_text_outputs<const DIM: usize>(
    outputs: &[BufferView],
    batch: usize,
) -> Result<Vec<Embedding<DIM>>, Error> {
    let [output] = outputs else {
        return Err(Error::IncompatibleModel(
            "SigLIP text must return one tensor".into(),
        ));
    };
    embeddings(output, batch)
}

fn parse_image_outputs<const DIM: usize>(
    outputs: &[BufferView],
    batch: usize,
) -> Result<Vec<ImageEmbedding<DIM>>, Error> {
    let [vectors, scores] = outputs else {
        return Err(Error::IncompatibleModel(
            "SigLIP vision must return embeddings and aesthetic scores".into(),
        ));
    };
    if scores.shape() != [batch] {
        return Err(Error::IncompatibleModel(
            "unexpected SigLIP aesthetic score shape".into(),
        ));
    }
    let scores = scores.to_vec::<f32>()?;
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(Error::IncompatibleModel(
            "non-finite SigLIP aesthetic score".into(),
        ));
    }
    Ok(embeddings(vectors, batch)?
        .into_iter()
        .zip(scores)
        .map(|(embedding, aesthetic_score)| ImageEmbedding {
            embedding,
            aesthetic_score,
        })
        .collect())
}

pub fn preprocess_image(bytes: &[u8], width: usize) -> Result<Vec<f32>, Error> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| Error::InvalidInput(format!("could not identify SigLIP image: {err}")))?;
    let image = reader
        .decode()
        .map_err(|err| Error::InvalidInput(format!("could not decode SigLIP image: {err}")))?
        .into_rgb8();
    if image.width() == 0 || image.height() == 0 {
        return Err(Error::InvalidInput(
            "image dimensions must be positive".into(),
        ));
    }
    let resized = imageops::resize(
        &image,
        width as u32,
        width as u32,
        imageops::FilterType::Triangle,
    );
    let plane = width * width;
    let mut pixels = vec![0.0; 3 * plane];
    for (index, pixel) in resized.pixels().enumerate() {
        for (channel, &value) in pixel.0.iter().enumerate() {
            pixels[channel * plane + index] = f32::from(value) / 127.5 - 1.0;
        }
    }
    Ok(pixels)
}

fn embeddings<const DIM: usize>(
    output: &BufferView,
    batch: usize,
) -> Result<Vec<Embedding<DIM>>, Error> {
    if output.shape() != [batch, DIM] {
        return Err(Error::IncompatibleModel(
            "unexpected SigLIP embedding shape".into(),
        ));
    }
    let values = output.to_vec::<f16>()?;
    values
        .as_chunks::<DIM>()
        .0
        .iter()
        .map(|row| {
            let row = row.map(f16::to_f32);
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return Err(Error::IncompatibleModel(
                    "non-finite or zero SigLIP embedding".into(),
                ));
            }
            Ok(row.map(|x| x / norm))
        })
        .collect()
}
