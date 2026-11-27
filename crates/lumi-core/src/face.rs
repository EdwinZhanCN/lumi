//! YuNet face detection and SFace embeddings in the original image coordinates.

use std::path::Path;

use image::{Rgb, RgbImage};
use imageproc::geometric_transformations::{Interpolation, warp_into_with};
use iree_runtime::{BufferView, Session};
use serde::Deserialize;

use crate::{
    Backend, Error, GPU_IN_FLIGHT, InferenceDevice, SemaphoreRing,
    imaging::{decode_rgb, resize_linear},
    invoke_each,
    repository::{ModelBuild, read_manifest, repository_error, require_v1},
};

pub const MODEL_ID: &str = lumi_config::catalog::YUNET_SFACE;
pub const EMBEDDING_DIM: usize = 128;
const DETECTION_SIZE: usize = 640;
const CROP_SIZE: usize = 112;
const DETECT: &str = "module.torch-jit-export";
const ENCODE: &str = "module.mxnet_converted_model";
const STRIDES: [usize; 3] = [8, 16, 32];
const SCORE_THRESHOLD: f32 = 0.65;
const NMS_THRESHOLD: f32 = 0.3;
const MAX_FACES: usize = 256;
const TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    model_id: String,
    detector: Vec<ModelBuild>,
    recognizer: Vec<ModelBuild>,
}

#[derive(Debug)]
pub struct Face {
    /// Left, top, width and height in the decoded image's pixel coordinates.
    pub bounds: [f32; 4],
    /// YuNet detection confidence.
    pub confidence: f32,
    /// Eye, eye, nose tip, mouth corner, mouth corner; each pair runs left to
    /// right in the image.
    pub landmarks: [[f32; 2]; 5],
    pub embedding: [f32; EMBEDDING_DIM],
}

struct Detection {
    bounds: [f32; 4],
    landmarks: [[f32; 2]; 5],
    score: f32,
}

pub struct YuNetSFace {
    detector: Session,
    recognizer: Session,
    /// The `$async` ring of a GPU session; CPU sessions call synchronously.
    ring: Option<SemaphoreRing>,
}

impl YuNetSFace {
    pub fn load(path: &Path, backend: Backend) -> Result<Self, Error> {
        let manifest: Manifest = read_manifest(path)?;
        require_v1(path, manifest.schema_version)?;
        if manifest.model_id != MODEL_ID {
            return Err(repository_error(path, format!("expected {MODEL_ID}")));
        }
        let root = path.parent().unwrap_or_else(|| Path::new(""));
        let device = InferenceDevice::open(backend)?;
        let detector = ModelBuild::select(&manifest.detector, path, backend)?.load_batch_one(
            &device,
            root,
            DETECT,
            "0r_rrrrrrrrrrrr",
        )?;
        let recognizer = ModelBuild::select(&manifest.recognizer, path, backend)?
            .load_batch_one(&device, root, ENCODE, "0r_r")?;
        let ring = (backend != Backend::Cpu)
            .then(|| SemaphoreRing::new(recognizer.device(), GPU_IN_FLIGHT))
            .transpose()?;
        Ok(Self {
            detector,
            recognizer,
            ring,
        })
    }

    pub fn warmup(&mut self) -> Result<(), Error> {
        self.detect(&RgbImage::new(1, 1))?;
        self.embed(vec![vec![0.0; 3 * CROP_SIZE * CROP_SIZE]])?;
        Ok(())
    }

    /// Detects, aligns and embeds faces in confidence order.
    pub fn recognize(&mut self, bytes: &[u8]) -> Result<Vec<Face>, Error> {
        let image = decode_rgb(bytes)?;
        let (detections, crops): (Vec<_>, Vec<_>) = self
            .detect(&image)?
            .into_iter()
            .filter_map(|detection| {
                align(&image, detection.landmarks).map(|crop| (detection, crop))
            })
            .unzip();
        let embeddings = self.embed(crops)?;
        Ok(detections
            .into_iter()
            .zip(embeddings)
            .map(|(detection, embedding)| Face {
                bounds: detection.bounds,
                confidence: detection.score,
                landmarks: detection.landmarks,
                embedding,
            })
            .collect())
    }

    fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>, Error> {
        let side = image.width().max(image.height());
        let resized_side =
            |n| ((n as f64 * DETECTION_SIZE as f64 / side as f64).round() as u32).max(1);
        let (width, height) = (resized_side(image.width()), resized_side(image.height()));
        let scale = [
            image.width() as f32 / width as f32,
            image.height() as f32 / height as f32,
        ];
        let plane = DETECTION_SIZE * DETECTION_SIZE;
        let mut pixels = vec![0.0; 3 * plane];
        // YuNet reads BGR values from 0 to 255.
        for (x, y, rgb) in resize_linear(image, width, height).enumerate_pixels() {
            let index = y as usize * DETECTION_SIZE + x as usize;
            for (channel, value) in rgb.0.into_iter().rev().enumerate() {
                pixels[channel * plane + index] = f32::from(value);
            }
        }
        let input = BufferView::from_slice(
            self.detector.device(),
            &[1, 3, DETECTION_SIZE, DETECTION_SIZE],
            &pixels,
        )?;
        let output = self.detector.call(DETECT)?.invoke_with(&[&input])?;
        if output.len() != 12 {
            return Err(Error::IncompatibleModel(
                "expected 12 YuNet output tensors".into(),
            ));
        }
        let mut candidates = Vec::new();
        for (level, stride) in STRIDES.into_iter().enumerate() {
            let grid = DETECTION_SIZE / stride;
            let count = grid * grid;
            let read = |group, columns| -> Result<Vec<f32>, Error> {
                let value: &BufferView = &output[level + group * STRIDES.len()];
                if value.shape() != [1, count, columns] {
                    return Err(Error::IncompatibleModel(
                        "unexpected YuNet output shape".into(),
                    ));
                }
                Ok(value.to_vec()?)
            };
            let (cls, obj, box_values, points) =
                (read(0, 1)?, read(1, 1)?, read(2, 4)?, read(3, 10)?);
            for index in 0..count {
                let score = (cls[index].clamp(0.0, 1.0) * obj[index].clamp(0.0, 1.0)).sqrt();
                if !score.is_finite() || score < SCORE_THRESHOLD {
                    continue;
                }
                let stride = stride as f32;
                let col = (index % grid) as f32;
                let row = (index / grid) as f32;
                let regression = &box_values[index * 4..][..4];
                let cx = (col + regression[0]) * stride;
                let cy = (row + regression[1]) * stride;
                let half_w = regression[2].exp() * stride / 2.0;
                let half_h = regression[3].exp() * stride / 2.0;
                if ![cx, cy, half_w, half_h]
                    .iter()
                    .all(|value| value.is_finite())
                    || cx < 0.0
                    || cy < 0.0
                    || cx >= width as f32
                    || cy >= height as f32
                {
                    continue;
                }
                let x0 = ((cx - half_w) * scale[0]).max(0.0);
                let y0 = ((cy - half_h) * scale[1]).max(0.0);
                let x1 = ((cx + half_w) * scale[0]).min(image.width() as f32);
                let y1 = ((cy + half_h) * scale[1]).min(image.height() as f32);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let landmarks = std::array::from_fn(|point| {
                    let offset = index * 10 + point * 2;
                    [
                        (col + points[offset]) * stride * scale[0],
                        (row + points[offset + 1]) * stride * scale[1],
                    ]
                });
                if landmarks.iter().flatten().all(|value| value.is_finite()) {
                    candidates.push(Detection {
                        bounds: [x0, y0, x1 - x0, y1 - y0],
                        landmarks,
                        score,
                    });
                }
            }
        }
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut keep: Vec<Detection> = Vec::new();
        for candidate in candidates {
            if keep
                .iter()
                .all(|face| iou(face.bounds, candidate.bounds) <= NMS_THRESHOLD)
            {
                keep.push(candidate);
                if keep.len() == MAX_FACES {
                    break;
                }
            }
        }
        Ok(keep)
    }

    /// Embeds aligned crops in order.
    fn embed(&mut self, crops: Vec<Vec<f32>>) -> Result<Vec<[f32; EMBEDDING_DIM]>, Error> {
        let recognizer = &self.recognizer;
        invoke_each(
            recognizer,
            ENCODE,
            self.ring.as_mut(),
            crops.len(),
            |index| {
                Ok(BufferView::from_slice(
                    recognizer.device(),
                    &[1, 3, CROP_SIZE, CROP_SIZE],
                    &crops[index],
                )?)
            },
            |_, output| parse_embedding(&output),
        )
    }
}

fn parse_embedding(output: &[BufferView]) -> Result<[f32; EMBEDDING_DIM], Error> {
    let [embedding] = output else {
        return Err(Error::IncompatibleModel(
            "expected one SFace embedding".into(),
        ));
    };
    if embedding.shape() != [1, EMBEDDING_DIM] {
        return Err(Error::IncompatibleModel(
            "unexpected SFace output shape".into(),
        ));
    }
    let mut raw: [f32; EMBEDDING_DIM] = embedding
        .to_vec()?
        .try_into()
        .map_err(|_| Error::IncompatibleModel("unexpected SFace embedding size".into()))?;
    let norm = raw.iter().map(|value| value * value).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return Err(Error::IncompatibleModel(
            "invalid SFace embedding norm".into(),
        ));
    }
    for value in &mut raw {
        *value /= norm;
    }
    Ok(raw)
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let width = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0);
    let height = ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0);
    let intersection = width * height;
    intersection / (a[2] * a[3] + b[2] * b[3] - intersection)
}

fn align(image: &RgbImage, landmarks: [[f32; 2]; 5]) -> Option<Vec<f32>> {
    let mean = |points: [[f32; 2]; 5], axis| points.iter().map(|p| p[axis]).sum::<f32>() / 5.0;
    let (x0, y0) = (mean(landmarks, 0), mean(landmarks, 1));
    let (u0, v0) = (mean(TEMPLATE, 0), mean(TEMPLATE, 1));
    // Fit a rotation, scale and translation from the five YuNet points to the
    // SFace template, then invert the transform for bilinear sampling.
    let (mut dot, mut cross, mut variance) = (0.0, 0.0, 0.0);
    for ([x, y], [u, v]) in landmarks.into_iter().zip(TEMPLATE) {
        let (x, y, u, v) = (x - x0, y - y0, u - u0, v - v0);
        dot += x * u + y * v;
        cross += x * v - y * u;
        variance += x * x + y * y;
    }
    let denom = dot * dot + cross * cross;
    if !denom.is_finite() || denom <= f32::EPSILON {
        return None;
    }
    let (a, b) = (dot * variance / denom, cross * variance / denom);
    // Bilinear sampling with a black border, as OpenCV's warpAffine with
    // INTER_LINEAR; imageproc truncates where OpenCV rounds.
    let mut crop = RgbImage::new(CROP_SIZE as u32, CROP_SIZE as u32);
    warp_into_with(
        image,
        |x, y| {
            let (u, v) = (x - u0, y - v0);
            (x0 + a * u + b * v, y0 - b * u + a * v)
        },
        Interpolation::Bilinear,
        Rgb([0; 3]),
        &mut crop,
    );
    // SFace reads RGB values from 0 to 255.
    let plane = CROP_SIZE * CROP_SIZE;
    let mut pixels = vec![0.0; 3 * plane];
    for (x, y, rgb) in crop.enumerate_pixels() {
        for (channel, value) in rgb.0.into_iter().enumerate() {
            pixels[channel * plane + y as usize * CROP_SIZE + x as usize] = f32::from(value);
        }
    }
    Some(pixels)
}
