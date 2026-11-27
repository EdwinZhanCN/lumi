//! Compares YuNet and SFace against OpenCV reference results.
//!
//! Set `LUMI_FACE_MANIFEST` to the bundle manifest, `LUMI_FACE_BACKEND` to the
//! backend, `LUMI_FACE_IMAGES` to the image directory, and
//! `LUMI_FACE_REFERENCE` to the JSON that `tools/model-build/face-reference.py`
//! wrote for those images.

use std::{collections::BTreeMap, fs, path::PathBuf};

use lumi_core::{Backend, face::YuNetSFace};
use serde::Deserialize;

#[derive(Deserialize)]
struct Face {
    bounds: [f32; 4],
    landmarks: [[f32; 2]; 5],
    confidence: f32,
    embedding: Vec<f32>,
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let width = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0);
    let height = ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0);
    let shared = width * height;
    shared / (a[2] * a[3] + b[2] * b[3] - shared)
}

#[test]
#[ignore = "requires the YuNet/SFace bundle, images and OpenCV reference results"]
fn faces_match_opencv() {
    let backend: Backend =
        serde_json::from_str(&format!("\"{}\"", env("LUMI_FACE_BACKEND"))).unwrap();
    let mut model = YuNetSFace::load(&PathBuf::from(env("LUMI_FACE_MANIFEST")), backend).unwrap();
    model.warmup().unwrap();
    let images = PathBuf::from(env("LUMI_FACE_IMAGES"));
    let reference: BTreeMap<String, Vec<Face>> =
        serde_json::from_slice(&fs::read(env("LUMI_FACE_REFERENCE")).unwrap()).unwrap();

    let (mut expected, mut found) = (0, 0);
    let (mut worst_cosine, mut worst_landmark, mut worst_confidence) = (1.0f32, 0.0f32, 0.0f32);
    for (name, faces) in &reference {
        let actual = model
            .recognize(&fs::read(images.join(name)).unwrap())
            .unwrap();
        for face in faces {
            expected += 1;
            let Some(best) = actual
                .iter()
                .max_by(|a, b| iou(a.bounds, face.bounds).total_cmp(&iou(b.bounds, face.bounds)))
                .filter(|best| iou(best.bounds, face.bounds) >= 0.9)
            else {
                println!("  {name}: missing a face at {:?}", face.bounds);
                continue;
            };
            found += 1;
            let cosine: f32 = best
                .embedding
                .iter()
                .zip(&face.embedding)
                .map(|(a, b)| a * b)
                .sum();
            let landmark = best
                .landmarks
                .iter()
                .zip(&face.landmarks)
                .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                .fold(0.0, f32::max);
            println!(
                "{name}: cosine {cosine:.4}, landmark offset {landmark:.2}px, confidence {:.3} vs {:.3}",
                best.confidence, face.confidence
            );
            worst_cosine = worst_cosine.min(cosine);
            worst_landmark = worst_landmark.max(landmark);
            worst_confidence = worst_confidence.max((best.confidence - face.confidence).abs());
        }
        let extra = actual.len().saturating_sub(faces.len());
        assert_eq!(extra, 0, "{name}: {extra} faces OpenCV did not find");
    }
    println!(
        "{found}/{expected} faces found; worst cosine {worst_cosine:.4}, \
         landmark offset {worst_landmark:.2}px, confidence difference {worst_confidence:.3}"
    );
    assert_eq!(found, expected);
    assert!(worst_cosine >= 0.99, "worst cosine {worst_cosine}");
}
