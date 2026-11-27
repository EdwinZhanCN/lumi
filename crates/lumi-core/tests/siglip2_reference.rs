use std::{env, fs, path::PathBuf};

use lumi_core::{
    Backend, Error,
    siglip2::{EMBEDDING_DIM, Embedding, SO400M_EMBEDDING_DIM, Siglip2},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    text: Vec<Text>,
    vision: Vec<Vision>,
}

#[derive(Deserialize)]
struct Text {
    input: String,
    ids: Vec<i32>,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct Vision {
    input: String,
    embedding: Vec<f32>,
    aesthetic_score: f32,
}

#[test]
#[ignore = "requires a v1 SigLIP 2 bundle and upstream reference fixtures"]
fn siglip2_matches_reference() {
    match env::var("LUMI_SIGLIP_VARIANT").as_deref() {
        Ok("so400m") => check_model::<SO400M_EMBEDDING_DIM>(),
        Ok("base") | Err(env::VarError::NotPresent) => check_model::<EMBEDDING_DIM>(),
        other => panic!("set LUMI_SIGLIP_VARIANT to base or so400m, got {other:?}"),
    }
}

fn check_model<const DIM: usize>() {
    let path = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
    let backend = match env::var("LUMI_SIGLIP_BACKEND").as_deref() {
        Ok("cpu") => Backend::Cpu,
        Ok("metal") => Backend::Metal,
        Ok("vulkan") => Backend::Vulkan,
        Ok("cuda") => Backend::Cuda,
        other => panic!("set LUMI_SIGLIP_BACKEND, got {other:?}"),
    };
    let fixture_root = path("LUMI_SIGLIP_REFERENCE");
    let reference: Reference =
        serde_json::from_slice(&fs::read(fixture_root.join("reference.json")).unwrap()).unwrap();
    let mut model = Siglip2::<DIM>::load(&path("LUMI_SIGLIP_MANIFEST"), backend).unwrap();
    let images = path("LUMI_SIGLIP_IMAGES");
    assert!(!reference.text.is_empty() && !reference.vision.is_empty());
    assert!(matches!(
        model.encode_image(&[]),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        model.encode_text_batch(&[]),
        Err(Error::InvalidInput(_))
    ));

    for sample in &reference.text {
        assert_eq!(
            model.token_ids(&sample.input).unwrap().as_slice(),
            sample.ids
        );
        check_vector(
            &model.encode_text(&sample.input).unwrap(),
            &sample.embedding,
            0.9999,
        );
    }
    // JPEG decoding and bilinear rounding differ between image and Pillow.
    // The tensor checks below isolate inference from those differences.
    let score_tolerance = if DIM == SO400M_EMBEDDING_DIM {
        0.08
    } else {
        0.05
    };
    for sample in &reference.vision {
        let actual = model
            .encode_image(&fs::read(images.join(&sample.input)).unwrap())
            .unwrap();
        let cosine = check_vector(&actual.embedding, &sample.embedding, 0.999);
        let score_error = (actual.aesthetic_score - sample.aesthetic_score).abs();
        assert!(
            score_error < score_tolerance,
            "{} aesthetic error {score_error}",
            sample.input
        );
        println!(
            "{}: image cosine {cosine:.8}; aesthetic error {score_error:.5}",
            sample.input
        );
    }

    let raw = fs::read(fixture_root.join("reference-pixels.f32")).unwrap();
    let (bytes, remainder) = raw.as_chunks::<4>();
    assert!(remainder.is_empty());
    let pixels: Vec<_> = bytes.iter().copied().map(f32::from_le_bytes).collect();
    let pixels_per_image = 3 * model.image_size().pow(2);
    assert_eq!(pixels.len(), reference.vision.len() * pixels_per_image);
    let max = model.max_batch_size();
    for batch in 1..=max {
        let text_cases = reference
            .text
            .iter()
            .cycle()
            .take(batch)
            .collect::<Vec<_>>();
        let texts = text_cases
            .iter()
            .map(|x| x.input.as_str())
            .collect::<Vec<_>>();
        let encoded = model.encode_text_batch(&texts).unwrap();
        assert_eq!(encoded.len(), batch);
        for (actual, sample) in encoded.iter().zip(text_cases) {
            check_vector(actual, &sample.embedding, 0.9999);
        }
        let batch_pixels = pixels
            .chunks_exact(pixels_per_image)
            .cycle()
            .take(batch)
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let encoded = model.encode_image_tensors(&batch_pixels).unwrap();
        assert_eq!(encoded.len(), batch);
        for (actual, sample) in encoded.iter().zip(reference.vision.iter().cycle()) {
            check_vector(&actual.embedding, &sample.embedding, 0.9999);
            let score_error = (actual.aesthetic_score - sample.aesthetic_score).abs();
            assert!(
                score_error < 0.015,
                "{} batch {batch}: aesthetic error {score_error}",
                sample.input
            );
        }
    }
    println!("{backend:?}: verified text and image batches 1–{max}");
}

fn check_vector<const DIM: usize>(actual: &Embedding<DIM>, expected: &[f32], minimum: f32) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let norm = actual.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    let cosine = actual.iter().zip(expected).map(|(a, b)| a * b).sum::<f32>();
    assert!(
        cosine >= minimum,
        "embedding cosine {cosine} fell below {minimum}"
    );
    cosine
}
