use std::{collections::VecDeque, io::Cursor, path::PathBuf};

use image::{ImageFormat, Rgb, RgbImage};
use lumi_core::{
    Backend, SemaphoreRing,
    face::YuNetSFace,
    siglip2::{PendingImageEmbedding, PendingTextEmbedding, Siglip2Base},
};

fn manifest_path(model_dir: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(model_dir)
        .join("v1/manifest.toml")
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "requires local v1 Metal model bundles in models/"]
fn siglip2_base_metal_async_matches_sync() {
    let manifest = manifest_path("siglip2-base-patch16-224");
    let mut model = Siglip2Base::load(&manifest, Backend::Metal).unwrap();
    assert!(model.supports_async());

    let texts = [
        "a photo of a golden retriever on grass",
        "sunset over calm ocean waves",
        "handwritten receipt on a wooden desk",
        "mountain trail covered in fresh snow",
    ];
    let sync_texts: Vec<_> = texts
        .iter()
        .map(|text| model.encode_text(text).unwrap())
        .collect();

    let mut ring = SemaphoreRing::new(model.device(), 4).unwrap();
    let mut pending_texts: VecDeque<(usize, PendingTextEmbedding<768>)> = VecDeque::new();
    let mut async_texts = vec![None; texts.len()];
    for repeat in 0..8 {
        let idx = repeat % texts.len();
        if pending_texts.len() == ring.slots()
            && let Some((out_idx, call)) = pending_texts.pop_front()
        {
            async_texts[out_idx] = Some(call.wait().unwrap());
        }
        let fence = ring.next_fence().unwrap();
        let call = model.encode_text_async(texts[idx], fence).unwrap();
        pending_texts.push_back((idx, call));
    }
    while let Some((out_idx, call)) = pending_texts.pop_front() {
        async_texts[out_idx] = Some(call.wait().unwrap());
    }
    for (idx, actual) in async_texts.into_iter().enumerate() {
        let actual = actual.unwrap();
        let sim = cosine(&actual, &sync_texts[idx]);
        assert!(sim > 0.9999, "text {idx} cosine {sim} fell below 0.9999");
    }

    let width = model.image_size();
    let plane = width * width;
    let images: Vec<Vec<f32>> = (0..4)
        .map(|variant| {
            let mut pixels = Vec::with_capacity(3 * plane);
            for i in 0..3 * plane {
                let phase = ((i + variant * 17) % 251) as f32 / 125.5 - 1.0;
                pixels.push(phase);
            }
            pixels
        })
        .collect();
    let sync_images: Vec<_> = images
        .iter()
        .map(|pixels| model.encode_image_tensor(pixels).unwrap())
        .collect();

    let mut pending_images: VecDeque<(usize, PendingImageEmbedding<768>)> = VecDeque::new();
    let mut async_images: Vec<Option<_>> = (0..images.len()).map(|_| None).collect();
    for repeat in 0..8 {
        let idx = repeat % images.len();
        if pending_images.len() == ring.slots()
            && let Some((out_idx, call)) = pending_images.pop_front()
        {
            async_images[out_idx] = Some(call.wait().unwrap());
        }
        let fence = ring.next_fence().unwrap();
        let call = model
            .encode_image_tensor_async(&images[idx], fence)
            .unwrap();
        pending_images.push_back((idx, call));
    }
    while let Some((out_idx, call)) = pending_images.pop_front() {
        async_images[out_idx] = Some(call.wait().unwrap());
    }
    for (idx, actual) in async_images.into_iter().enumerate() {
        let actual = actual.unwrap();
        let sim = cosine(&actual.embedding, &sync_images[idx].embedding);
        let score_err = (actual.aesthetic_score - sync_images[idx].aesthetic_score).abs();
        assert!(sim > 0.9999, "image {idx} cosine {sim} fell below 0.9999");
        assert!(score_err < 1e-4, "image {idx} score diff {score_err}");
    }
}

#[test]
#[ignore = "requires local v1 Metal model bundles in models/"]
fn yunet_sface_metal_finds_no_face_in_a_blank_image() {
    let manifest = manifest_path("yunet-sface");
    let mut metal = YuNetSFace::load(&manifest, Backend::Metal).unwrap();
    metal.warmup().unwrap();

    let image = RgbImage::from_pixel(128, 128, Rgb([127, 127, 127]));
    let mut png = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .unwrap();
    assert!(metal.recognize(&png).unwrap().is_empty());
}
