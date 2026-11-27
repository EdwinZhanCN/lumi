use std::{env, fs, num::NonZeroUsize, path::PathBuf, sync::Barrier, thread};

use lumi_core::{
    Backend, Error,
    bioclip::{BioClip2Classifier, INPUT_ELEMENTS},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    observation: u64,
    top5: Vec<Label>,
}

#[derive(Deserialize)]
struct Label {
    label: String,
    cosine: f32,
}

#[test]
#[ignore = "requires a BioCLIP model bundle, sample images, and reference top-k"]
fn classification_matches_tree_of_life_reference() {
    let path = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
    let backend = match env::var("LUMI_CLASSIFY_BACKEND").as_deref() {
        Ok("cpu") => Backend::Cpu,
        Ok("metal") => Backend::Metal,
        Ok("cuda") => Backend::Cuda,
        Ok("vulkan") => Backend::Vulkan,
        other => panic!("set LUMI_CLASSIFY_BACKEND to cpu, metal, cuda, or vulkan, got {other:?}"),
    };
    let dataset = env::var("LUMI_CLASSIFY_DATASET").ok();
    let classifier =
        BioClip2Classifier::load(&path("LUMI_MODEL_MANIFEST"), backend, dataset.as_deref())
            .unwrap();
    let refs: Vec<Reference> =
        serde_json::from_slice(&fs::read(path("LUMI_CLASSIFY_REFERENCE")).unwrap()).unwrap();
    assert!(!refs.is_empty());
    let tensors = env::var_os("LUMI_CLASSIFY_TENSORS").map(|path| {
        let bytes = fs::read(path).unwrap();
        let (values, remainder) = bytes.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert_eq!(values.len(), refs.len() * INPUT_ELEMENTS);
        values
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>()
    });
    let sample_dir = tensors.is_none().then(|| path("LUMI_CLASSIFY_IMAGES"));
    let top_k = NonZeroUsize::new(5).unwrap();
    assert!(matches!(
        classifier.classify_image(b"invalid", top_k),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        classifier.classify_tensor(&[], top_k),
        Err(Error::InvalidInput(_))
    ));

    let mut same_top1 = 0;
    let mut same_top5 = 0;
    let mut within_tolerance = 0;
    for (group, batch) in refs.chunks(8).enumerate() {
        let images = sample_dir.as_ref().map(|dir| {
            batch
                .iter()
                .map(|sample| fs::read(dir.join(format!("{}.jpg", sample.observation))).unwrap())
                .collect::<Vec<_>>()
        });
        let gate = Barrier::new(batch.len());
        let predictions = thread::scope(|scope| {
            let jobs: Vec<_> = (0..batch.len())
                .map(|index| {
                    let gate = &gate;
                    let classifier = &classifier;
                    let tensors = tensors.as_ref();
                    let images = images.as_ref();
                    scope.spawn(move || {
                        gate.wait();
                        if let Some(tensors) = tensors {
                            let start = (group * 8 + index) * INPUT_ELEMENTS;
                            classifier
                                .classify_tensor(&tensors[start..start + INPUT_ELEMENTS], top_k)
                        } else {
                            classifier.classify_image(&images.unwrap()[index], top_k)
                        }
                        .unwrap()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (prediction, expected) in predictions.iter().zip(batch) {
            assert_eq!(prediction.len(), top_k.get());
            assert!(
                prediction
                    .windows(2)
                    .all(|pair| pair[0].score >= pair[1].score)
            );
            assert!(
                prediction
                    .iter()
                    .all(|hit| (0.0..=1.0).contains(&hit.score))
            );
            if prediction[0].label == expected.top5[0].label {
                same_top1 += 1;
                within_tolerance += 1;
            } else {
                // Image decoders and bicubic implementations can swap very
                // close neighbors. Use exact reference cosine to detect ties.
                let close = expected.top5.iter().any(|item| {
                    item.label == prediction[0].label
                        && expected.top5[0].cosine - item.cosine <= 0.001
                });
                within_tolerance += usize::from(close);
                println!(
                    "{}: got {}; expected {} (within tolerance: {close})",
                    expected.observation, prediction[0].label, expected.top5[0].label,
                );
            }
            if prediction
                .iter()
                .all(|hit| expected.top5.iter().any(|item| item.label == hit.label))
            {
                same_top5 += 1;
            }
        }
    }
    println!(
        "{backend:?} {}: top-1 {same_top1}/{}, top-5 set {same_top5}/{}, top-1 within cosine tolerance {within_tolerance}/{}",
        classifier.dataset_id(),
        refs.len(),
        refs.len(),
        refs.len()
    );
    assert_eq!(within_tolerance, refs.len());
}
