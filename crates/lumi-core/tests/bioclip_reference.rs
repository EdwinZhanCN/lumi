use std::{
    collections::BTreeMap,
    env, fs,
    path::PathBuf,
    sync::Barrier,
    thread,
    time::{Duration, Instant},
};

use lumi_core::{
    Backend, Error, InferenceDevice,
    batching::{BatchConfig, BatchedEmbedding, BioClipBatcher},
    bioclip::{BioClip2Vision, EMBEDDING_DIM, Embedding, INPUT_ELEMENTS},
};

type Image = [f32; INPUT_ELEMENTS];

#[test]
#[ignore = "requires a BioCLIP 2 VMFB and reference tensors"]
fn bioclip_matches_reference() {
    let backend = test_backend();
    let model = PathBuf::from(env::var_os("LUMI_TEST_VMFB").expect("set LUMI_TEST_VMFB"));
    let pixel_values = read_f32("LUMI_TEST_PIXELS");
    let reference_values = read_f32("LUMI_TEST_REFERENCE");
    let (pixels, reference) = samples(&pixel_values, &reference_values);

    let device = InferenceDevice::open(backend).unwrap();
    let mut encoder = BioClip2Vision::load(&device, &model).unwrap();
    assert!(matches!(encoder.encode(&[]), Err(Error::InvalidInput(_))));
    let mut lowest_cosine = 1.0_f64;
    let mut largest_relative_error = 0.0_f64;

    for (index, (input, expected)) in pixels.iter().zip(reference).enumerate() {
        let actual = encoder.encode(input).unwrap();
        let (cosine, relative_error) = check_embedding(index, &actual, expected);
        lowest_cosine = lowest_cosine.min(cosine);
        largest_relative_error = largest_relative_error.max(relative_error);
    }
    println!(
        "{backend:?}, {} samples: min cosine {lowest_cosine:.8}, max relative L2 error {largest_relative_error:.6}",
        reference.len()
    );
}

#[test]
#[ignore = "requires a dynamic BioCLIP 2 VMFB and reference tensors"]
fn bioclip_dynamic_shapes() {
    let dynamic = PathBuf::from(env::var_os("LUMI_TEST_VMFB").expect("set LUMI_TEST_VMFB"));
    let pixel_values = read_f32("LUMI_TEST_PIXELS");
    let reference_values = read_f32("LUMI_TEST_REFERENCE");
    let (pixels, reference) = samples(&pixel_values, &reference_values);
    let device = InferenceDevice::open(test_backend()).unwrap();
    let mut encoder = BioClip2Vision::load(&device, &dynamic).unwrap();
    assert!(matches!(
        encoder.encode_batch(&[]),
        Err(Error::InvalidInput(_))
    ));
    let mut overall_cosine = 1.0_f64;
    let mut overall_error = 0.0_f64;
    for size in [1, 2, 3, 4, 5, 6, 7, 8] {
        let outputs = encoder.encode_batch(pixels[..size].as_flattened()).unwrap();
        assert_eq!(outputs.len(), size);
        let mut min_cosine = 1.0_f64;
        let mut max_error = 0.0_f64;
        for (actual, expected) in outputs.iter().zip(reference) {
            let (cosine, relative_error) = embedding_metrics(actual, expected);
            assert!(cosine.is_finite() && relative_error.is_finite());
            min_cosine = min_cosine.min(cosine);
            max_error = max_error.max(relative_error);
        }
        println!("batch {size}: min cosine {min_cosine:.8}, max relative L2 error {max_error:.6}");
        overall_cosine = overall_cosine.min(min_cosine);
        overall_error = overall_error.max(max_error);
    }
    assert!(overall_cosine >= 0.9999 && overall_error <= 0.02);
}

#[test]
#[ignore = "requires static and dynamic BioCLIP 2 VMFBs and reference tensors"]
fn bioclip_dynamic_batching() {
    let backend = test_backend();
    let fixed =
        PathBuf::from(env::var_os("LUMI_TEST_STATIC_VMFB").expect("set LUMI_TEST_STATIC_VMFB"));
    let dynamic = PathBuf::from(env::var_os("LUMI_TEST_VMFB").expect("set LUMI_TEST_VMFB"));
    let pixel_values = read_f32("LUMI_TEST_PIXELS");
    let reference_values = read_f32("LUMI_TEST_REFERENCE");
    let (pixels, reference) = samples(&pixel_values, &reference_values);
    let count = env::var("LUMI_TEST_BATCH_SAMPLES")
        .map_or(pixels.len(), |value| value.parse::<usize>().unwrap());
    assert!((8..=pixels.len()).contains(&count));
    let (pixels, reference) = (&pixels[..count], &reference[..count]);

    println!("{backend:?}, {count} requests per workload after one warmup call");

    let mut accuracy_passed = true;
    for (model, label, max_batch, clients) in [
        (&fixed, "static b1", 1, 1),
        (&dynamic, "dynamic max 8", 8, 1),
        (&fixed, "static b1", 1, 8),
        (&dynamic, "dynamic max 1", 1, 8),
        (&dynamic, "dynamic max 4", 4, 8),
        (&dynamic, "dynamic max 8", 8, 8),
    ] {
        let config = BatchConfig {
            max_batch_size: max_batch.try_into().unwrap(),
            queue_capacity: clients.try_into().unwrap(),
            max_queue_delay: Duration::from_millis(2),
        };
        let (model, warmup) = (model.clone(), pixels[..max_batch].as_flattened().to_vec());
        let batcher = BioClipBatcher::start(
            move || {
                let mut encoder = BioClip2Vision::load(&InferenceDevice::open(backend)?, &model)?;
                encoder.encode_batch(&warmup)?;
                Ok(encoder)
            },
            config,
        )
        .unwrap();
        let (elapsed, results) = run_concurrent(&batcher, pixels, clients);
        let mut latencies = Vec::with_capacity(count);
        let mut requests_by_batch_size = BTreeMap::new();
        let mut min_cosine = 1.0_f64;
        let mut max_error = 0.0_f64;
        for (index, latency, result) in results {
            let (cosine, relative_error) = embedding_metrics(&result.embedding, &reference[index]);
            assert!(cosine.is_finite() && relative_error.is_finite());
            min_cosine = min_cosine.min(cosine);
            max_error = max_error.max(relative_error);
            latencies.push(latency.as_secs_f64() * 1_000.0);
            *requests_by_batch_size.entry(result.batch_size).or_insert(0) += 1;
        }
        assert!(
            requests_by_batch_size
                .keys()
                .all(|&batch| batch <= max_batch)
        );
        if clients == 1 {
            assert_eq!(requests_by_batch_size, BTreeMap::from([(1, count)]));
        } else if max_batch > 1 {
            assert!(requests_by_batch_size.keys().any(|&size| size > 1));
        }
        latencies.sort_by(f64::total_cmp);
        let percentile = |n: usize| latencies[(count * n).div_ceil(100) - 1];
        accuracy_passed &= min_cosine >= 0.9999 && max_error <= 0.02;
        println!(
            "{label:>13}, clients={clients}: {:6.2} images/s, p50={:7.2} ms, p95={:7.2} ms, requests by batch size {requests_by_batch_size:?}, min cosine {min_cosine:.8}, max relative L2 error {max_error:.6}",
            count as f64 / elapsed.as_secs_f64(),
            percentile(50),
            percentile(95)
        );
    }
    assert!(
        accuracy_passed,
        "at least one workload missed the accuracy gate"
    );
}

fn run_concurrent(
    batcher: &BioClipBatcher,
    pixels: &[Image],
    clients: usize,
) -> (Duration, Vec<(usize, Duration, BatchedEmbedding)>) {
    let start_gate = Barrier::new(clients + 1);
    thread::scope(|scope| {
        let jobs: Vec<_> = (0..clients)
            .map(|client| {
                let start_gate = &start_gate;
                scope.spawn(move || {
                    start_gate.wait();
                    (client..pixels.len())
                        .step_by(clients)
                        .map(|index| {
                            let start = Instant::now();
                            let result = batcher
                                .submit(&pixels[index])
                                .unwrap()
                                .blocking_resolve()
                                .unwrap();
                            (index, start.elapsed(), result)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let start = Instant::now();
        start_gate.wait();
        let results = jobs
            .into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect();
        (start.elapsed(), results)
    })
}

fn test_backend() -> Backend {
    match env::var("LUMI_TEST_BACKEND").as_deref() {
        Ok("cpu") => Backend::Cpu,
        Ok("metal") => Backend::Metal,
        Ok("cuda") => Backend::Cuda,
        Ok("vulkan") => Backend::Vulkan,
        other => panic!("set LUMI_TEST_BACKEND to cpu, metal, cuda, or vulkan (got {other:?})"),
    }
}

fn samples<'a>(pixels: &'a [f32], reference: &'a [f32]) -> (&'a [Image], &'a [Embedding]) {
    let (pixels, pixel_tail) = pixels.as_chunks::<INPUT_ELEMENTS>();
    let (reference, reference_tail) = reference.as_chunks::<EMBEDDING_DIM>();
    assert!(!pixels.is_empty() && pixel_tail.is_empty());
    assert!(reference_tail.is_empty());
    assert_eq!(reference.len(), pixels.len());
    (pixels, reference)
}

fn check_embedding(index: usize, actual: &Embedding, expected: &Embedding) -> (f64, f64) {
    let (cosine, relative_error) = embedding_metrics(actual, expected);
    assert!(cosine >= 0.9999, "sample {index}: cosine {cosine}");
    assert!(
        relative_error <= 0.02,
        "sample {index}: relative L2 error {relative_error}"
    );
    (cosine, relative_error)
}

fn embedding_metrics(actual: &Embedding, expected: &Embedding) -> (f64, f64) {
    let cosine = dot(actual, expected) / (dot(actual, actual) * dot(expected, expected)).sqrt();
    let error_squared: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    let relative_error = (error_squared / dot(expected, expected)).sqrt();
    (cosine, relative_error)
}

fn read_f32(variable: &str) -> Vec<f32> {
    let path = env::var_os(variable).unwrap_or_else(|| panic!("set {variable}"));
    let bytes = fs::read(path).unwrap();
    let (values, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty(), "{variable}: incomplete value");
    values.iter().copied().map(f32::from_le_bytes).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}
