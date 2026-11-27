use std::{env, fs, num::NonZeroUsize, path::Path};

use lumi_core::{Backend, bioclip::BioClip2Classifier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [manifest, backend, image, options @ ..] = args.as_slice() else {
        return Err(
            "usage: classify <manifest.toml> <cpu|metal|cuda|vulkan> <image> [dataset] [top-k]"
                .into(),
        );
    };
    if options.len() > 2 {
        return Err("expected at most a dataset ID and top-k after the image path".into());
    }
    let backend = match backend.as_str() {
        "cpu" => Backend::Cpu,
        "metal" => Backend::Metal,
        "cuda" => Backend::Cuda,
        "vulkan" => Backend::Vulkan,
        _ => return Err(format!("unknown backend {backend:?}").into()),
    };
    let dataset = options.first().map(String::as_str);
    let top_k: NonZeroUsize = options.get(1).map_or("5", String::as_str).parse()?;
    let classifier = BioClip2Classifier::load(Path::new(manifest), backend, dataset)?;
    println!("{} / {}", classifier.model_id(), classifier.dataset_id());
    for prediction in classifier.classify_image(&fs::read(image)?, top_k)? {
        println!("{:.6}\t{}", prediction.score, prediction.label);
    }
    Ok(())
}
