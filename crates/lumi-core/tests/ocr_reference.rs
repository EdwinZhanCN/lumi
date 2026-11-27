//! Compares PP-OCRv6 tiny against PaddleX reference results.
//!
//! Set `LUMI_OCR_MANIFEST` to the bundle manifest, `LUMI_OCR_BACKEND` to the
//! backend, `LUMI_OCR_IMAGES` to the image directory, and
//! `LUMI_OCR_REFERENCE` to the JSON that `tools/model-build/ocr-reference.py`
//! wrote for those images.
//!
//! The test passes when Lumi finds at least 97 % of the reference regions and
//! its character error rate over them is at most 0.03. On the samples in
//! `docs/ocr.md`, Lumi's rate is 0.018, and re-encoding them once gives
//! PaddleX itself 0.070.

use std::{collections::BTreeMap, fs, path::PathBuf};

use lumi_core::{Backend, ocr::PpOcrV6Tiny};
use serde::Deserialize;

#[derive(Deserialize)]
struct Region {
    text: String,
    confidence: f32,
    polygon: [[i32; 2]; 4],
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

fn bounds(polygon: &[[i32; 2]; 4]) -> [i32; 4] {
    let xs = polygon.map(|point| point[0]);
    let ys = polygon.map(|point| point[1]);
    [
        *xs.iter().min().unwrap(),
        *ys.iter().min().unwrap(),
        *xs.iter().max().unwrap(),
        *ys.iter().max().unwrap(),
    ]
}

/// The Levenshtein distance between two strings, in characters.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let substitution = previous + usize::from(ca != *cb);
            previous = row[j + 1];
            row[j + 1] = substitution.min(row[j] + 1).min(row[j + 1] + 1);
        }
    }
    row[b.len()]
}

fn iou(a: [i32; 4], b: [i32; 4]) -> f64 {
    let area = |r: [i32; 4]| f64::from((r[2] - r[0]).max(0) * (r[3] - r[1]).max(0));
    let inner = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    let shared = area(inner);
    shared / (area(a) + area(b) - shared)
}

#[test]
#[ignore = "requires the PP-OCRv6 tiny bundle, images and PaddleX reference results"]
fn ocr_matches_paddlex() {
    let backend: Backend =
        serde_json::from_str(&format!("\"{}\"", env("LUMI_OCR_BACKEND"))).unwrap();
    let mut model = PpOcrV6Tiny::load(&PathBuf::from(env("LUMI_OCR_MANIFEST")), backend).unwrap();
    model.warmup().unwrap();
    let images = PathBuf::from(env("LUMI_OCR_IMAGES"));
    let reference: BTreeMap<String, Vec<Region>> =
        serde_json::from_slice(&fs::read(env("LUMI_OCR_REFERENCE")).unwrap()).unwrap();

    let (mut expected, mut found, mut same_text) = (0, 0, 0);
    let (mut characters, mut errors) = (0, 0);
    for (name, regions) in &reference {
        let started = std::time::Instant::now();
        let actual = model
            .recognize(&fs::read(images.join(name)).unwrap())
            .unwrap();
        let elapsed = started.elapsed();
        let mut matched = 0;
        for region in regions {
            expected += 1;
            characters += region.text.chars().count();
            let Some(best) = actual
                .iter()
                .max_by(|a, b| {
                    let score = |r: &lumi_core::ocr::TextRegion| {
                        iou(bounds(&r.polygon), bounds(&region.polygon))
                    };
                    score(a).total_cmp(&score(b))
                })
                .filter(|best| iou(bounds(&best.polygon), bounds(&region.polygon)) >= 0.5)
            else {
                println!("  {name}: missing {:?}", region.text);
                errors += region.text.chars().count();
                continue;
            };
            found += 1;
            matched += 1;
            if best.text == region.text {
                same_text += 1;
            } else {
                println!(
                    "  {name}: {:?} ({:.2}) read as {:?} ({:.2})",
                    region.text, region.confidence, best.text, best.confidence
                );
                errors += edit_distance(&region.text, &best.text);
            }
        }
        println!(
            "{name}: {matched}/{} reference regions found, {} regions read, {elapsed:.1?}",
            regions.len(),
            actual.len()
        );
    }
    let rate = errors as f64 / characters.max(1) as f64;
    println!(
        "{found}/{expected} regions found, {same_text} with the same text, \
         character error rate {rate:.3}"
    );
    assert!(
        found * 100 >= expected * 97,
        "found {found} of {expected} regions"
    );
    assert!(rate <= 0.03, "character error rate {rate:.3}");
}
