//! Checks the server against the Home Native contract files in `contracts/`,
//! which `tools/home-native-sync.py` copies from the Lumen SDK, and checks
//! those copies against `home-native.lock`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use jsonschema::Validator;
use lumi_core::{Backend, bioclip, face, ocr, siglip2};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::*;
use crate::models::contracts;

const MODELS: [&str; 5] = [
    siglip2::MODEL_ID,
    siglip2::SO400M_MODEL_ID,
    face::MODEL_ID,
    bioclip::MODEL_ID,
    ocr::MODEL_ID,
];

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[derive(Deserialize)]
struct File {
    id: String,
    request: RequestFile,
    attributes: BTreeMap<String, AttributeFile>,
    response: ResponseFile,
}

#[derive(Deserialize)]
struct RequestFile {
    body: String,
    params: Value,
}

#[derive(Deserialize)]
struct AttributeFile {
    required: bool,
    pattern: Option<String>,
}

#[derive(Deserialize)]
struct ResponseFile {
    schema: Value,
}

struct Contract {
    body: String,
    params: Validator,
    item: Validator,
    attributes: BTreeMap<String, (bool, Option<Validator>)>,
}

fn schema(value: &Value) -> Validator {
    jsonschema::draft202012::new(value).unwrap()
}

/// The attributes that an offering of any contract may carry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommonFile {
    #[allow(dead_code)]
    summary: String,
    attributes: BTreeMap<String, AttributeFile>,
}

fn attribute_rules(
    attributes: BTreeMap<String, AttributeFile>,
) -> BTreeMap<String, (bool, Option<Validator>)> {
    attributes
        .into_iter()
        .map(|(key, attribute)| {
            let pattern = attribute.pattern.map(|pattern| {
                schema(&json!({"type": "string", "pattern": format!("^(?:{pattern})$")}))
            });
            (key, (attribute.required, pattern))
        })
        .collect()
}

fn common_attributes() -> BTreeMap<String, (bool, Option<Validator>)> {
    let text = fs::read_to_string(workspace().join("contracts/common.json")).unwrap();
    let file: CommonFile = serde_json::from_str(&text).unwrap();
    attribute_rules(file.attributes)
}

fn contract(id: &str) -> Contract {
    let path = workspace().join("contracts").join(format!("{id}.json"));
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{id} has no contract file at {path:?}: {error}"));
    let file: File = serde_json::from_str(&text).unwrap();
    assert_eq!(file.id, id);
    let mut attributes = attribute_rules(file.attributes);
    for (key, rule) in common_attributes() {
        assert!(!attributes.contains_key(&key), "{id} redefines {key}");
        attributes.insert(key, rule);
    }
    Contract {
        body: file.request.body,
        params: schema(&file.request.params),
        item: schema(&file.response.schema),
        attributes,
    }
}

/// Every contract that some model serves.
fn served() -> BTreeSet<&'static str> {
    MODELS
        .iter()
        .flat_map(|id| contracts(id))
        .copied()
        .collect()
}

fn model(id: &str) -> ConfiguredModel {
    let embeds = !contracts(id)
        .iter()
        .all(|contract| [CLASSIFY_IMAGE, OCR].contains(contract));
    ConfiguredModel {
        id: id.into(),
        revision: "v1".into(),
        space_id: embeds.then(|| format!("{id}/v1")),
        dataset: None,
        manifest: "unused".into(),
        backend: Backend::Cpu,
    }
}

fn content_type(contract: &Contract) -> &'static str {
    if contract.body == "text" {
        "text/plain; charset=utf-8"
    } else {
        "image/png"
    }
}

#[test]
fn every_served_contract_has_a_contract_file() {
    assert_eq!(
        served(),
        BTreeSet::from([EMBED_TEXT, EMBED_IMAGE, FACE_RECOGNIZE, CLASSIFY_IMAGE, OCR])
    );
    for id in served() {
        contract(id);
    }
}

#[test]
fn offerings_follow_the_contract_files() {
    for id in MODELS {
        for contract_id in contracts(id) {
            let contract = contract(contract_id);
            let offering = offering(&model(id), contract_id, true, Some("TreeOfLife200MCore"));
            let attributes: BTreeMap<_, _> = offering.attributes.into_iter().collect();
            for (key, (required, pattern)) in &contract.attributes {
                match attributes.get(key) {
                    None => assert!(!required, "{id} {contract_id}: no {key}"),
                    Some(value) => {
                        assert!(!value.is_empty(), "{id} {contract_id}: empty {key}");
                        if let Some(pattern) = pattern {
                            assert!(
                                pattern.is_valid(&json!(value)),
                                "{id} {contract_id}: {key}={value:?}"
                            );
                        }
                    }
                }
            }
            for key in attributes.keys() {
                assert!(
                    contract.attributes.contains_key(key),
                    "{id} {contract_id}: {key} is not defined by the contract"
                );
            }
            if contract.body == "image" {
                assert!(!offering.accepts.is_empty(), "{id} {contract_id}: accepts");
                for accept in &offering.accepts {
                    assert!(accept.starts_with("image/"), "{id} {contract_id}: {accept}");
                }
            } else {
                assert!(offering.accepts.is_empty(), "{id} {contract_id}: accepts");
            }
        }
    }
}

/// `check_header` accepts exactly the params that the contract's params
/// schema accepts.
#[test]
fn params_follow_the_contract_files() {
    let candidates = [
        "",
        " ",
        "{}",
        r#"{"top_k": 1}"#,
        r#"{"top_k": 100}"#,
        r#"{"top_k": 3.0}"#,
        r#"{"top_k": 0}"#,
        r#"{"top_k": 101}"#,
        r#"{"top_k": -1}"#,
        r#"{"top_k": 2.5}"#,
        r#"{"top_k": "3"}"#,
        r#"{"top_k": null}"#,
        r#"{"limit": 3}"#,
        "[]",
        "null",
        "{",
    ];
    for id in served() {
        let contract = contract(id);
        for params in candidates {
            let document = if params.trim().is_empty() {
                "{}"
            } else {
                params
            };
            let expected = serde_json::from_str::<Value>(document)
                .is_ok_and(|value| contract.params.is_valid(&value));
            let header = RequestHeader {
                contract: id.into(),
                model: None,
                content_type: content_type(&contract).into(),
                params: params.into(),
            };
            assert_eq!(
                check_header(&header).is_ok(),
                expected,
                "{id} with params {params:?}"
            );
        }
    }
}

#[test]
fn encoded_results_follow_the_contract_files() {
    let face = face::Face {
        bounds: [-2.0, 20.0, 30.0, 40.0],
        confidence: 0.9,
        landmarks: [
            [10.0, 30.0],
            [25.0, 30.0],
            [18.0, 38.0],
            [12.0, 45.0],
            [24.0, 45.0],
        ],
        embedding: [0.01; face::EMBEDDING_DIM],
    };
    let region = ocr::TextRegion {
        text: "EXIT".into(),
        confidence: 0.97,
        polygon: [[10, 12], [80, 12], [80, 40], [10, 40]],
    };
    let label = bioclip::Prediction {
        label: "Cardinalis cardinalis".into(),
        score: 0.75,
    };
    let labels = |labels: Vec<bioclip::Prediction>| Output::Labels {
        labels,
        label_set: "TreeOfLife200MCore".into(),
    };
    let outputs = [
        (
            EMBED_TEXT,
            Output::TextEmbedding(vec![0.1; siglip2::EMBEDDING_DIM]),
        ),
        (
            EMBED_IMAGE,
            Output::ImageEmbedding {
                embedding: vec![0.1; siglip2::EMBEDDING_DIM],
                aesthetic_score: 5.5,
            },
        ),
        (FACE_RECOGNIZE, Output::Faces(vec![face])),
        (FACE_RECOGNIZE, Output::Faces(Vec::new())),
        (CLASSIFY_IMAGE, labels(vec![label])),
        (CLASSIFY_IMAGE, labels(Vec::new())),
        (OCR, Output::TextRegions(vec![region])),
        (OCR, Output::TextRegions(Vec::new())),
    ];
    for (id, output) in outputs {
        let item: Value = serde_json::from_slice(&encode("space/v1", &output).unwrap()).unwrap();
        let errors: Vec<String> = contract(id)
            .item
            .iter_errors(&item)
            .map(|error| error.to_string())
            .collect();
        assert!(errors.is_empty(), "{id}: {errors:?}\n{item}");
    }
}

#[derive(Deserialize)]
struct Lock {
    sdk_revision: String,
    files: BTreeMap<String, String>,
}

/// The copied files are the ones the lock lists, unchanged.
#[test]
fn copied_files_match_the_lock() {
    let root = workspace();
    let lock: Lock =
        toml::from_str(&fs::read_to_string(root.join("home-native.lock")).unwrap()).unwrap();
    assert!(!lock.sdk_revision.is_empty());
    let mut present = BTreeSet::from(["proto/home_native/v2/home_native.proto".to_owned()]);
    for entry in fs::read_dir(root.join("contracts")).unwrap() {
        let entry = entry.unwrap().path();
        let files: Vec<PathBuf> = if entry.is_dir() {
            fs::read_dir(&entry)
                .unwrap()
                .map(|file| file.unwrap().path())
                .collect()
        } else {
            vec![entry]
        };
        for file in files {
            present.insert(
                file.strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
        }
    }
    assert_eq!(
        present,
        lock.files.keys().cloned().collect(),
        "run tools/home-native-sync.py"
    );
    for (path, digest) in &lock.files {
        let actual = format!("{:x}", Sha256::digest(fs::read(root.join(path)).unwrap()));
        assert_eq!(
            &actual, digest,
            "{path} differs from the SDK copy; run tools/home-native-sync.py"
        );
    }
}
