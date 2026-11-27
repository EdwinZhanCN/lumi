use std::{panic, path::Path};

use half::f16;
use hnswlib_rs::HnswIndex;
use memmap2::Mmap;
use serde::{
    Deserialize, Deserializer,
    de::{SeqAccess, Visitor},
};

use super::{EMBEDDING_DIM, Embedding, Prediction};
use crate::{
    Error,
    repository::{DatasetFiles, repository_error},
};

const RERANK_COUNT: usize = 200;
const SEARCH_EF: usize = 256;
const LOGIT_SCALE: f32 = 100.0;

self_cell::self_cell! {
    struct MappedHnsw {
        owner: Mmap,

        #[covariant]
        dependent: HnswIndex,
    }
}

pub(super) struct Dataset {
    embeddings: Mmap,
    data_offset: usize,
    labels: Vec<Box<str>>,
    graph: MappedHnsw,
}

impl Dataset {
    pub fn load(root: &Path, files: &DatasetFiles) -> Result<Self, Error> {
        if !cfg!(all(target_endian = "little", target_pointer_width = "64")) {
            return Err(repository_error(
                root,
                "HNSW requires a 64-bit little-endian host",
            ));
        }
        let (embedding_path, embeddings) = files.embeddings.open(root)?;
        let (rows, data_offset) = npy_rows(&embeddings).ok_or_else(|| {
            repository_error(
                &embedding_path,
                "expected a C-order FP16 NPY v1 matrix with 768 columns",
            )
        })?;
        let (label_path, label_data) = files.labels.open(root)?;
        let Labels(labels) = serde_json::from_slice(&label_data)
            .map_err(|err| repository_error(&label_path, err))?;
        if labels.len() != rows {
            return Err(repository_error(
                &label_path,
                format!("expected {rows} labels, found {}", labels.len()),
            ));
        }
        drop(label_data);
        let (index_path, index) = files.hnsw.open(root)?;
        let graph = MappedHnsw::try_new(index, |data| {
            let mut index = panic::catch_unwind(|| HnswIndex::load(EMBEDDING_DIM, data))
                .map_err(|_| repository_error(&index_path, "invalid HNSW index"))?;
            if index.cur_element_count != rows
                || index.offset_data.checked_add(4 * EMBEDDING_DIM) != Some(index.label_offset)
                || index.labels().any(|label| label >= rows)
            {
                return Err(repository_error(
                    &index_path,
                    "HNSW rows or vector dimensions differ from the dataset",
                ));
            }
            index.ef = SEARCH_EF;
            Ok(index)
        })?;
        Ok(Self {
            embeddings,
            data_offset,
            labels,
            graph,
        })
    }

    pub fn predict(&self, query: &Embedding, top_k: usize) -> Result<Vec<Prediction>, Error> {
        let norm = dot(query, query).sqrt();
        let normalized = query.map(|value| value / norm);
        let candidates = panic::catch_unwind(|| {
            self.graph.borrow_dependent().search_knn(
                &normalized,
                RERANK_COUNT.min(self.labels.len()),
                |a, b| f64::from(1.0 - dot(a, b)),
            )
        })
        .map_err(|_| Error::IncompatibleModel("BioCLIP HNSW search failed".into()))?;

        let mut scores: Vec<_> = candidates
            .into_iter()
            .filter_map(|(row, _)| {
                let cosine = self.cosine(row, &normalized);
                cosine.is_finite().then_some((row, cosine))
            })
            .collect();
        scores.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.cmp(b)));
        let Some(&(_, max)) = scores.first() else {
            return Err(Error::IncompatibleModel(
                "BioCLIP search returned no valid candidates".into(),
            ));
        };
        let weight = |cosine: f32| ((cosine - max) * LOGIT_SCALE).exp();
        let total = scores
            .iter()
            .map(|&(_, cosine)| weight(cosine))
            .sum::<f32>();
        Ok(scores
            .into_iter()
            .take(top_k)
            .map(|(row, cosine)| Prediction {
                label: self.labels[row].to_string(),
                score: weight(cosine) / total,
            })
            .collect())
    }

    fn cosine(&self, row: usize, normalized_query: &Embedding) -> f32 {
        let row_size = 2 * EMBEDDING_DIM;
        let start = self.data_offset + row * row_size;
        let mut numerator = 0.0;
        let mut squared_norm = 0.0;
        for (&bytes, &q) in self.embeddings[start..start + row_size]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(normalized_query)
        {
            let value = f16::from_le_bytes(bytes).to_f32();
            numerator += q * value;
            squared_norm += value * value;
        }
        numerator / squared_norm.sqrt()
    }
}

fn npy_rows(bytes: &[u8]) -> Option<(usize, usize)> {
    let prefix = bytes.strip_prefix(b"\x93NUMPY\x01\x00")?;
    let header_size = usize::from(u16::from_le_bytes(prefix.get(..2)?.try_into().ok()?));
    let offset = 10 + header_size;
    let header = std::str::from_utf8(bytes.get(10..offset)?).ok()?.trim();
    let shape = header
        .strip_prefix("{'descr': '<f2', 'fortran_order': False, 'shape': (")?
        .strip_suffix("), }")?;
    let (rows, columns) = shape.split_once(',')?;
    let rows = rows.trim().parse::<usize>().ok()?;
    let columns = columns.trim().parse::<usize>().ok()?;
    let size = rows.checked_mul(2 * EMBEDDING_DIM)?.checked_add(offset)?;
    (rows > 0 && columns == EMBEDDING_DIM && bytes.len() == size).then_some((rows, offset))
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Taxon {
    kingdom: String,
    phylum: String,
    class: String,
    order: String,
    family: String,
    genus: String,
    species: String,
    common_name: String,
}

struct Labels(Vec<Box<str>>);

impl<'de> Deserialize<'de> for Labels {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Taxa;
        impl<'de> Visitor<'de> for Taxa {
            type Value = Labels;

            fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                fmt.write_str("an ordered array of taxonomy records")
            }

            fn visit_seq<S: SeqAccess<'de>>(self, mut sequence: S) -> Result<Labels, S::Error> {
                let mut labels = Vec::new();
                while let Some(taxon) = sequence.next_element::<Taxon>()? {
                    let mut ranks = [
                        &taxon.kingdom,
                        &taxon.phylum,
                        &taxon.class,
                        &taxon.order,
                        &taxon.family,
                        &taxon.genus,
                        &taxon.species,
                        &taxon.common_name,
                    ]
                    .map(|rank| rank.trim());
                    for rank in &mut ranks {
                        if rank.is_empty() {
                            *rank = "*";
                        }
                    }
                    labels.push(ranks.join("/").into_boxed_str());
                }
                Ok(Labels(labels))
            }
        }
        deserializer.deserialize_seq(Taxa)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
