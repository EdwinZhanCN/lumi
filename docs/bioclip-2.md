# BioCLIP 2

## Inference

`lumi-core` runs local model sessions with IREE. Its first model is the
BioCLIP 2 vision encoder. It accepts preprocessed RGB tensors shaped
`[B, 3, 224, 224]` and returns a 768-element embedding per image. The
`encode` method handles one image and works with the static batch-one VMFB.
`encode_batch` can also use a dynamic VMFB.

`BioClipBatcher` collects independent single-image requests in a bounded
FIFO queue for one model session. It dispatches when the batch is full or the
oldest pending request reaches the configured batching delay. A busy worker
can add queue time. Each caller receives its corresponding embedding.
Set the maximum batch size within the range of the selected VMFB.

Cargo fetches `iree-runtime` at the commit pinned in the workspace manifest.
The crate selects and verifies the native library for the build target. Lumi
enables Metal on Apple Silicon, Vulkan and CUDA on Linux and Windows x86-64,
and Vulkan on Windows ARM64. Every profile includes the CPU drivers.

## Zero-shot classification

Pass the path to a model bundle's TOML manifest when loading the classifier.
The manifest names the VMFB for each platform and backend and pins the three
files for each TreeOfLife dataset with SHA-256. Core owns the BioCLIP input
transform, IREE tensor contract, HNSW search, cosine reranking, and scoring.

The local bundle lives at `models/bioclip-2/v1/`. The
[`bioclip-2-v1.toml` manifest](../model-repository/bioclip-2-v1.toml)
is the source to install as `manifest.toml` beside the bundle files. Keep
using the same bundle revision during development. After publication, install
replacements in new directories and keep existing revisions immutable.
The default dataset is TreeOfLife200MCore. TreeOfLife200M is optional.
CPUs use the configured batch size and a 2 ms batching window.
GPUs execute at batch one with zero batching delay.

## Serving

Lumi serves the classifier as the Home Native contract `hn.classify.image/1`
with the attributes `classify.domain=species` and `classify.label_set` set
to the dataset ID. It is the contract's default model. The request body is
one JPEG, PNG, or WebP image, and the optional `top_k` parameter takes 1 to
100 labels, five by default. Add this entry to a Lumi configuration; the
optional `dataset` selects a dataset other than the manifest default.

```toml
[[models]]
id = "bioclip-2"
revision = "v1"
manifest = "models/bioclip-2/v1/manifest.toml"
backend = "cpu"
# dataset = "TreeOfLife200M"
```

The classifier produces no comparable embeddings, so its entry has no
`space_id`. Concurrent requests share the CPU batches.

The VMFBs use `imageomics/bioclip-2` revision
`2957b322090f9cb17ae72c71981c7218a28d81e0` and the IREE 3.14-based toolchain
used by `iree-inference`.

```sh
cargo run --release -p lumi-core --example classify -- \
  models/bioclip-2/v1/manifest.toml cpu /path/to/photo.jpg
```

Pass `TreeOfLife200M` after the image path to select the full dataset. A
second optional argument controls top-k. JPEG, PNG, and WebP are enabled
by default. `--features avif` adds AVIF decoding using system `dav1d`.
Call the blocking classification API from a worker thread in an async app.

## Build the CPU VMFB

From the `iree-inference` checkout, export the same checkpoint with a dynamic
first dimension supporting batch sizes 1–8.

```sh
.venv-metal/bin/python compiler/targets/metal/export.py iree \
  third_party/bioclip-2/upstream third_party/bioclip-2/out \
  --dynamic-batch-max 8 --attention decomposed
```

From the Lumi workspace, build the universal CPU VMFB from the dynamic batch
export.

```sh
python3 tools/model-build/compile-universal-cpu.py \
  /path/to/vision.b1to8.r224.f16.decomposed.mlirbc vision.cpu.vmfb
```

## Build the GPU VMFBs

See [the MLX GEMM build](metal-mlx-gemm.md) for the v1 Metal artifact.

Use `vision.b1.r224.f16.decomposed.mlirbc` from the same BioCLIP export
with `--batch 1 --attention decomposed`. The Vulkan VMFB needs the
[fork compiler](ocr.md#build) with the SPIR-V vector transfer alignment fix
and the [shared Vulkan target](../tools/model-build/vulkan-fp16-target.mlirattr).
The fork build has no Torch input, so IREE 3.14.0 first lowers the bytecode to
IREE input. From the Lumi workspace, set `source_mlir` and `out` to absolute
paths for the input bytecode and an existing output directory, and `fork` to
the fork's `iree-compile`.

```sh
iree-compile "$source_mlir" --iree-hal-target-device=metal -o "$out/metal.vmfb"
iree-compile "$source_mlir" --compile-to=input --emit-mlir-bytecode \
  -o "$out/input.mlirbc"
"$fork" "$out/input.mlirbc" --compile-from=input \
  "--iree-hal-target-device=$(cat tools/model-build/vulkan-fp16-target.mlirattr)" \
  --iree-dispatch-creation-element-wise-fuse-multi-reduction=false \
  --iree-dispatch-creation-enable-aggressive-fusion=false \
  -o "$out/vulkan.vmfb"
```

If the macOS compiler lacks the CUDA target, compile the same input in a Linux
ARM64 container on the Mac.

```sh
docker run --rm --platform linux/arm64 \
  --mount "type=bind,src=$source_mlir,dst=/model.mlirbc,readonly" \
  --mount "type=bind,src=$out,dst=/out" \
  python:3.12-slim sh -ec '
    python -m pip install iree-base-compiler==3.14.0
    iree-compile /model.mlirbc --iree-hal-target-device=cuda \
      --iree-cuda-target=sm_80 --iree-cuda-use-ptxas=false -o /out/cuda.vmfb
  '
```

See [reference tests](bioclip-2-validation.md) and the [batching benchmark](benchmarks/bioclip-2-batching.md).
