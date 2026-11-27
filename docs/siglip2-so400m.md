# SigLIP 2 SO400M

Load `siglip2-so400m-patch14-384` with `lumi_core::siglip2::Siglip2So400m`.
The text and vision towers return L2-normalized 1152-dimensional embeddings.
The vision path also returns an aesthetic score from the SO400M aesthetic head.
Store and search these embeddings within the SO400M model's embedding space.

- Text uses 64 token slots with right padding and truncation. The VMFB takes
  `i32[B, 64]`.
- Image input is RGB resized directly to 384 × 384 with bilinear filtering
  and normalized to `[-1, 1]`. The VMFB takes `f16[B, 3, 384, 384]`.
- CPU accepts explicit batches of 1–8 for both towers. GPU profiles use batch
  one. The bundle follows the [v1 platform targets](platform-support.md).

## Model bundle

Use [`siglip2-so400m-v1.toml`](../model-repository/siglip2-so400m-v1.toml)
as the manifest for `models/siglip2-so400m-patch14-384/v1`. Each backend
uses one VMFB of about 2.1 GiB containing the text tower, vision tower and
aesthetic head.

The towers use the [Google checkpoint](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f).
The recovered SO400M aesthetic weights are stored locally as
`models/siglip2-so400m-patch14-384/sources/aesthetic.safetensors` with SHA-256
`0df5da7b2443c4bb3dbaf9f8194cdd25d1b41a24aaf5e279317dd91eee9ffc77`.

## Build and validate

Use the [SigLIP 2 export environment](siglip2-base.md#build). Set `upstream`
to the directory containing the linked checkpoint, configuration and tokenizer
files. Set `out` to a working directory.

```sh
python tools/model-build/export-siglip2.py "$upstream" "$out" \
  --aesthetic-weights models/siglip2-so400m-patch14-384/sources/aesthetic.safetensors \
  --cpu-max-batch 8 --images /path/to/sample.jpg
python tools/model-build/compile-universal-cpu.py \
  "$out/siglip2.b1to8.mlirbc" "$out/cpu.vmfb"
```

Build Metal with the [MLX GEMM build](metal-mlx-gemm.md). For Vulkan and CUDA,
use the [GPU build commands](bioclip-2.md#build-the-gpu-vmfbs) with
`source_mlir` set to the absolute path of `siglip2.b1.mlirbc`.
Add `--iree-stream-resource-max-allocation-size=1073741824` to the Vulkan
command. This caps individual packed weight allocations at 1 GiB while keeping
all weights in one VMFB.

Set the [reference test paths and backend](siglip2-base.md#validate) for the
SO400M bundle and fixtures.

```sh
LUMI_SIGLIP_VARIANT=so400m \
  cargo test --release -p lumi-core --test siglip2_reference -- --ignored --nocapture
```

On identical preprocessed tensors, the reference test requires embedding cosine
similarity of at least `0.9999` and aesthetic score error below `0.015`.
The JPEG path includes decoder and resize differences and uses thresholds of
`0.999` and `0.08` for the same metrics.

On Apple Silicon, the local bundle passed the Rust reference test for CPU
batches 1–8 and Metal batch one. Matching four texts and four preprocessed
images against the prior FP16 ONNX exports gave a minimum cosine similarity of
`0.999995` to the FP32 reference.

Vulkan and CUDA GPU tests and Windows runtime validation are pending.
