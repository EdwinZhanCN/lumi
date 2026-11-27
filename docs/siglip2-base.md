# SigLIP 2 Base

`lumi_core::siglip2::Siglip2Base` encodes images and text into a shared
768-dimensional space. Both embeddings are L2-normalized. The vision
entry point also returns an aesthetic score evaluated on the pooled vision
features.

- Text uses the bundled tokenizer with 64 token slots, right padding and
  right truncation. The VMFB takes `i32[B, 64]`.
- Images are decoded to RGB, resized directly to 224 × 224 with bilinear
  filtering and normalized to `[-1, 1]` in NCHW order. Callers can pass
  preprocessed FP32 tensors. The VMFB takes `f16[B, 3, 224, 224]`.
- CPU supports explicit batches of 1–8 for both towers. GPU VMFBs use
  batch one. Each instance owns one blocking IREE session.

## Model bundle

The [v1 manifest](../model-repository/siglip2-base-v1.toml) pins four VMFBs
and `tokenizer.json` by SHA-256. The installed development copy is
`models/siglip2-base-patch16-224/v1/manifest.toml`. Each backend uses a
single VMFB containing the text tower, vision tower and aesthetic head.
The bundle uses the [v1 platform targets](platform-support.md).

The towers use [Google's SigLIP 2 Base checkpoint](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2).
The existing aesthetic weights are stored locally as
`models/siglip2-base-patch16-224/sources/aesthetic.safetensors`. Their SHA-256
is `ef7aff074b452a3ec832f1e819d5db559ffa30d4f1cf8b8e811af588d35fca55`.

## Build

Use the pinned IREE toolchain, the BioCLIP export environment and
`transformers==5.3.0`. Download the checkpoint, configuration and tokenizer
files from the linked revision. Run the export from the Lumi workspace.

```sh
python tools/model-build/export-siglip2.py "$upstream" "$out" \
  --aesthetic-weights models/siglip2-base-patch16-224/sources/aesthetic.safetensors \
  --cpu-max-batch 8 --images /path/to/sample.jpg
python tools/model-build/compile-universal-cpu.py \
  "$out/siglip2.b1to8.mlirbc" "$out/cpu.vmfb"
```

Build Metal with the [MLX GEMM build](metal-mlx-gemm.md). For Vulkan and CUDA,
use the [GPU build commands](bioclip-2.md#build-the-gpu-vmfbs) with
`source_mlir` set to the absolute path of `siglip2.b1.mlirbc`.

## Validate

Set `LUMI_SIGLIP_MANIFEST` to the absolute path of the installed manifest,
`LUMI_SIGLIP_REFERENCE` to the export output directory and
`LUMI_SIGLIP_IMAGES` to the sample image directory. Set
`LUMI_SIGLIP_BACKEND` to the backend under test.

```sh
cargo test --release -p lumi-core --test siglip2_reference -- --ignored --nocapture
```

The test checks tokenizer IDs, normalized embeddings and aesthetic scores
against the FP32 reference. It covers encoded images, preprocessed tensors
and each batch size in the selected profile.

The local bundle passed the Rust reference test on Apple Silicon for CPU
batches 1–8 and Metal batch one. Vulkan and CUDA GPU tests and Windows runtime
validation are pending.
