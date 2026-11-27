# Metal VMFBs with MLX GEMM

Lumi's batch-one Metal build can dispatch the BioCLIP 2 and SigLIP 2
Transformer projections and FFN linears to MLX Steel GEMM kernels. The
decomposed attention graph uses the same kernels for `QKᵀ` and `AV`. IREE
compiles softmax and the rest of the graph and dispatches the embedded Metal
library through `hal.dispatch.extern`.

The SigLIP 2 vision pooling head runs on IREE. Replacing the pool's
single-query GEMMs along with the main encoder GEMMs produced non-finite
outputs on the reference images. Both SigLIP text and vision Transformer
stacks use MLX for their projections, FFNs, `QKᵀ` and `AV`.

## Build

Use the IREE compiler with Torch input and the `iree-inference` fork's Metal
compiler with external executable support. Set `iree` to the absolute path
of the `iree-inference` checkout and `work` to a writable build directory.
Set `metal_compiler` to the fork compiler's `iree-compile` executable.
Build the GEMM library from the MLX revision pinned in its `justfile`.

```sh
xcrun -sdk macosx metal -O3 -fno-fast-math \
  -Wno-c++17-extensions -Wno-c++20-extensions -I "$iree/third_party/mlx" \
  -c "$iree/compiler/targets/metal/kernels/mlx_gemm.metal" -o "$work/mlx_gemm.air"
xcrun -sdk macosx metallib "$work/mlx_gemm.air" -o "$work/mlx_gemm.metallib"
```

Set `model_id` to the manifest's model ID. Set `source` to the batch-one,
decomposed Torch export for BioCLIP 2 or `siglip2.b1.mlirbc` for SigLIP 2.
The example selects regular GEMM kernels with M2 Pro tile choices.

```sh
python3 tools/model-build/compile-metal-mlx-gemm.py "$model_id" "$source" "$work/metal.vmfb" \
  --input-compiler "$iree/.venv-metal/bin/iree-compile" \
  --metal-compiler "$metal_compiler" \
  --rules "$iree/compiler/targets/metal/mlx_kernels.py" \
  --metallib "$work/mlx_gemm.metallib" --arch applegpu_g14s
```

The build checks that all configured GEMM workloads appear in the compiled
external dispatches. Validate the output with the
[BioCLIP 2 reference test](bioclip-2-validation.md) or
[SigLIP 2 reference test](siglip2-base.md#validate) using the Metal backend.

## Local verification

Measured on an Apple M2 Pro at batch one. Each result averages two medians
of 24 warmed calls. Calls include tensor upload and output readback. Image
decoding, model loading and BioCLIP index lookup are outside the timing.

| Encoder | Default IREE Metal | MLX GEMM |
| --- | ---: | ---: |
| BioCLIP 2 vision | 285.0 ms | 65.4 ms |
| SigLIP 2 Base text | 14.1 ms | 10.8 ms |
| SigLIP 2 Base vision | 57.5 ms | 22.1 ms |
| SigLIP 2 SO400M text | 54.1 ms | 32.6 ms |
| SigLIP 2 SO400M vision | 1205.0 ms | 257.7 ms |

The BioCLIP Rust test matched the reference top-1 for all 40 images. Both
SigLIP Rust tests passed for four texts, four JPEGs and their preprocessed
reference tensors. On the preprocessed inputs, embedding cosine exceeded
0.99998 and the maximum absolute aesthetic score error was below 0.008.
