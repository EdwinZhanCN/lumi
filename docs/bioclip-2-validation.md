# BioCLIP 2 validation

## Zero-shot classification

To run the classification reference test, set `LUMI_MODEL_MANIFEST` to the
absolute bundle manifest path, `LUMI_CLASSIFY_BACKEND` to the target backend,
`LUMI_CLASSIFY_IMAGES` to the BioCLIP sample image directory, and
`LUMI_CLASSIFY_REFERENCE` to the corresponding `ref.top5.json`.

```sh
cargo test --release -p lumi-core --test bioclip_classification -- --ignored --nocapture
```

Set `LUMI_CLASSIFY_TENSORS` to the headerless FP32 fixture instead of passing
the image directory to exercise the preprocessed-tensor path.

## Encoder reference

Use a batch-one FP16 BioCLIP 2 VMFB for the selected backend. To build one
for the local CPU, compile the decomposed MLIR bytecode from the
`iree-inference` BioCLIP 2 export.

```sh
iree-compile vision.b1.r224.f16.decomposed.mlirbc \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host --iree-opt-level=O2 -o vision.cpu.vmfb
```

The same export workflow creates `pixels.npy` and `ref.fp32.npy`. Convert
both arrays to little-endian FP32 without NumPy headers, preserving row order.

```sh
python -c 'import numpy as np; np.load("pixels.npy").astype("<f4").tofile("pixels.f32"); np.load("ref.fp32.npy").astype("<f4").tofile("reference.f32")'
```

Run the test from the Lumi workspace:

```sh
LUMI_TEST_BACKEND=cpu \
LUMI_TEST_VMFB=/path/to/vision.cpu.vmfb \
LUMI_TEST_PIXELS=/path/to/pixels.f32 \
LUMI_TEST_REFERENCE=/path/to/reference.f32 \
cargo test --test bioclip_reference bioclip_matches_reference -- --ignored --nocapture
```

See the [model bundle and CPU build](bioclip-2.md) for setup.
