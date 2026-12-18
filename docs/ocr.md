# PP-OCRv6 tiny

Lumi serves the Home Native contract `hn.ocr/1` with three PaddleOCR
models: the
[PP-OCRv6 tiny detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx),
the [PP-LCNet_x1_0_textline_ori](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx)
text line orientation classifier, and the
[PP-OCRv6 tiny recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx).
The pipeline follows the PaddleX 3.7 OCR pipeline with PaddleOCR's default
settings and without document preprocessing:

1. The DB detector finds text boxes. Lumi orders them top to bottom and left
   to right, as `SortQuadBoxes` does.
2. Each box is cropped upright with a perspective warp. A crop at least 1.5
   times as tall as it is wide turns a quarter turn counterclockwise.
3. The orientation classifier turns upside-down crops right side up. It runs
   on every crop, as with `use_textline_orientation`.
4. The CTC recognizer reads each crop.

A call returns every detected region in reading order, including regions
whose text is empty, as PaddleX does with its default score threshold of 0.
Each region has its text, the mean probability of its characters, and four
corners clockwise from the top-left of the text, in decoded image pixels. The
offering's `ocr.languages` attribute is `zh,en`, the languages of the
recognizer's model card.

## Static shapes

Every session takes a fixed input shape and runs one input at a time, on CPU
and on GPU alike. Lumi builds the detector for nine shapes, all with an
800-pixel long side:

| Aspect ratio | Landscape | Portrait |
|---|---|---|
| 1:1 | 800 × 800 | — |
| 4:3 | 800 × 608 | 608 × 800 |
| 3:2 | 800 × 544 | 544 × 800 |
| 16:9 | 800 × 448 | 448 × 800 |
| 2.17:1, phone screenshots | 800 × 384 | 384 × 800 |

Each one is the size that `DetResizeForTest` gives an image of that aspect
ratio with an 800-pixel long side. The Photos server sends OCR its 800-pixel
medium thumbnail, so for these ratios Lumi detects at exactly the size
PaddleX would. Lumi resizes an image straight to the shape nearest its aspect
ratio, as `DetResizeForTest` resizes straight to its rounded size.

The detector never reads padding. Its squeeze-and-excitation blocks average
over the whole input, so padding changes every box. On the samples under
[Validation](#validation), a 960 × 960 input with the image in a corner lost
11 of 85 regions and raised the character error rate to 0.150. Stretching an
image 12 % to an aspect ratio that is not its own raised it to 0.121.

The recognizer is built for widths 320, 640, 1280, and 3200. Lumi resizes a
crop to a height of 48 as `OCRReisizeNormImg` does and pads it on the right
to the narrowest width that holds it. PaddleX pads each crop the same way, to
the widest crop in its batch of six.

## Differences from PaddleX

- **Detection size.** An image with a long side above 800 pixels is detected
  at 800. PaddleX detects up to 4000. An image with a long side below 800 is
  enlarged to it, and an image whose aspect ratio is not in the table is
  stretched to the nearest one.
- **Recognizer padding.** A crop is padded to its recognizer width, not to
  the widest crop in a batch. A PaddleX result already depends on the crops
  batched with it, and this padding changes the text about as much.
- **Decoding.** Lumi decodes images with the `image` crate. PaddleX decodes
  them with OpenCV's libjpeg-turbo and libwebp, whose pixels can differ.

Resizing and the perspective crop follow the fixed-point arithmetic of
OpenCV 4.10, the version PaddleX 3.7.2 requires. On the same 8-bit pixels they
match `cv::resize` with `INTER_LINEAR` and `cv::warpPerspective` with
`INTER_CUBIC` exactly.

## Installation

Lumi 0.1.4 selects v2 for new and regenerated configurations. The v2
bundle changes only the four CUDA recognition VMFBs. With downloads enabled,
lumid copies matching files from the adjacent v1 cache after verifying their
SHA256 checksums. The original v1 directory remains available for rollback.
After `lumi update`, run `lumi apply` to regenerate the configuration.
Clients can omit the revision or specify the revision configured on the server.

Install the [v2 manifest](../model-repository/pp-ocrv6-tiny-v2.toml) as
`models/pp-ocrv6-tiny/v2/manifest.toml`, with `dictionary.txt` and the
referenced files under `models/pp-ocrv6-tiny/v2/encoder/`. Add this entry to
a Lumi configuration. OCR has no embedding space.

```toml
[[models]]
id = "pp-ocrv6-tiny"
revision = "v2"
manifest = "models/pp-ocrv6-tiny/v2/manifest.toml"
backend = "cpu"
```

The OCR model is always the default offering for `hn.ocr/1`. Invoke the
contract with the encoded image as the request body.

```sh
python3 -c 'import base64,json,sys; print(json.dumps({"header":{"contract":"hn.ocr/1","contentType":"image/jpeg"},"body":base64.b64encode(open(sys.argv[1],"rb").read()).decode()}))' /path/to/photo.jpg \
  | grpcurl -plaintext -import-path proto -proto home_native/v2/home_native.proto \
      -d @ 127.0.0.1:50051 home_native.v2.HomeNative/Invoke
```

## Build

Download `inference.onnx` and `inference.yml` from each model repository.
The SHA-256 digests of the ONNX files are:

```text
193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8  PP-OCRv6_tiny_det_onnx/inference.onnx
38aa97cd4be591e0ad304e659f07ba30d946f27a63315433f6659c69c8778345  PP-LCNet_x1_0_textline_ori_onnx/inference.onnx
9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6  PP-OCRv6_tiny_rec_onnx/inference.onnx
```

The bundle's `dictionary.txt` is the `character_dict` list from the
recognizer's `inference.yml`, one character per line.

`prepare-onnx.py` fixes each graph's input shape. For the recognizer,
`--ctc-argmax` also replaces the final softmax with the class index and
probability of each step's most likely class. Import each graph at opset 18.
Set `det`, `cls`, and `rec` to the directories with the downloaded models and
`work` to a scratch directory, then run these commands from the Lumi
workspace.

```sh
prepare() { # name source shape [--ctc-argmax]
  python3 tools/model-build/prepare-onnx.py "$2" "$work/$1.onnx" --input-shape "$3" $4
  iree-import-onnx --opset-version 18 "$work/$1.onnx" -o "$work/$1.mlir"
}
for shape in 800x800 800x608 608x800 800x544 544x800 800x448 448x800 800x384 384x800; do
  prepare "det-$shape" "$det/inference.onnx" "1,3,${shape#*x},${shape%x*}"
done
prepare cls "$cls/inference.onnx" 1,3,80,160
for width in 320 640 1280 3200; do
  prepare "rec-$width" "$rec/inference.onnx" "1,3,48,$width" --ctc-argmax
done
```

The CPU VMFBs use IREE 3.14.0 with the CNN flags. Each VMFB contains AArch64
and x86-64 executables.

```sh
out=models/pp-ocrv6-tiny/v2/encoder
for mlir in "$work"/*.mlir; do
  model=$(basename "$mlir" .mlir)
  python3 tools/model-build/compile-universal-cpu.py "$mlir" "$out/$model-cpu.vmfb" \
    -- $(cat tools/model-build/cnn-cpu.flags)
done
```

The Metal and Vulkan VMFBs need the IREE compiler from
[EdwinZhanCN/iree](https://github.com/EdwinZhanCN/iree) at `d784e30` or later.
It carries the SPIR-V vector transfer alignment fix of
[iree-org/iree#25247](https://github.com/iree-org/iree/pull/25247): without it
the orientation classifier's Metal build returns wrong scores, and Vulkan
shares its SPIR-V code generation.
Build the compiler with the Metal and Vulkan targets; its LLVM needs CMake
3.31 or later. That build has no ONNX input, so IREE 3.14.0 first lowers each
imported graph to IREE input. Set `fork` to the fork's `iree-compile`.

```sh
for mlir in "$work"/*.mlir; do
  model=$(basename "$mlir" .mlir)
  iree-compile "$mlir" --compile-to=input -o "$work/$model.input.mlir"
  "$fork" "$work/$model.input.mlir" --compile-from=input \
    --iree-hal-target-device=metal --iree-metal-target-platform=macos \
    $(cat tools/model-build/cnn-gpu.flags) -o "$out/$model-metal.vmfb"
  "$fork" "$work/$model.input.mlir" --compile-from=input \
    "--iree-hal-target-device=$(cat tools/model-build/vulkan-fp16-target.mlirattr)" \
    $(cat tools/model-build/cnn-gpu.flags) -o "$out/$model-vulkan.vmfb"
done
```

Use IREE 3.14.0 for the CUDA detector and orientation classifier. For v2
recognition, set `cuda_fork` to the CUDA-enabled compiler built from
[EdwinZhanCN/iree at c89eed3](https://github.com/EdwinZhanCN/iree/commit/c89eed3cc1727cf5602177bc45c22aa5ecc137c9).
This revision distributes the CTC argmax reduction across GPU threads.

```bash
for mlir in "$work"/*.mlir; do
  model=$(basename "$mlir" .mlir)
  case "$model" in
    *.input) continue ;;
    rec-*)
      iree-compile "$mlir" --compile-to=input -o "$work/$model.input.mlir"
      compiler=("$cuda_fork" "$work/$model.input.mlir" --compile-from=input)
      ;;
    *) compiler=(iree-compile "$mlir") ;;
  esac
  "${compiler[@]}" --iree-hal-target-device=cuda \
    --iree-cuda-target=sm_80 --iree-cuda-use-ptxas=false \
    $(cat tools/model-build/cnn-gpu.flags) -o "$out/$model-cuda.vmfb"
done
```

`cnn-cpu.flags` enables IREE's microkernels and converts convolutions to
channels-last. `cnn-gpu.flags` converts convolutions to channels-last and
turns off the two dispatch fusions that produced wrong results on Metal.

Include the PaddleOCR Apache-2.0 license with redistributed artifacts, and
record the conversion and artifact checksums in the bundle.

## Validation

`tools/model-build/ocr-reference.py` runs the PaddleX 3.7.2 pipeline with
PaddleX's own processors on onnxruntime and writes its results as JSON. It
needs no Paddle runtime. Install `paddlex[ocr]==3.7.2` and `onnxruntime`:
the extra pins `opencv-contrib-python==4.10.0.84`, and another OpenCV version
gives different results. The `ocr_reference` test compares Lumi with those
results.

```sh
python3 tools/model-build/ocr-reference.py "$det" "$cls" "$rec" reference.json /path/to/images/*.webp
LUMI_OCR_BACKEND=cpu \
LUMI_OCR_MANIFEST=$PWD/models/pp-ocrv6-tiny/v2/manifest.toml \
LUMI_OCR_IMAGES=/path/to/images \
LUMI_OCR_REFERENCE=$PWD/reference.json \
cargo test --release -p lumi-core --test ocr_reference -- --ignored --nocapture
```

The samples were the
[Lumilio-Assets](https://github.com/EdwinZhanCN/Lumilio-Assets) café and
exhibition posters and the immich-app test-assets text album, reduced to an
800-pixel long side and saved as WebP at quality 80, like the Photos medium
thumbnail. On CPU and Metal, Lumi found all 85 reference regions with a
character error rate of 0.018. The detector shapes and recognizer padding
alone, run in PaddleX, account for 0.011. Re-encoding the samples once more
at quality 80 gives PaddleX itself 0.070.
