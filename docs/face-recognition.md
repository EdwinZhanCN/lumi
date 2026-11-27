# YuNet and SFace

Lumi uses two IREE modules for the Home Native contract
`hn.face.recognize/1`. YuNet detects faces and
five landmarks in an aspect-preserving 640 × 640 input. Lumi applies
non-maximum suppression and maps the boxes back to the decoded image. It
uses the five landmarks to sample 112 × 112 crops from that image. SFace
returns a normalized 128-dimensional embedding for each aligned face.

A call returns faces in descending detection confidence, up to 256 per
image. Each face has its box, confidence, five landmarks, and embedding. A valid image without a face returns an empty list. The model detects
and embeds one input at a time. Use embedding space `yunet-sface/v1` for
comparisons between these vectors. Faces with degenerate landmarks are skipped.

## Installation

Install the [v1 manifest](../model-repository/yunet-sface-v1.toml) as
`models/yunet-sface/v1/manifest.toml` and the referenced files under
`models/yunet-sface/v1/encoder/`. Add this entry to a Lumi configuration.

```toml
[[models]]
id = "yunet-sface"
revision = "v1"
space_id = "yunet-sface/v1"
manifest = "models/yunet-sface/v1/manifest.toml"
backend = "cpu"
```

A node dedicated to faces needs no `default_model`. A node serving SigLIP 2
can keep its existing default. The face model is always the
default offering for `hn.face.recognize/1`.

Invoke the contract with the encoded image as the request body.

```sh
python3 -c 'import base64,json,sys; print(json.dumps({"header":{"contract":"hn.face.recognize/1","contentType":"image/jpeg"},"body":base64.b64encode(open(sys.argv[1],"rb").read()).decode()}))' /path/to/photo.jpg \
  | grpcurl -plaintext -import-path proto -proto home_native/v2/home_native.proto \
      -d @ 127.0.0.1:50051 home_native.v2.HomeNative/Invoke
```

grpcurl prints the response item, a JSON document, as base64 in `body`.

## Build

Use the original FP32 [YuNet 2023mar ONNX](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
and [SFace 2021dec ONNX](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).
The upstream SHA-256 digests are:

```text
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx
```

Import with `iree-import-onnx --opset-version 18`. Opset 18 enables lowering
of MaxPool and BatchNormalization in the IREE ONNX importer. Both models take
fixed shapes and run one input at a time on every backend. Set `work` to the
directory containing the original ONNX files and run these commands from the
Lumi workspace.

```sh
out=models/yunet-sface/v1/encoder
mkdir -p "$out"
iree-import-onnx --opset-version 18 "$work/face_detection_yunet_2023mar.onnx" -o "$work/yunet.mlir"
iree-import-onnx --opset-version 18 "$work/face_recognition_sface_2021dec.onnx" -o "$work/sface.mlir"
for model in yunet sface; do
  python3 tools/model-build/compile-universal-cpu.py \
    "$work/$model.mlir" "$out/$model-cpu.vmfb" -- $(cat tools/model-build/cnn-cpu.flags)
done
```

The Metal and Vulkan VMFBs use the patched IREE compiler and the two-step
compile in the [PP-OCRv6 tiny build](ocr.md#build), with
`tools/model-build/cnn-gpu.flags`. Its two disabled dispatch fusions make the
Metal YuNet build match the CPU reference. For each CUDA module, use a
compiler with the CUDA target, such as the Linux ARM64 IREE 3.14.0 wheel in
the [CUDA build example](bioclip-2.md#build-the-gpu-vmfbs).

```sh
for model in yunet sface; do
  iree-compile "$work/$model.mlir" --iree-hal-target-device=cuda \
    --iree-cuda-target=sm_80 --iree-cuda-use-ptxas=false \
    $(cat tools/model-build/cnn-gpu.flags) -o "$out/$model-cuda.vmfb"
done
```

The CPU VMFBs each contain AArch64 and x86-64 executables.

Include the upstream [YuNet MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)
and [SFace Apache-2.0 license](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE)
with redistributed artifacts. Record the conversion from the upstream
ONNX files to VMFB and the artifact checksums in the bundle.

## Validation

`tools/model-build/face-reference.py` runs OpenCV's `FaceDetectorYN` and
`FaceRecognizerSF` on images resized as Lumi resizes them and writes the
faces as JSON. Use `opencv-contrib-python==4.10.0.84`. The `face_reference`
test compares Lumi with those results.

```sh
python3 tools/model-build/face-reference.py "$work/face_detection_yunet_2023mar.onnx" \
  "$work/face_recognition_sface_2021dec.onnx" reference.json /path/to/images/*.png
LUMI_FACE_BACKEND=cpu \
LUMI_FACE_MANIFEST=$PWD/models/yunet-sface/v1/manifest.toml \
LUMI_FACE_IMAGES=/path/to/images \
LUMI_FACE_REFERENCE=$PWD/reference.json \
cargo test --release -p lumi-core --test face_reference -- --ignored --nocapture
```

On six [Lumilio-Assets](https://github.com/EdwinZhanCN/Lumilio-Assets)
portraits saved as PNG, CPU and Metal found the same faces as OpenCV with the
same landmarks and confidences, and their embeddings had a cosine similarity
of at least 0.9995 with OpenCV's. From the original JPEG files, which Lumi and
OpenCV decode differently, the lowest was 0.994. The Vulkan and CUDA VMFBs
were compiled for these builds but not run.
