"""Write PaddleX 3.7 OCR results for images as JSON.

Runs PP-OCRv6 tiny with PaddleOCR's default OCR pipeline settings, without
document preprocessing, through PaddleX's own processors on onnxruntime. Each
model directory holds the official inference.onnx and inference.yml. PaddleX
itself needs no Paddle runtime for these processors.

usage: ocr-reference.py DET_DIR CLS_DIR REC_DIR OUTPUT IMAGE... [--max-side-limit N]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from paddlex.inference.models.common import Normalize, Resize, ToCHWImage
from paddlex.inference.models.text_detection.processors import (
    DBPostProcess,
    DetResizeForTest,
    NormalizeImage,
)
from paddlex.inference.models.text_recognition.processors import (
    CTCLabelDecode,
    OCRReisizeNormImg,
    ToBatch,
)
from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys
from paddlex.inference.pipelines.components.common.sort_boxes import SortQuadBoxes

# PaddleX's OCR pipeline configuration, OCR.yaml.
LIMIT_SIDE_LEN, LIMIT_TYPE = 64, "min"
THRESH, BOX_THRESH, UNCLIP_RATIO = 0.3, 0.6, 1.5
BATCH_SIZE = 6
SCORE_THRESH = 0.0


class Model:
    def __init__(self, directory):
        self.config = yaml.safe_load((Path(directory) / "inference.yml").read_text())
        self.session = ort.InferenceSession(
            str(Path(directory) / "inference.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name

    def run(self, batch):
        return self.session.run(None, {self.input: batch})

    def transform(self, name):
        ops = self.config["PreProcess"]["transform_ops"]
        return next(op[name] for op in ops if name in op)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("det")
    parser.add_argument("cls")
    parser.add_argument("rec")
    parser.add_argument("output")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--max-side-limit", type=int, default=4000)
    args = parser.parse_args()
    det, cls, rec = Model(args.det), Model(args.cls), Model(args.rec)

    resize = DetResizeForTest(limit_side_len=LIMIT_SIDE_LEN, limit_type=LIMIT_TYPE)
    normalize = NormalizeImage(**det.transform("NormalizeImage"))
    postprocess = DBPostProcess(
        thresh=THRESH,
        box_thresh=BOX_THRESH,
        unclip_ratio=UNCLIP_RATIO,
        max_candidates=det.config["PostProcess"]["max_candidates"],
    )
    sort, crop = SortQuadBoxes(), CropByPolys(det_box_type="quad")
    orientation_size = cls.transform("ResizeImage")["size"]
    orientation_norm = cls.transform("NormalizeImage")
    orientation_ops = [
        Resize(target_size=orientation_size),
        Normalize(
            scale=orientation_norm["scale"],
            mean=orientation_norm["mean"],
            std=orientation_norm["std"],
        ),
        ToCHWImage(),
    ]
    line_resize = OCRReisizeNormImg()
    decode = CTCLabelDecode(character_list=rec.config["PostProcess"]["character_dict"])

    results = {}
    for path in args.images:
        image = cv2.imread(path)
        [resized], shapes = resize(
            [image], LIMIT_SIDE_LEN, LIMIT_TYPE, max_side_limit=args.max_side_limit
        )
        [normalized] = normalize([resized])
        batch = normalized.transpose(2, 0, 1)[None].astype(np.float32)
        [polys], _ = postprocess(det.run(batch), shapes)
        polys = sort(polys) if len(polys) else []
        subs, kept = [], []
        for sub, poly in zip(crop(image, polys), polys):
            if sub.size > 0 and sub.shape[0] > 0 and sub.shape[1] > 0:
                subs.append(sub)
                kept.append(poly)
        for index, sub in enumerate(subs):
            rgb = [cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)]
            for op in orientation_ops:
                rgb = op(imgs=rgb)
            [scores] = cls.run(np.stack(rgb).astype(np.float32))
            if int(np.argmax(scores[0])) == 1:
                subs[index] = cv2.rotate(sub, cv2.ROTATE_180)
        order = sorted(range(len(subs)), key=lambda i: subs[i].shape[1] / float(subs[i].shape[0]))
        lines = [None] * len(subs)
        for start in range(0, len(order), BATCH_SIZE):
            chunk = order[start : start + BATCH_SIZE]
            [batch] = ToBatch()(line_resize([subs[i] for i in chunk]))
            texts, scores = decode(rec.run(batch))
            for i, text, score in zip(chunk, texts, scores):
                lines[i] = (text, score)
        results[Path(path).name] = [
            {
                "text": text,
                "confidence": score,
                "polygon": np.asarray(poly).astype(int).tolist(),
            }
            for (text, score), poly in zip(lines, kept)
            if score >= SCORE_THRESH
        ]
    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
