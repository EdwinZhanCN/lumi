"""Write OpenCV YuNet and SFace results for images as JSON.

Runs OpenCV's FaceDetectorYN on each image resized to a 640-pixel long side,
as Lumi does, with Lumi's score and NMS thresholds, then aligns each face on
the full image with FaceRecognizerSF.alignCrop and embeds it with
FaceRecognizerSF.feature. Boxes and landmarks are in full-image pixels.

usage: face-reference.py YUNET_ONNX SFACE_ONNX OUTPUT IMAGE...
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DETECTION_SIZE = 640
SCORE_THRESHOLD, NMS_THRESHOLD = 0.65, 0.3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yunet")
    parser.add_argument("sface")
    parser.add_argument("output")
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    recognizer = cv2.FaceRecognizerSF.create(args.sface, "")
    results = {}
    for path in args.images:
        image = cv2.imread(path)
        h, w = image.shape[:2]
        side = max(h, w)
        rw, rh = (max(round(n * DETECTION_SIZE / side), 1) for n in (w, h))
        detector = cv2.FaceDetectorYN.create(
            args.yunet, "", (rw, rh), SCORE_THRESHOLD, NMS_THRESHOLD
        )
        _, faces = detector.detect(cv2.resize(image, (rw, rh)))
        scale = np.array([w / rw, h / rh] * 7, np.float32)
        faces = [] if faces is None else faces
        entries = []
        for face in faces:
            face = face.copy()
            face[:14] *= scale
            embedding = recognizer.feature(recognizer.alignCrop(image, face))[0]
            entries.append(
                {
                    "bounds": face[:4].tolist(),
                    "landmarks": face[4:14].reshape(5, 2).tolist(),
                    "confidence": float(face[14]),
                    "embedding": (embedding / np.linalg.norm(embedding)).tolist(),
                }
            )
        results[Path(path).name] = entries
    Path(args.output).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
