"""Estimate the loss of a thin mark from neighbouring printed strokes. No text input."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def quality_strip(ink):
    x, y, w, h = cv2.boundingRect((ink > 55).astype(np.uint8))
    image = np.zeros((24, 160), np.uint8)
    if h and w:
        width = min(156, max(2, round(w * 20 / h)))
        image[2:22, 2 : 2 + width] = cv2.resize(
            ink[y : y + h, x : x + w], (width, 20), interpolation=cv2.INTER_LINEAR
        )
    return image


class StrokeReader:
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def run(self, crops):
        if not crops:
            return []
        x = np.stack([quality_strip(im) for im in crops])[:, None].astype(np.float32) / 255.0
        out = self.session.run(None, {"ink": x})[0].ravel()
        if not (np.isfinite(out).all() and (out >= 0.0).all() and (out <= 1.0).all()):
            raise ValueError("Invalid stroke inference")
        return out.tolist()
