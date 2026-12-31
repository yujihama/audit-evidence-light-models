"""Pixel-only, veto-only secondary check for unfamiliar symbols in critical fields."""

import json
import math

import numpy as np
import onnxruntime as ort

from .evidence import norm
from .image import CHARS, MODEL, WIDTH, normalize
from .marks import DEV_MARKS, NOVEL, TRAIN_MARKS, UNSEEN
from .provenance import digest
from .vision import project


class ShapeGuard:
    def __init__(self, root=MODEL, threads=1, *, calibration=False):
        path = root / "marks.onnx"
        self.sha256 = digest(path)
        metadata = json.loads((root / "marks.json").read_text(encoding="utf8"))
        if (
            self.sha256 != metadata["sha256"]
            or digest(MODEL / "fonts.json") != metadata["fonts_sha256"]
            or metadata["alphabet"] != CHARS
            or metadata["negatives"] != TRAIN_MARKS
            or metadata["development"] != DEV_MARKS
            or set(metadata.get("additional", "")).intersection(
                CHARS + TRAIN_MARKS + DEV_MARKS + NOVEL + UNSEEN
            )
            or metadata["stride"] != 4
        ):
            raise ValueError("Unexpected symbol detector or training set")
        self.stride = metadata["stride"]
        self.cutoffs = None
        if not calibration:
            rule = metadata["calibration"]
            self.cutoffs = rule["thresholds"]
            pin = json.loads((MODEL / "risk_commercial_int8.json").read_text(encoding="utf8"))["partitions"][
                "calibrate"
            ]
            if any(rule[k] != pin[k] for k in ("manifest_sha256", "truth_sha256")):
                raise ValueError("Unexpected glyph calibration split")
            if rule["split"] != "calibrate" or not all(0 < self.cutoffs[k] <= 1 for k in ("binary", "other")):
                raise ValueError("Invalid rejection calibration")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # Yield the worker cores while the page OCR and other readers run.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def run(self, jobs):
        """Two uncropped views. A peak is a rough location, never a glyph box."""
        results = []
        for offset in range(0, len(jobs), 32):
            batch = jobs[offset : offset + 32]
            views = [normalize(ink, *args) for ink, _, _, _ in batch for args in ((21, 0, 8), (19, 1, 12))]
            x = np.stack([v[0] for v in views])[:, None].astype(np.float32) / 255.0
            (scores,) = self.net.run(["scores"], {"ink": x})
            if scores.shape != (len(views), WIDTH // self.stride) or not np.isfinite(scores).all():
                raise ValueError("Invalid symbol evidence")
            for i, (_, box, rotation, binary) in enumerate(batch):
                span = []
                for j in (2 * i, 2 * i + 1):
                    k = int(scores[j].argmax())
                    p = 1.0 / (1.0 + math.exp(-float(np.clip(scores[j, k], -50, 50))))
                    ox, oy, sx, sy = views[j][1]
                    point = project(
                        ((k + 0.5) * self.stride - ox) / sx,
                        (x.shape[2] / 2 - oy) / sy,
                        box,
                        rotation,
                    )
                    span.append(dict(xy=point, score=round(p, 9)))
                score = round(math.sqrt(span[0]["score"] * span[1]["score"]), 9)
                kind = "binary" if binary else "other"
                results.append(
                    dict(
                        score=score,
                        threshold=self.cutoffs[kind] if self.cutoffs else None,
                        group=kind,
                        peaks=span,
                        model=self.sha256,
                    )
                )
        return results


def hold_unfamiliar(f, policy=None):
    """Keep a review suggestion intact. Neither replace nor complete a glyph."""
    evidence = f.get("shape_check")
    if not evidence or f["status"] in (
        "処理失敗",
        "未検出",
        "確認済み空欄",
        "部分不明",
        "読取不能",
    ):
        return f
    if not 0 < evidence["threshold"] <= 1.0 or not 0 <= evidence["score"] <= 1.0:
        raise ValueError("Uncalibrated symbol evidence")
    # A weak shape alarm and conflicting texts warrant inspection, but still
    # leave the suggestion legible. Only a full alarm marks it unknown.
    conflict = norm(f["source_text"]) != norm(f["candidate"])
    cutoff = min(0.50, evidence["threshold"]) if conflict else evidence["threshold"]
    if policy:
        group = "binary" if f["image"]["binary"] else "other"
        if (
            evidence["model"] != policy["model"]
            or evidence["group"] != group
            or evidence["threshold"] != policy["thresholds"][group]
            or not 0 < policy["review"][group] <= evidence["threshold"]
        ):
            raise ValueError("Inconsistent shape evidence")
        cutoff = min(cutoff, policy["review"][group])
    f = dict(f, shape_check=dict(evidence, applied_threshold=cutoff, text_conflict=conflict))
    if evidence["score"] < cutoff:
        return f
    if evidence["score"] < evidence["threshold"]:
        return dict(
            f,
            status="要確認",
            coverage_verified=False,
            auto_value=None,
            reasons=[*f["reasons"], "shape_disagreement" if conflict else "weak_shape_alarm"],
        )
    # An anomaly can be a fragment, two touching symbols or a different glyph.
    # Don't invent its number or position in the returned string.
    return dict(
        f,
        status="部分不明" if len(f["candidate"]) > 1 else "読取不能",
        coverage_verified=False,
        display="［不明］",
        auto_value=None,
        recognized=0,
        reasons=[*f["reasons"], "unfamiliar_glyph"],
    )
