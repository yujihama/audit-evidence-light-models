"""Read only local pixels around a glyph. This check cannot add, remove or replace a character."""

import json

import cv2
import numpy as np
import onnxruntime as ort

from .image import MODEL
from .provenance import digest

PAIRS = ("0O", "1I", ",.")
LABELS = "".join(PAIRS)
EXTENDED = LABELS + "23456789ABCDEFGHJKLMNPQRSTUVWXYZ-+/:"
H, W = 32, 52


def groups(kind, alphabet):
    if alphabet == EXTENDED:
        return {
            "amount": (",.", "+-"),
            "id": (*PAIRS, "23456789", "ABCDEFGHJKLMNPQRSTUVWXYZ", "-+/:"),
            "account": ("0123456789",),
        }.get(kind, ())
    return {"amount": (",.",), "id": PAIRS[:2]}.get(kind, ())


def hold_ambiguous(field, rule):
    """Veto an otherwise confirmed value. Leave its spelling, raw readings and locations untouched."""
    if field["status"] != "確定":
        return field
    text = field["auto_value"]
    labels = rule.get("alphabet", LABELS)
    pairs = groups(field["kind"], labels)
    slots = [(i, pair) for i, ch in enumerate(text) for pair in pairs if ch in pair]
    if not slots:
        return field
    evidence = field.get("pair_check", {})
    indexed = {s["index"]: s["p"] for s in evidence.get("slots", [])}
    aligned = (
        evidence.get("model") == rule["model"]
        and len(indexed) == len(evidence.get("slots", []))
        and field["readings"]
        and len(field["readings"][0]["text"]) == len(text)
    )
    uncertain = []
    for index, pair in slots:
        p = indexed.get(index, [])
        limit = rule["thresholds"][pair]
        if field["kind"] == "account" and text != field["source_text"]:
            limit = max(limit, rule.get("disputed_account", limit))
        if (
            not aligned
            or len(p) != len(labels) + 1
            or not 0 < limit < 1
            or not all(0 <= value <= 1 for value in p)
            or abs(sum(p) - 1) > 1e-5
            or p[labels.index(text[index])] < limit
        ):
            uncertain.append(index)
    if not uncertain:
        return field
    return dict(
        field,
        status="要確認",
        auto_value=None,
        coverage_verified=False,
        ambiguous_indices=uncertain,
        reasons=[*field["reasons"], "ambiguous_shape"],
    )


def patch(ink, band, center, height=24, shift=0):
    """Keep native width/height ratios and neighbouring marks on both sides."""
    _, y, _, h = band
    scale = height / max(1, h)
    dx = W / 2.0 - center * scale + (scale - 1) / 2
    dy = H / 2.0 - (y + h / 2) * scale + (scale - 1) / 2 + shift
    transform = np.asarray(((scale, 0, dx), (0, scale, dy)), dtype=np.float32)
    return cv2.warpAffine(ink, transform, (W, H), flags=cv2.INTER_LINEAR)


def relative_x(xy, box, rotation):
    x, y = xy
    left, top, right, bottom = box
    return {0: x - left, 90: y - top, 180: right - x, 270: bottom - y}[rotation]


def positions(obs, ink, labels=LABELS):
    """Locate relevant glyphs with the independent density map when aligned."""
    visual = obs["readings"][0]
    centers, peaks = visual["centers"], visual["peaks"]
    n = len(peaks)
    allowed = "".join(groups(obs["kind"], labels))
    if not n or not allowed:
        return
    variants = [obs["source_text"], *(r["text"] for r in obs["readings"])]
    band = cv2.boundingRect((ink > 58).astype(np.uint8))
    for pos in range(n):
        if not any(len(v) == n and v[pos] in allowed for v in variants):
            continue
        xy = centers[pos] if len(centers) == n else peaks[pos]["xy"]
        x = relative_x(xy, obs["box"], obs["rotation"])
        yield pos, xy, patch(ink, band, x)


class PairCheck:
    def __init__(self, directory, threads=1):
        path = directory / "pairs.onnx"
        self.sha256 = digest(path)
        meta = json.loads((directory / "pairs.json").read_text(encoding="utf-8"))
        if (
            self.sha256 != meta["sha256"]
            or digest(MODEL / "fonts.json") != meta["fonts_sha256"]
            or meta["alphabet"] not in (LABELS, EXTENDED)
            or meta["shape"] != [H, W]
        ):
            raise ValueError("Unregistered glyph pair model")
        self.alphabet = meta["alphabet"]
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict(self, patches):
        for offset in range(0, len(patches), 128):
            block = np.asarray(patches[offset : offset + 128], dtype=np.float32)[:, None] / 255.0
            (logits,) = self.net.run(["logits"], {"ink": block})
            if logits.shape != (len(block), len(self.alphabet) + 1) or not np.isfinite(logits).all():
                raise ValueError("Invalid glyph verification")
            p = np.exp(logits - logits.max(1, keepdims=True))
            yield from p / p.sum(1, keepdims=True)

    def run(self, pending):
        requests = []
        for obs, ink in pending:
            if not groups(obs["kind"], self.alphabet):
                continue
            obs["pair_check"] = dict(model=self.sha256, slots=[])
            for pos, xy, crop in positions(obs, ink, self.alphabet):
                requests.append((obs, pos, xy, crop))
        scores = self.predict([crop for *_, crop in requests])
        for (obs, pos, xy, _), p in zip(requests, scores, strict=True):
            obs["pair_check"]["slots"].append(dict(index=pos, xy=xy, p=[round(float(x), 7) for x in p]))
