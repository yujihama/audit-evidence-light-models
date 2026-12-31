"""Image-only review of a possible low-resolution, thresholded scan. Never read its text."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np

from .image import MODEL
from .provenance import digest

BINS = (0.015, 0.05, 0.12, 0.22, 0.35, 0.5, 0.65, 0.78, 0.88, 0.95, 0.985)
STEPS = (0.25, 0.5, 0.75, 0.9)
INPUTS = len(BINS) + 2 * (len(STEPS) + 3)
VERSION = "ink-transitions-1"


def features(gray):
    # Sample around dark strokes, excluding long rules on the edge of a known field.
    h, w = gray.shape
    x, y = max(1, w // 36), max(1, h // 10)
    core = gray[y : h - y, x : w - x]
    if core.size < 16:
        return None
    ink = cv2.absdiff(core, int(np.median(core)))
    peak = int(ink.max())
    if peak < 60:
        return None
    values = ink.astype(np.float32) / peak
    black = values > 0.5
    if black.sum() < 8:
        return None
    near = cv2.dilate(black.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pixels = values[near]
    # A JPEG image may have no pure black or white left. Measure the shape of
    # transitions and coincident neighbouring scan lines at the native resolution.
    row = [float((pixels < cut).mean()) for cut in BINS]
    for axis in [0, 1]:
        delta = np.abs(np.diff(values, axis=axis))
        edge = delta[delta > 0.10]
        row.extend(float((edge > cut).mean()) if edge.size else 0.0 for cut in STEPS)
        bands = black if axis == 0 else black.T
        union = (bands[1:] | bands[:-1]).sum(axis=1)
        changed = (bands[1:] ^ bands[:-1]).sum(axis=1)
        overlap = changed[union > 0] / union[union > 0]
        row.extend(float((overlap < cut).mean()) if overlap.size else 0.0 for cut in (0.01, 0.05, 0.15))
    return np.asarray(row, dtype=np.float64)


def predict(x, params):
    v = (x - np.asarray(params["mean"])) / np.asarray(params["scale"])
    for layer in params["layers"][:-1]:
        v = v @ np.asarray(layer["weight"]).T + np.asarray(layer["bias"])
        v = v / (1.0 + np.exp(-np.clip(v, -50, 50)))
    last = params["layers"][-1]
    z = v @ np.asarray(last["weight"]).T + np.asarray(last["bias"])
    return (1.0 / (1.0 + np.exp(-np.clip(z, -50, 50))))[..., 0]


def checksum(payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf8")).hexdigest()


@lru_cache(maxsize=1)
def load_scan(path=MODEL / "scan.json"):
    data = path.read_bytes()
    meta = json.loads(data)
    pinned = meta.pop("sha256")
    if (
        checksum(meta) != pinned
        or meta["version"] != VERSION
        or meta["fonts_sha256"] != digest(MODEL / "fonts.json")
        or not 0 < meta["threshold"] < 1
        or len(meta["params"]["mean"]) != INPUTS
        or len(meta["params"]["scale"]) != INPUTS
        or min(meta["params"]["scale"]) <= 0
        or not np.isfinite(predict(np.zeros(INPUTS), meta["params"]))
    ):
        raise ValueError("Unverified scan classifier")
    return meta, hashlib.sha256(data).hexdigest()


def scan_evidence(image, field):
    meta, sha = load_scan()
    left, top, right, bottom = field["box"]
    crop = np.ascontiguousarray(np.rot90(image[top:bottom, left:right], field["rotation"] // 90))
    if hashlib.sha256(crop.tobytes()).hexdigest() != field["image"]["sha256"]:
        raise ValueError("Scan review pixels changed")
    x = features(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop)
    score = None if x is None else float(predict(x, meta["params"]))
    if score is not None and not 0 <= score <= 1:
        raise ValueError("Invalid scan score")
    return dict(score=score, threshold=meta["threshold"], model=sha)


def check_reprints(image, pending, reader):
    """Probe the strokes of reprocessed amounts. Never create a sign or a new reading."""
    checks, inputs = [], []
    for obs, ink in pending:
        if obs["kind"] != "amount" or obs["image"]["binary"]:
            continue
        check = scan_evidence(image, obs)
        obs["image"]["rescan"] = check
        if check["score"] is None or check["score"] < check["threshold"]:
            continue
        # Use only ink from the original image. Keep the derived scores separate
        # from the features the first-stage risk model learned on binary scans.
        inputs.append(cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
        checks.append(check)
    if not checks:
        return
    for name, model in (("stroke_loss", reader.stroke), ("phase_loss", reader.phase)):
        scores = model.run(inputs)
        if len(scores) != len(checks):
            raise ValueError("Incomplete rescan probes")
        for check, score in zip(checks, scores):
            check[name] = round(float(score), 7)
