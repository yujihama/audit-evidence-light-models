"""Paired scanner simulation, with a zero-ink counterfactual for each generated training scan."""

import cv2
import numpy as np

from .paper import factors

MODES = ("fax", "pale", "copy", "fax_jpeg", "camera", "draft")
SEED = 6018681


def jpeg(a, quality):
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def simulate(gray, mode, seed, record=None):
    """Keep geometry, preserve the exact same random draws across experiment arms and blank controls."""
    if mode not in MODES or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a monochrome page and a known scanner mode")
    h, w = gray.shape
    rng = np.random.default_rng(seed)
    fax = mode in ("fax", "fax_jpeg")
    binary = fax or mode == "copy"
    yy, xx = {
        "fax": ((0.32, 0.63), (0.70, 0.95)),
        "fax_jpeg": ((0.36, 0.68), (0.7, 0.96)),
        "pale": ((0.69, 1), (0.72, 0.98)),
        "copy": ((0.50, 0.82), (0.64, 0.96)),
        "camera": ((0.53, 0.86), (0.57, 0.87)),
        "draft": ((0.43, 0.75), (0.68, 0.94)),
    }[mode]
    sh, sw = max(1, round(h * rng.uniform(*yy))), max(1, round(w * rng.uniform(*xx)))
    shade, grain, toner = factors(record, sh, sw, seed + 1669)
    ink = cv2.resize(255 - gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    if mode == "copy" and rng.integers(3) == 1:
        ink = cv2.dilate(ink, np.ones((2, 1), np.uint8))
    sigma = rng.uniform(0.28, 0.56) if binary else rng.uniform(0.36, 0.85)
    ink = cv2.GaussianBlur(ink, (5, 5), sigma)
    if mode == "camera":
        # Directional blur only on some crops, no geometric distortion of reference boxes.
        if rng.integers(3) == 0:
            ink = cv2.filter2D(ink, -1, np.array([[0.25, 0.5, 0.25]], np.float32))
    # Paper affects both contrast transfer and local thresholds. No new text is drawn.
    amplitude = rng.uniform(0.55, 1.0)
    gain = 1 + amplitude * (0.23 * toner - 0.18 * shade)
    noise = rng.standard_normal(ink.shape, dtype=np.float32)
    band = rng.standard_normal((sh, 1), dtype=np.float32)
    base = noise * rng.uniform(1.6, 6.5) * (1 + 0.64 * grain) + band * rng.uniform(0, 3.0)
    if binary:
        th = rng.uniform(62, 120) if fax else rng.uniform(75, 138)
        origin = base + amplitude * (17 * shade + 9 * grain)

        def scan(signal):
            return np.where(signal * gain + origin > th, 0, 255).astype(np.uint8)
    else:
        strength = {"pale": (0.32, 0.72), "camera": (0.46, 0.87), "draft": (0.55, 0.93)}[mode]
        contrast = rng.uniform(*strength)
        paper = {"pale": 233, "camera": 213, "draft": 242}[mode] - rng.uniform(-5, 12)
        shadow = {"pale": 22, "camera": 54, "draft": 22}[mode]
        origin = paper - amplitude * (shadow * shade + 7 * toner) + base

        def scan(signal):
            return np.clip(origin - contrast * gain * signal, 0, 255).astype(np.uint8)

    # Render the same sheet without any source ink. Background noise must not count as a surviving glyph.
    marked, empty = scan(ink), scan(0.0)
    if mode in ("camera", "fax_jpeg", "draft", "pale"):
        q = int(rng.integers(20, 74))
        marked, empty = jpeg(marked, q), jpeg(empty, q)
    sample = cv2.INTER_NEAREST if binary else cv2.INTER_CUBIC
    image, blank = (cv2.resize(a, (w, h), interpolation=sample) for a in (marked, empty))
    return image, cv2.subtract(blank, image)


def lost_glyphs(original, signal, boxes):
    """Test ink support in the ORIGINAL letter mask. Never infer a lost sign from the amount."""
    if not len(boxes):
        return []
    missing = []
    h, w = original.shape
    for i, (x, y, r, b) in enumerate(boxes):
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            missing.append(i)
            continue
        core = original[y:b, x:r] < 170
        support = (signal[y:b, x:r] >= 30) & core
        if int(support.sum()) < max(2, round(float(core.sum()) * 0.12)):
            missing.append(i)
    return missing
