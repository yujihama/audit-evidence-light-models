"""Make a reading view with slowly varying paper brightness removed. Not a blank detector."""

import cv2
import numpy as np

KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 11))
VERSION = "paper-light-v1"


def compensate(image, rotation, border_mask, meta, ink):
    """Return a view for the reader only. Evidence, missing ink, stamp and blank tests use original pixels."""
    if meta["blank"] or meta["binary"] or meta["stamp"] or not meta["ink_pixels"]:
        return ink
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if rotation:
        gray = np.ascontiguousarray(np.rot90(gray, rotation // 90))
        if border_mask is not None:
            border_mask = np.rot90(border_mask, rotation // 90)
    if min(gray.shape) < 14 or np.median(gray) < 105:
        return ink
    # Suppress the printed strokes to estimate illumination. Check slow changes only,
    # so white paper and printed grid lines cannot trigger correction by themselves.
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, KERNEL)
    coarse = cv2.resize(bg, (10, 3), interpolation=cv2.INTER_AREA)
    if int(coarse.max()) - int(coarse.min()) < 18 and not (meta["edge"] and int(coarse.max()) < 249):
        return ink
    diff = cv2.subtract(bg, gray)
    clean = cv2.divide(diff, np.maximum(bg, 96), scale=255.0)
    if border_mask is not None:
        clean[border_mask] = 0
    # Retain any physical line masking already applied to the field boundaries.
    for a, b in ((clean, ink), (clean.T, ink.T)):
        edge = min(5, len(a) // 6)
        for aa, bb in [(a[:edge], b[:edge]), (a[-edge:], b[-edge:])]:
            aa[~bb.any(1)] = 0
        # A shaded grid can be missed by an absolute page threshold. Only
        # remove a near-continuous boundary band with a clear gap after it.
        for band in (a, a[::-1]):
            if (band[:3].max(axis=0) >= 20).mean() > 0.72 and (band[4:6] >= 24).mean() < 0.08:
                band[:4] = 0
    peak = float(clean.max())
    if peak < 40:
        return ink
    floor = min(16, int(peak * 0.09))
    return cv2.convertScaleAbs(cv2.subtract(clean, floor), alpha=255.0 / max(peak - floor, 62.0))
