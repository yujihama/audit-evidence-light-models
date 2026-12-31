"""Image-only inputs for the numeric / uppercase field reader. No OCR text here."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "field_clean"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-,./+():%□"
HEIGHT, WIDTH, STRIDE = 32, 288, 2


def normalize(ink, height=21, shift=0, pad=8):
    """Map nonzero foreground to a bounded strip. Return inverse coordinate data too."""
    ih, iw = ink.shape
    x, y, w, h = cv2.boundingRect((ink > 58).astype(np.uint8))
    out = np.zeros((HEIGHT, WIDTH), np.uint8)
    if h == 0 or w == 0:
        return out, (0.0, 0.0, 1.0, 1.0)
    # Keep antialiased edges and the descender of a comma.
    x0, y0 = max(0, x - 1), max(0, y - 1)
    x1, y1 = min(iw, x + w + 1), min(ih, y + h + 1)
    nw = max(2, min(WIDTH - 2 * pad, round((x1 - x0) * height / h)))
    nh = min(HEIGHT - 2, round((y1 - y0) * height / h))
    top = min(HEIGHT - nh, max(0, (HEIGHT - nh) // 2 + shift))
    out[top : top + nh, pad : pad + nw] = cv2.resize(
        ink[y0:y1, x0:x1], (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    sx, sy = nw / (x1 - x0), nh / (y1 - y0)
    return out, (pad - x0 * sx, top - y0 * sy, sx, sy)
