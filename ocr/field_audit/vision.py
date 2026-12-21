"""Bounded CPU inference on original pixels, including independent image-only counts."""

import hashlib
import math

import cv2
import numpy as np
import onnxruntime as ort

from .image import CHARS, HEIGHT, MODEL, STRIDE, WIDTH, normalize
from .illumination import VERSION
from .stroke import StrokeReader


def prepare(image, rotation, border_mask=None):
    """Keep border masks and ink evidence separate. Never certify a blank from cleaned pixels alone."""
    if rotation:
        image = np.ascontiguousarray(np.rot90(image, rotation // 90))
        if border_mask is not None:
            border_mask = np.rot90(border_mask, rotation // 90)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    bg = float(np.median(gray))
    contrast = cv2.absdiff(gray, np.full_like(gray, int(bg)))
    dark = contrast > 38
    # Rule removal is restricted to near-complete strokes on the physical cell boundary.
    rows = np.flatnonzero(dark.mean(1) > 0.83)
    cols = np.flatnonzero(dark.mean(0) > 0.83)
    rows = rows[(rows < h * 0.12) | (rows >= h * 0.88)]
    cols = cols[(cols < w * 0.055) | (cols >= w * 0.945)]
    ink = contrast.copy()
    ink[rows] = 0
    ink[:, cols] = 0
    # Broken fax rules may span just a handful of pixels in one cell. Only mask
    # boundary pixels supported by the original page outside this field.
    border_pixels = 0
    if border_mask is not None:
        border_pixels = int(np.count_nonzero((ink > 15) & border_mask))
        ink[border_mask] = 0
    stamps = False
    if image.ndim == 3:
        b, g, r = cv2.split(image)
        red = (cv2.subtract(r, g) > 48) & (cv2.subtract(r, b) > 48)
        stamps = bool(red.sum() >= 8)
        if stamps:
            ink[red] = 0
    peak = float(ink.max())
    # A dot, sign or faint residual is not sufficient evidence of a blank.
    # For blank certification, a boundary stripe needs support beyond this
    # field. An isolated long dash must not disappear with the table rules.
    unexplained_rule = bool(
        peak <= 10
        and (rows.size or cols.size)
        and (border_mask is None or not border_mask[rows].all() or not border_mask[:, cols].all())
    )
    blank = (
        peak <= 10
        and not stamps
        and not border_pixels
        and not unexplained_rule
        and 174 <= bg
        and len(rows) < h * 0.15
        and len(cols) < w * 0.12
    )
    mask = (ink > max(15.0, peak * 0.23)).astype(np.uint8)
    x, y, bw, bh = cv2.boundingRect(mask)
    crop = ink[y : y + bh, x : x + bw]
    effective_rows = 1 + int((np.abs(np.diff(crop.astype(np.int16), axis=0)) > 10).any(1).sum()) if bh else 0
    binary = bool(bh and ((crop > 8) & (crop < 247)).mean() < 0.008)
    if peak:
        ink = cv2.convertScaleAbs(ink, alpha=255.0 / max(peak, 62.0))
    # Stamp-stripped and as-scanned intensity, including the original antialiasing.
    meta = dict(
        blank=bool(blank),
        ink_pixels=int(mask.sum()),
        raw_pixels=int(dark.sum()),
        stamp=stamps,
        border_pixels=border_pixels,
        unexplained_rule=unexplained_rule,
        contrast=round(peak, 1),
        ink_box=[x, y, bw, bh],
        edge=bool(bw and (x <= 1 or x + bw >= w - 1 or y <= 1 or y + bh >= h - 1)),
        low_contrast=peak < 60,
        band_height=bh,
        effective_rows=effective_rows,
        binary=binary,
        shape=[h, w],
        sha256=hashlib.sha256(image.tobytes()).hexdigest(),
    )
    return meta, ink, mask


def make_strip(ink, mode):
    if mode == "interior":
        # Only an alternate view: tiny boundary islands can be a digit or a sign.
        # Keep the full, untrimmed reading and the original ink as evidence.
        ink = ink.copy()
        for a in (ink, ink.T):
            for v in (a, a[::-1]):
                k = min(5, len(v) // 9)
                for end in range(1, k + 1):
                    if not (v[end : end + 3] > 38).any():
                        v[:end] = 0
                        break
    if mode == "binary":
        # Otsu version, original resolution, larger text height.
        _, ink = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return normalize(ink, height=24, pad=9)
    if mode == "padded":
        return normalize(ink, height=18, shift=-1, pad=13)
    return normalize(ink)


def project(ux, uy, box, rotation):
    x, y, r, b = box
    if rotation == 90:
        return [round(r - uy, 2), round(y + ux, 2)]
    if rotation == 180:
        return [round(r - ux, 2), round(b - uy, 2)]
    if rotation == 270:
        return [round(x + uy, 2), round(b - ux, 2)]
    return [round(x + ux, 2), round(y + uy, 2)]


def decode(logits, density, reject, transform, box, rotation, mode):
    ids = logits.argmax(1)
    logits = logits - logits.max(1, keepdims=True)
    likelihood = np.exp(logits)
    prob = 1.0 / likelihood.sum(1)
    ox, oy, sx, sy = transform
    token_starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    peaks = []
    for start, end in zip(token_starts, [*token_starts[1:], len(ids)]):
        if not ids[start]:
            continue
        i = start + int(prob[start:end].argmax())
        # Preserve the strongest non-blank rival as diagnostic evidence.
        best = int(ids[i])
        alt = 1 + int(np.argpartition(logits[i, 1:], -2)[-2])
        peaks.append(
            dict(
                ch=CHARS[best - 1],
                p=round(float(prob[i]), 7),
                gap=round(float(-logits[i, alt]), 5),
                alt=CHARS[alt - 1],
                xy=project(((i + 0.5) * STRIDE - ox) / sx, (HEIGHT / 2 - oy) / sy, box, rotation),
            )
        )
    text = "".join(p["ch"] for p in peaks)
    # Aggregation is independent of the CTC path. Never use len(text) to estimate count.
    mass = float(density.sum())
    centers = np.flatnonzero(
        (density > 0.20) & (density > np.r_[0.0, density[:-1]]) & (density >= np.r_[density[1:], 0.0])
    )
    return dict(
        mode=mode,
        text=text,
        peaks=peaks,
        count=round(mass, 4),
        reject=round(1.0 / (1.0 + math.exp(-float(np.clip(reject, -60.0, 60.0)))), 7),
        centers=[
            project(((int(i) + 0.5) * STRIDE - ox) / sx, (HEIGHT / 2 - oy) / sy, box, rotation) for i in centers
        ],
        min_conf=min((p["p"] for p in peaks), default=0.0),
        gap=min((p["gap"] for p in peaks), default=0.0),
    )


class FieldReader:
    def __init__(
        self, path=MODEL / "field.onnx", threads=1, *, probes=True, recheck=False, lighting=False, guards=None
    ):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.preprocessing = VERSION if lighting else None
        probe_dir = MODEL if lighting else path.parent
        probe = probe_dir / "stroke.onnx"
        self.stroke = StrokeReader(probe) if probes and probe.is_file() else None
        self.stroke_sha256 = self.stroke.sha256 if self.stroke else None
        phase = probe_dir / "phase.onnx"
        self.phase = StrokeReader(phase) if probes and phase.is_file() else None
        self.phase_sha256 = self.phase.sha256 if self.phase else None
        self.verifier = self.shape_guard = self.pair_guard = None
        self.shape_corrected = False
        if guards and (not lighting or not recheck):
            raise ValueError("Review models require the calibrated lighting and independent inspection")
        if recheck:
            from .recheck import load_recheck
            from .shape_guard import ShapeGuard

            self.verifier = load_recheck(threads=threads)
            self.shape_guard = ShapeGuard(path.parent if guards else MODEL, threads=threads)
            if guards:
                from .pair_check import PairCheck

                self.pair_guard = PairCheck(path.parent, threads=threads)
                self.shape_corrected = True
                if (
                    self.pair_guard.sha256 != guards["pairs"]["model"]
                    or self.pair_guard.alphabet != guards["pairs"].get("alphabet", "0O1I,.")
                    or self.shape_guard.sha256 != guards["shapes"]["model"]
                    or self.shape_guard.cutoffs != guards["shapes"]["thresholds"]
                    or guards["shapes"]["view"] != self.preprocessing
                ):
                    raise ValueError("Unexpected review model or view")
            if self.verifier.sha256 == self.sha256:
                raise ValueError("Cannot verify using the same field reader")

    def run(self, jobs):
        results = []
        for i in range(0, len(jobs), 48):
            batch = jobs[i : i + 48]
            inputs, transforms = zip(*(make_strip(ink, mode) for ink, _, _, mode in batch))
            arr = np.asarray(inputs, np.float32).reshape(-1, 1, HEIGHT, WIDTH) / 255.0
            logits, density, reject = self.session.run(None, {"ink": arr})
            if not all(np.isfinite(v).all() for v in (logits, density, reject)):
                raise ValueError("Nonfinite field inference")
            results.extend(
                decode(lg, dn, r, tf, box, rot, mode)
                for (lg, dn, r, tf, (_, box, rot, mode)) in zip(logits, density, reject, transforms, batch)
            )
        return results
