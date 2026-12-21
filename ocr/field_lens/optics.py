"""Look up a particular glyph in the original scan, with neighboring glyphs for scale."""

import cv2
import numpy as np

from field_audit.illumination import compensate
from field_audit.observe import rule_mask
from field_audit.pair_check import relative_x
from field_audit.vision import prepare

PAIRS = ("0O", "1I", ",.", "8B")
LABELS = "".join(PAIRS)
ABSTAIN = len(LABELS)
H, W = 40, 96
SCALES = (26, 30, 33)


def tile(ink, band, x, height, vertical=0):
    """Keep the aspect ratio. The same vertical transform applies to punctuation and its baseline."""
    _, y, _, h = band
    if h <= 0 or not 0 <= x < ink.shape[1]:
        raise ValueError("Patch outside the printed line")
    scale = height / h
    dx = W * 0.5 - x * scale + (scale - 1) / 2
    dy = H * 0.5 - (y + h / 2) * scale + (scale - 1) / 2 + vertical
    return cv2.warpAffine(ink, np.float32([[scale, 0, dx], [0, scale, dy]]), (W, H), flags=cv2.INTER_LINEAR)


def eligible(field):
    if (
        field.get("error")
        or field["status"] != "要確認"
        or field.get("auto_value") is not None
        or field.get("coverage_verified")
        or field.get("image", {}).get("stamp")
    ):
        return ()
    return {"id": PAIRS[:2] + PAIRS[3:], "amount": (PAIRS[2],)}.get(field["kind"], ())


def targets(image, fields):
    """Restrict changes to positions in the actual top reading with two matching-length scans."""
    dark = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image) < 200
    for i, field in enumerate(fields):
        groups = eligible(field)
        text = field.get("candidate", "")
        if not groups or not text or "□" in text or len(text) > 24:
            continue
        slots = [(j, g) for j, c in enumerate(text) for g in groups if c in g]
        if not slots:
            continue
        # Both readers must locate the slot. Other positions may not be synthesized.
        matches = [
            r for r in field["readings"] if len(r["text"]) == len(text) and len(r["peaks"]) == len(text)
        ]
        if any("□" in r["text"] for r in field["readings"]):
            continue
        if not any(r["text"] == text for r in matches) or {r.get("reader", 0) for r in matches} != {0, 1}:
            continue
        box = field["box"]
        rot = field["rotation"]
        left, top, right, bottom = box
        crop = image[top:bottom, left:right]
        edge = rule_mask(dark, box)
        meta, ink, _ = prepare(crop, rot, edge)
        if meta["sha256"] != field["image"]["sha256"]:
            raise ValueError("Wrong review crop")
        ink = compensate(crop, rot, edge, meta, ink)
        band = cv2.boundingRect((ink > 58).astype(np.uint8))
        if band[3] < 6:
            continue
        for pos, group in slots:
            pts = []
            for read in matches:
                xy = read["centers"][pos] if len(read["centers"]) == len(text) else read["peaks"][pos]["xy"]
                pts.append(relative_x(xy, box, rot))
            x = float(np.median(pts))
            if not 0 <= x < ink.shape[1] or max(pts) - min(pts) > 0.42 * band[3]:
                continue
            patches = [tile(ink, band, x, scale) for scale in SCALES]
            yield i, pos, group, x, patches


def disagreement(text, slots, cutoffs):
    """A single resolved disagreement at most. The source candidate is always retained."""
    if set(cutoffs) != set(PAIRS) or any(not 0.5 < q <= 1 for q in cutoffs.values()):
        raise ValueError("Missing lens policy")
    changes = []
    for item in slots:
        i, g, other = item["index"], item["group"], item["top"]
        if g not in PAIRS or not 0 <= i < len(text) or text[i] not in g:
            raise ValueError("Position does not agree with the source")
        if (
            other in g
            and len(other) == 1
            and other != text[i]
            and cutoffs[g] < 1
            and item["floor"] >= cutoffs[g]
            and item["unanimous"]
        ):
            changes.append((i, other))
    if len(changes) != 1:
        return text
    k, c = changes[0]
    return text[:k] + c + text[k + 1 :]
