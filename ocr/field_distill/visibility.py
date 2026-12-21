"""Training-only visibility labels. Never expose reference data to inference."""

import numpy as np

from .sources import checked


def blocked(folder, docs, truth, *, check_fax=True):
    """Train on visible letters only. Unknown and occluded controls can only penalize a candidate."""
    import cv2
    from .degrade import lost_glyphs

    records = {d["id"]: d for d in docs}

    def gray(key):
        d = records[key]
        pixels = np.frombuffer(checked(folder / d["file"], d["sha256"]).read_bytes(), np.uint8)
        return cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)

    rejected = set()
    for uid, row in truth.items():
        for key, entry in row["fields"].items():
            if entry.get("control") in ("obscured", "unknown") or key in row.get("rejected", []):
                rejected.add((uid, key))
        if check_fax and uid.endswith("-fax"):
            original = gray(uid.removesuffix("-fax") + "-clean")
            ink = 255 - gray(uid)
            for key, entry in row["fields"].items():
                if lost_glyphs(original, ink, entry["glyphs"]):
                    rejected.add((uid, key))
    return rejected
