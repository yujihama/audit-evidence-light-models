"""Optional second inspection for geometry conflicts, never a text generator.

The compact reader was trained independently. All retained output words must have
already been read by the first pass. It cannot fill a missing field or overrule
an unknown, an amount guard, a wide count interval or a failed risk test.
"""

import hashlib
import json

from .evidence import norm
from .image import CHARS, MODEL
from .vision import FieldReader

GEOMETRY = frozenset({"cross_field", "overlapping_sources", "grid_disagreement", "unexplained_ink"})


def load_recheck(threads=1):
    file = MODEL / "verify.onnx"
    meta = json.loads((MODEL / "verify.json").read_text(encoding="utf-8"))
    if (
        meta.get("alphabet") != CHARS
        or not meta.get("compact")
        or meta.get("parent") is not None
        or meta["fonts_sha256"] != hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest()
        or meta["sha256"] != hashlib.sha256(file.read_bytes()).hexdigest()
    ):
        raise ValueError("Secondary field model mismatch")
    return FieldReader(file, threads=threads, probes=False)


def propose(occurrence):
    """Check only uncertain geometry when eligibility could still be established."""
    return (
        occurrence["status"] == "要確認"
        and bool(occurrence["reasons"])
        and set(occurrence["reasons"]) <= GEOMETRY
        and bool(occurrence["source_text"])
        and bool(occurrence["candidate"])
        and occurrence.get("coverage_verified") is False
        and occurrence.get("acceptance_score") is not None
    )


def can_resolve(f, witness):
    text = f["candidate"]
    n = len(text)
    if (
        not propose(f)
        or not n
        or norm(text) != text
        or f["count_range"] != [n, n]
        or f["image"]["edge"]
        or f["image"]["stamp"]
        or f["image"]["low_contrast"]
        or f["source_unknown"]
        or f.get("orientation_mismatch")
    ):
        return False
    # A whole field has to agree, including punctuation and repeated digits.
    main = f["readings"]
    extra = witness["readings"]
    if not main or [r["mode"] for r in extra] != ["original", "padded"]:
        return False
    for reads in (main, extra):
        if any(
            r["text"] != text
            or not 0 <= r["reject"] < 0.1
            or not 0.80 <= r["min_conf"] <= 1
            or not abs(r["count"] - n) <= 0.49
            for r in reads
        ):
            return False
        if max(r["min_conf"] for r in reads) < 0.94:
            return False
    # Both models must explain the full ink range without relying on character
    # count alone. The masked rule band and the complete raw crop remain visible.
    if (
        not 0 <= witness["density_ratio"] <= 0.005
        or not 0 <= f["residual"].get("density_ratio", 1.0) <= 0.005
        or len(extra[0]["centers"]) != n
        or len(main[0]["centers"]) != n
        or not 0 <= f["residual"].get("outside_ratio", 1.0) <= 0.02
    ):
        return False
    if f["kind"] == "amount":
        if any(p["ch"] in ",.-+" and p["p"] < 0.98 for r in main + extra for p in r["peaks"]):
            return False
    # A disputed grid or a line that spans cells needs support beyond the two
    # full-crop readers. Use only complete readings of the same field.
    digits_and_letters = "".join(ch for ch in text if ch.isalnum())
    compared = [f["source_text"]]
    for source in ("grid_cells", "local_alternatives"):
        compared.extend(c["text"] for c in f.get(source, []))
    for c in f["candidates"]:
        compared.extend(alt["text"] for alt in c.get("alternatives", []))
    for alternative in map(norm, compared):
        if (
            alternative
            and alternative != text
            and "".join(ch for ch in alternative if ch.isalnum()) == digits_and_letters
        ):
            return False
    local = [
        c["text"] for c in f["candidates"] if c.get("reassigned") or c.get("src") == "tab" or not f["crossing"]
    ]
    local.extend(c["text"] for c in f.get("grid_cells", []))
    local.extend(c["text"] for c in f.get("local_alternatives", []))
    if text not in local and text != f["source_text"]:
        # When a region spans fields, a clean gutter observed on the raw strip
        # and multiple independent full-crop views can identify its true extent.
        if not witness["clear_gutter"] or len(main) < 2 or f["kind"] == "amount":
            return False
        if min(r["min_conf"] for r in main + extra) < 0.95:
            return False
    return True


def review(f):
    """Keep the unmodified first-pass value, evidence and previous hold reasons."""
    witness = f.get("verification")
    if not witness:
        return f
    if not can_resolve(f, witness):
        return dict(f, verified_by_second=False)
    return dict(
        f,
        verified_by_second=True,
        prior_status=f["status"],
        prior_reasons=f["reasons"],
        status="確定",
        reasons=[],
        auto_value=f["candidate"],
        coverage_verified=True,
        reread=True,
    )
