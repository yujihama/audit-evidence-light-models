"""Allow only the commercial readers and the independently trained audit grid."""

import hashlib
import json
import os
from pathlib import Path

from .image import ROOT

PROFILES = ("commercial", "commercial_int8")
GRID = "models/field_clean/grid.onnx"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_models(profile, table):
    if profile not in PROFILES:
        raise ValueError("Only the two commercial profiles can supply audit evidence")
    main, second = (
        ("g4_clean_qat_int8_full", "comp_clean_int8")
        if profile == "commercial_int8"
        else ("g4_clean_qat_int8", "comp_clean")
    )
    models = dict(
        det="models/d4_clean/det.onnx",
        check="models/c2_clean/check.onnx",
        main=f"models/{main}/line_body.onnx",
        second=f"models/{second}/line_body.onnx",
        code="models/code_clean/line_body.onnx",
        rescore="models/rescore_clean/rescore.onnx",
        glyph="models/glyph_verifier.onnx",
    )
    if table:
        models["table"] = GRID
    return models


def check_profile(profile):
    import domain

    files = expected_models(profile, False)
    cfg = domain.load(profile)
    rm = cfg["read"]["models"]
    if os.environ.get("OCR_SMART_SKIP"):
        raise ValueError("Unset OCR_SMART_SKIP for the calibrated profiles")
    if (
        cfg["name"] != profile
        or cfg["read"]["fixes"]
        or cfg["read"].get("kana_words")
        or cfg["detect"]["model"] != files["det"]
        or cfg["check"]["model"] != files["check"]
        or any(rm.get(k) != f for k, f in files.items() if k not in ("det", "check"))
        or rm.get("ctc_temp") != 1.0
        or rm.get("rescore_alpha") != 0.1
    ):
        raise ValueError("Unexpected profile configuration or OCR_FULL_INT8 override")
    return cfg


def optional_heads(profile):
    """Pin optional sparse head deltas and the glyph verifier's reference shapes."""
    files = expected_models(profile, False)
    paths = [Path(files[k]).with_name("line_head_delta.json") for k in ("main", "second", "code")]
    paths.append(Path("models/glyph_shapes.bin"))
    return {p.as_posix(): digest(ROOT / p) for p in paths if (ROOT / p).is_file()}


def fingerprint(profile, table):
    """Include sparse heads and alphabets. A matching ONNX name alone is insufficient."""
    cfg = check_profile(profile)
    files = expected_models(profile, table)
    paths = list(files.values())
    for k in ("main", "second", "code", "rescore"):
        folder = files[k].rsplit("/", 1)[0]
        paths.append(folder + "/chars.txt")
        if k != "rescore":
            paths.append(folder + "/line_head.npz")
    encoded = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()
    return dict(
        profile=profile,
        table=table,
        seal=False,
        config=hashlib.sha256(encoded).hexdigest(),
        files={f: digest(ROOT / f) for f in paths},
    )


def check_engine(result, profile, table, seal=False):
    if "error" in result:
        raise RuntimeError(result["error"])
    if result.get("profile") != profile or seal:
        raise ValueError("Unexpected profile or seal preprocessing")
    skipped = (
        not result["lines"]
        and not result["tables"]
        and result.get("table_info", {}).get("skipped") == "no_detections"
    )
    if result["models_used"] != expected_models(profile, table and not skipped):
        raise ValueError("Missing or unexpected OCR model")
