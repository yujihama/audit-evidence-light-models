"""Load either the existing field reader or the separately calibrated, opt-in student."""

import json
from pathlib import Path

from .illumination import VERSION
from .image import CHARS, MODEL
from .provenance import PROFILES, digest
from .risk import Risk
from .vision import FieldReader

DISTILLED = MODEL.with_name("field_distilled")
LOCK = Path(__file__).with_name("distilled.lock.json")
STUDENT_FILES = {
    "field.onnx",
    "train.json",
    "marks.onnx",
    "marks.json",
    "pairs.onnx",
    "pairs.json",
    *(f"risk_{p}.json" for p in PROFILES),
}
SHARED_FILES = {
    "fonts.json",
    "train.json",
    "verify.json",
    "verify.onnx",
    "stroke.onnx",
    "phase.onnx",
    "grid.onnx",
    "marks.onnx",
    "marks.json",
    "scan.json",
    *(f"risk_{p}.json" for p in PROFILES),
}


def check_student(directory=DISTILLED, lock=LOCK):
    """Validate the complete deployed set, including shared probes and both policies, before use."""
    spec = json.loads(lock.read_text(encoding="utf-8"))
    if set(spec["student"]) != STUDENT_FILES or set(spec["shared"]) != SHARED_FILES:
        raise ValueError("Incomplete field reader lock")
    for base, hashes in ((directory, spec["student"]), (MODEL, spec["shared"])):
        if any(digest(base / file) != sha for file, sha in hashes.items()):
            raise ValueError("Changed field reader bundle")
    info = json.loads((directory / "train.json").read_text(encoding="utf-8"))
    marks = json.loads((directory / "marks.json").read_text(encoding="utf-8"))
    pairs = json.loads((directory / "pairs.json").read_text(encoding="utf-8"))
    parent = json.loads((MODEL / "train.json").read_text(encoding="utf-8"))
    data = info["data"]
    if (
        info["alphabet"] != CHARS
        or info["fonts_sha256"] != spec["shared"]["fonts.json"]
        or info["sha256"] != spec["student"]["field.onnx"]
        or info["init_checkpoint_sha256"] != parent["checkpoint_sha256"]
        or not info.get("distillation")
        or info["distillation"]["teacher_checkpoint_sha256"] != parent["checkpoint_sha256"]
        or info["distillation"]["aligned"] <= 0
        or data["arm"] != "paper"
        or info.get("microprint") != spec.get("microprint")
        or data["paper"] != spec["paper"]
        or data["cache"] != spec["cache"]
        or data["risk"] != spec["originals"]
        or marks["sha256"] != spec["student"]["marks.onnx"]
        or marks["parent_onnx"] != spec["shared"]["marks.onnx"]
        or marks["parent_metadata"] != spec["shared"]["marks.json"]
        or marks["parent_checkpoint"] != spec["mark_parent"]
        or marks["paper"] != spec["paper"]
        or pairs["sha256"] != spec["student"]["pairs.onnx"]
        or pairs["inputs"]["paper"] != spec["paper"]
        or pairs["inputs"]["sha256"] != spec["pair_inputs"]
        or any(m["fonts_sha256"] != spec["shared"]["fonts.json"] for m in (pairs, marks, pairs["inputs"]))
    ):
        raise ValueError("Unregistered training lineage")
    from .scan import load_scan

    load_scan.cache_clear()
    scan, scan_hash = load_scan()
    for profile in PROFILES:
        risk = Risk.load(directory / f"risk_{profile}.json").config
        original = Risk.load(MODEL / f"risk_{profile}.json").config
        if (
            risk["preprocessing"] != VERSION
            or risk.get("confirmation") != spec["review"].get("confirmation")
            or risk["source"] != original["source"]
            or risk["optional_heads"] != original["optional_heads"]
            or risk["rescan"] != dict(model=scan_hash, threshold=scan["threshold"])
            or risk["pairs"]
            != dict(
                model=pairs["sha256"],
                alphabet=pairs["alphabet"],
                thresholds=spec["review"]["pairs"],
                disputed_account=spec["review"].get("disputed_account", 0),
            )
            or risk["shapes"]
            != dict(
                model=marks["sha256"],
                thresholds=marks["calibration"]["thresholds"],
                view=VERSION,
                review=spec["review"]["shapes"],
            )
            or risk["partitions"] != spec["partitions"]
            or any(risk["partitions"][s] != original["partitions"][s] for s in ("calibrate", "tune"))
            or risk["partitions"]["risk"]["manifest_sha256"] == data["risk"]["manifest.json"]
            or risk["partitions"]["risk"]["truth_sha256"] == data["risk"]["truth.json"]
            or risk["visual_sha256"] != info["sha256"]
            or risk["stroke_sha256"] != spec["shared"]["stroke.onnx"]
            or risk["phase_sha256"] != spec["shared"]["phase.onnx"]
        ):
            raise ValueError("Unregistered student calibration")
    return spec


def load_bundle(profile, source, heads, threads, recheck, distilled):
    if profile not in PROFILES:
        raise ValueError("Invalid field reader profile")
    if distilled:
        check_student()
    directory = DISTILLED if distilled else MODEL
    policy = directory / f"risk_{profile}.json"
    risk = Risk.load(policy)
    reader = FieldReader(
        directory / "field.onnx",
        threads,
        lighting=distilled,
        recheck=recheck or distilled,
        guards=risk.config if distilled else None,
    )
    if (
        source != risk.config["source"]
        or heads != risk.config["optional_heads"]
        or reader.sha256 != risk.config["visual_sha256"]
        or reader.preprocessing != risk.config.get("preprocessing")
        or reader.stroke_sha256 != risk.config["stroke_sha256"]
        or reader.phase_sha256 != risk.config["phase_sha256"]
    ):
        raise ValueError("OCR, preprocessing or verifier has changed since calibration")
    return reader, risk, policy
