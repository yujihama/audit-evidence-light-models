"""Package a fitted reader for both CPU profiles. A partial package cannot be deployed."""

import argparse
import shutil
from pathlib import Path

from field_audit.bundle import SHARED_FILES, STUDENT_FILES, check_student
from field_audit.illumination import VERSION
from field_audit.image import MODEL
from field_audit.pair_check import EXTENDED, LABELS, groups
from field_audit.provenance import PROFILES

from .sources import RISK_SHA, checked, digest, dump, read_json

HERE = Path(__file__).resolve().parent
MARK_PARENT = "5dd6946d8ffcf848d59ec7db80f74e7dd0f5181ec0c8eba9c58ba021c03074f0"
REVIEW = {"pairs": {"0O": 0.80, "1I": 0.55, ",.": 0.50}, "shapes": {"binary": 0.5, "other": 0.14}}
EXTENDED_REVIEW = {
    "pairs": {
        "0O": 0.95,
        "1I": 0.80,
        ",.": 0.90,
        "+-": 0.50,
        "23456789": 0.15,
        "ABCDEFGHJKLMNPQRSTUVWXYZ": 0.25,
        "-+/:": 0.20,
        "0123456789": 0.10,
    },
    "shapes": {"binary": 0.45, "other": 0.125},
    "disputed_account": 0.80,
    "confirmation": {
        "reprint_limit": 0.005,
        "min_binary_rows": 8,
        "id": {
            "binary": 0.125,
            "other": 0.075,
            "conflict": 0.05,
            "reject": 0.02,
            "min_peak": 0.85,
            "terminal_review": ",.:",
        },
    },
}


def policies(marks, pairs, review):
    alphabet = pairs["alphabet"]
    if (
        alphabet not in (LABELS, EXTENDED)
        or set(review["pairs"]) != {g for k in ("id", "amount", "account") for g in groups(k, alphabet)}
        or set(review["shapes"]) != {"binary", "other"}
        or not all(0 < x < 1 for x in review["pairs"].values())
        or not all(0 < v <= marks["calibration"]["thresholds"][k] for k, v in review["shapes"].items())
    ):
        raise ValueError("Invalid development thresholds")
    return dict(
        confirmation=review.get("confirmation"),
        shapes=dict(
            view=VERSION,
            model=marks["sha256"],
            thresholds=marks["calibration"]["thresholds"],
            review=review["shapes"],
        ),
        pairs=dict(
            model=pairs["sha256"],
            alphabet=alphabet,
            thresholds=review["pairs"],
            disputed_account=review.get("disputed_account", 0),
        ),
    )


def assemble(reader, detector, verifier, inputs, out, *, development=None):
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    cache = read_json(HERE / "cache.lock.json")["paper"]
    metadata = read_json(reader / "train.json")
    micro = metadata.get("microprint")
    if micro is not None:
        data_pin = read_json(HERE / "microprint.lock.json")["sha256"]
        if (
            micro["input"] != data_pin
            or micro["dose"] not in (8, 16)
            or micro["draws"] != metadata["steps"] * micro["dose"]
            or micro["distinct"] != min(131072, micro["draws"])
        ):
            raise ValueError("Wrong fine-print training lineage")
    pairs = read_json(verifier / "pairs.json")
    marks = read_json(detector / "marks.json")
    extended = pairs["alphabet"] == EXTENDED
    review = EXTENDED_REVIEW if extended else REVIEW
    pin = read_json(HERE / ("extended.lock.json" if extended else "pairs.lock.json"))["sha256"]
    if read_json(checked(inputs / "input.json", pin)) != pairs["inputs"]:
        raise ValueError("Wrong glyph training lineage")
    if (
        marks["parent_checkpoint"] != MARK_PARENT
        or marks["paper"] != paper
        or pairs["inputs"]["paper"] != paper
    ):
        raise ValueError("Wrong symbol training lineage")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    for base, name, metadata in (
        (reader, "field", "train"),
        (verifier, "pairs", "pairs"),
        (detector, "marks", "marks"),
    ):
        m = metadata + ".json"
        binary = name + ".onnx"
        shutil.copyfile(checked(base / binary, read_json(base / m)["sha256"]), out / binary)
        shutil.copyfile(base / m, out / m)
    partitions = None
    for profile in PROFILES if development is None else (development,):
        name = f"risk_{profile}.json"
        config = read_json(reader / name)
        if config["preprocessing"] != VERSION or config["visual_sha256"] != digest(out / "field.onnx"):
            raise ValueError("Rerun the calibration for the selected reader")
        if partitions and partitions != config["partitions"]:
            raise ValueError("Mismatched calibration splits")
        partitions = config["partitions"]
        config.update(policies(marks, pairs, review))
        dump(out / name, config)
    if development is not None:
        return
    lock = out.parent / "distilled.lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    spec = dict(
        student={name: digest(out / name) for name in sorted(STUDENT_FILES)},
        shared={name: digest(MODEL / name) for name in sorted(SHARED_FILES)},
        originals=RISK_SHA,
        microprint=micro,
        cache=cache,
        paper=paper,
        pair_inputs=pairs["inputs"]["sha256"],
        mark_parent=MARK_PARENT,
        partitions=partitions,
        review=review,
    )
    dump(lock, spec)
    check_student(out, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reader", "detector", "verifier", "inputs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--development", choices=PROFILES, help="Single-profile local trial without a lock")
    assemble(**vars(parser.parse_args()))
