"""Stage and verify a print reader with a CPU-only runtime, independent of pre-existing OCR weights."""

import argparse
import shutil
from pathlib import Path
from field_audit.print_only import PARTS, validate, verify
from .sources import FONTS_SHA, checked, digest, dump, read_json

HERE = Path(__file__).resolve().parent
REFINED = {"print_" + k: k for k in ("keep", "flat", "paper", "style", "varied")}
PUNCTUATION = {"print_marks6": "marks6", "print_marks12": "marks12"}
AVERAGES = {"print_mean": "mean", "print_anchor": "anchor"}
PRINT_READERS = {
    "print_kd": "self_ema",
    "print_plain": None,
    **{name: "self_ema" for name in (*REFINED, *AVERAGES, *PUNCTUATION)},
}


def parent_info(folder, parts):
    if folder.name not in (*REFINED, "print_kd"):
        raise ValueError("Combination requires a shared self-distilled base")
    parent = check_run(folder)
    return dict(
        recipe=digest(folder / "training.json"),
        checkpoint=parent["checkpoint"],
        steps=parent["steps"],
        body=parent["models"]["line_body.onnx"],
        parts=parts,
    )


def sources():
    return dict(
        fonts=FONTS_SHA,
        **{k: read_json(HERE / (k + ".lock.json"))["sha256"] for k in ("paper", "geometry", "press")},
    )


def check_run(folder):
    data = validate(folder, sources(), PRINT_READERS[folder.name])
    if folder.name in AVERAGES:
        if data["average"]["rule"] != AVERAGES[folder.name]:
            raise ValueError("Wrong print combination")
        for key, child in data["average"]["members"].items():
            if child != parent_info(folder.parent / key, child["parts"]):
                raise ValueError("Changed parent in weight average")
        return data
    if data.get("average"):
        raise ValueError("Unexpected average for a trained network")
    branches = {**REFINED, **PUNCTUATION}
    refined = folder.name in branches
    if folder.name in PUNCTUATION:
        slots = {"print_marks6": 6, "print_marks12": 12}[folder.name]
        if data["punctuation"] != dict(
            input=read_json(HERE / "jp_marks.lock.json")["sha256"],
            slots=slots,
            eligible=30666,
            draws=slots * 20000,
            distinct=61332,
        ):
            raise ValueError("Wrong matched-punctuation lineage")
    elif data.get("punctuation"):
        raise ValueError("Unexpected mark input")
    ext = data.get("continuation")
    if bool(ext) != refined:
        raise ValueError("Unexpected additional training")
    if refined:
        base = folder.parent / "print_kd"
        first = check_run(base)
        if (
            ext["recipe"] != digest(base / "training.json")
            or ext["checkpoint"] != first["checkpoint"]
            or ext["base_steps"] != first["steps"]
            or ext["eligible"] != 91970
            or ext["changed"]
            != {"style": 91970, "varied": 45985, "marks6": 91970, "marks12": 91970}.get(ext["arm"], 0)
            or ext["styles"] != read_json(HERE / "newstyles.lock.json")["sha256"]
            or ext["arm"] != branches[folder.name]
            or min(ext["paired_slots"]) <= 0
            or ext["additional"] != read_json(HERE / "newprint.lock.json")["sha256"]
        ):
            raise ValueError("Unexpected alternate print lineage")
    checked(folder / "ema.pt", data["checkpoint"])
    geom = folder.parent / "geometry"
    index = read_json(checked(geom / "index.json", data["geometry"]))
    if (
        data["models"]["chars.txt"] != index["alphabet"]
        or data["input"]["normal"] != 196608
        or data["input"]["primary"] != 189004
        or data["input"]["single"] != 16384
        or data["input"]["secondary"] != 191015
        or data["steps"] != (20000 if refined else 48000)
        or data["seed"] != 70817291
        or data["lr"] != (0.00028 if refined else 0.00145)
        or tuple(data[k] for k in ("batch", "hard", "clean", "singles", "blank")) != (48, 33, 11, 2, 2)
    ):
        raise ValueError("Unmatched print training")
    return data


def release(folder, out):
    data = check_run(folder)
    out.mkdir(parents=True, exist_ok=False)
    lock = out.parent / "print_only.lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    for name in (*PARTS, "training.json"):
        shutil.copyfile(folder / name, out / name)
    dump(
        lock,
        dict(
            files=data["models"],
            teacher=data["teacher"],
            recipe=digest(folder / "training.json"),
            sources=sources(),
            continuation=data.get("continuation"),
            **({"punctuation": data["punctuation"]} if "punctuation" in data else {}),
            **({"average": data["average"]} if "average" in data else {}),
        ),
    )
    print("Verified", verify(out, lock)["files"]["line_body.onnx"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    release(**vars(p.parse_args()))
