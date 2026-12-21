"""Fit a visual candidate selector on a separate ledger. No text or page model acts as teacher."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from field_audit.crop_reader import Readers, compact, VERSION_FEATURES
from field_audit.bundle import LOCK
from field_audit.illumination import VERSION
from .sources import checked, digest, dump, read_json

MODELS = ("extended_read_q", "screen_q")
DEV = ("drill", "shapedev", "formatdev", "punctdev")
SEEDS = (1171, 3359, 7411)


def readers(root, threads, parts):
    dirnames = [root / "run" / k for k in MODELS]
    models = []
    for i, f in enumerate(dirnames):
        t = read_json(f / "train.json")
        if (
            t["data"]["risk"] != parts["originals"]
            or t["data"]["paper"] != parts["paper"]
            or bool(t.get("microprint")) != bool(i)
        ):
            raise ValueError("Unexpected training origin")
        models.append(checked(f / "field.onnx", t["sha256"]))
    return Readers(models, threads)


def collect(root, split, threads):
    if split not in ("risk", *DEV):
        raise ValueError("Only a fresh risk split and predefined development inputs are allowed")
    cv2.setNumThreads(1)
    folder = root / "fit" / split
    target = root / "cropfit"
    target.mkdir(exist_ok=True)
    parts = read_json(LOCK)
    reader = readers(root, threads, parts)
    manifest = folder / "manifest.json"
    truth = folder / "truth.json"
    if split == "risk":
        checked(manifest, parts["partitions"]["risk"]["manifest_sha256"])
        checked(truth, parts["partitions"]["risk"]["truth_sha256"])
    ref = read_json(manifest)
    out = target / (split + ".jsonl")
    partial = out.with_suffix(".part")
    if out.exists():
        raise FileExistsError(out)
    count = 0
    with partial.open("w", encoding="utf-8", newline="\n") as stream:
        for i, doc in enumerate(ref["documents"]):
            path = checked(folder / doc["file"], doc["sha256"])
            (page,) = doc["pages"]
            img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            result = reader.read(img, page)
            sample = {}
            for o in result:
                if "error" in o or o["id"] in sample:
                    raise ValueError("Invalid source crop")
                sample[o["id"]] = compact(o)
            stream.write(
                json.dumps(
                    dict(id=doc["id"], fields=sample),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            count += len(result)
            if not (i + 1) % 128:
                print(split, i + 1, count, flush=True)
    if split == "risk" and count != parts["partitions"]["risk"]["fields"]:
        raise ValueError("Unmatched field inventory")
    partial.replace(out)
    recipe = dict(
        split=split,
        fields=count,
        models=reader.fingerprints,
        features=VERSION_FEATURES,
        preprocess=VERSION,
        manifest=digest(manifest),
        truth=digest(truth),
        observations=digest(out),
    )
    dump(target / (split + ".json"), recipe)
    print("completed", split, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs="+", choices=("risk", *DEV))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    for job in args.jobs:
        collect(args.root, job, args.threads)
