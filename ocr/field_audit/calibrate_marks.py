"""Set a conservative upper-tail cutoff on a separate, in-vocabulary calibration set."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .corpus import SEEDS, template
from .image import CHARS, MODEL
from .observe import KINDS, rule_mask
from .provenance import digest
from .shape_guard import ShapeGuard
from .vision import prepare


def samples(root, model):
    """Use only the original calibration split that is pinned for the main reader."""
    data = root / "calibrate"
    pin = json.loads((MODEL / "risk_commercial_int8.json").read_text(encoding="utf8"))["partitions"][
        "calibrate"
    ]
    for key in ("truth", "manifest"):
        if digest(data / (key + ".json")) != pin[key + "_sha256"]:
            raise ValueError("This is not the registered calibration set")
    labels = json.loads((data / "truth.json").read_text(encoding="utf8"))
    docs = json.loads((data / "manifest.json").read_text(encoding="utf8"))["documents"]
    for i, doc in enumerate(docs):
        gt = labels[doc["id"]]
        path = data / doc["file"]
        if (
            not doc["id"].startswith("calibrate-")
            or gt["template"] != template("calibrate", i // 2)["name"]
            or digest(path) != doc["sha256"]
        ):
            raise ValueError("Unexpected document series")
        page = doc["pages"][0]
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        dark = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 200
        jobs = []
        for field in page["fields"]:
            ref = gt["fields"][field["id"]]
            if field["kind"] not in KINDS or not ref["text"] or ref["control"]:
                continue
            if set(ref["text"]) - set(CHARS[:-1]):
                raise ValueError("Expected in-alphabet symbols only")
            x, y, r, b = field["box"]
            meta, ink, _ = prepare(image[y:b, x:r], page["rotation"], rule_mask(dark, field["box"]))
            if meta["ink_pixels"] and meta["band_height"] >= 4:
                jobs.append((ink, field["box"], page["rotation"], meta["binary"]))
        yield from model.run(jobs)


def fit(root, directory, tail):
    if not 0 < tail < 0.1:
        raise ValueError("Expected a small upper-tail fraction")
    cv2.setNumThreads(1)
    model = ShapeGuard(directory, threads=2, calibration=True)
    values = {"binary": [], "other": []}
    for info in samples(root, model):
        values[info["group"]].append(info["score"])
    if min(map(len, values.values())) < 1000:
        raise ValueError("Insufficient samples")
    thresholds = {}
    for group, x in values.items():
        # The alarm requires a strong score even if no known example triggered it.
        t = float(np.quantile(x, 1 - tail, method="higher"))
        thresholds[group] = max(0.20, t)
        print(
            group,
            len(x),
            thresholds[group],
            sum(y >= thresholds[group] for y in x),
            np.quantile(x, [0.95, 0.99, 0.995, 0.9975, 0.999]).round(6),
            flush=True,
        )
    source = directory / "marks.json"
    meta = json.loads(source.read_text(encoding="utf8"))
    meta["calibration"] = dict(
        split="calibrate",
        seed=SEEDS["calibrate"],
        manifest_sha256=digest(root / "calibrate" / "manifest.json"),
        truth_sha256=digest(root / "calibrate" / "truth.json"),
        counts={k: len(v) for k, v in values.items()},
        tail=tail,
        minimum=0.20,
        thresholds=thresholds,
    )
    source.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tail", type=float, default=0.005)
    fit(**vars(parser.parse_args()))
