"""Count both unfamiliar marks missed and known controls flagged. Development fixtures only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from field_audit.illumination import compensate
from field_audit.image import MODEL
from field_audit.observe import rule_mask
from field_audit.shape_guard import ShapeGuard
from field_audit.vision import prepare

from .sources import digest, dump, pixels, read_json


def cases(folder, corrected):
    if folder.name not in ("drill", "shapedev", "punctdev", "formatdev", "tune"):
        raise ValueError("Expected development data")
    truth = read_json(folder / "truth.json")
    for doc in read_json(folder / "manifest.json")["documents"]:
        image = pixels(folder, doc)
        raw = image < 200
        page = doc["pages"][0]
        t = truth[doc["id"]]
        rotation = page["rotation"]
        jobs = []
        keys = []
        for field in page["fields"]:
            gt = t["fields"][field["id"]]
            group = gt["control"] or "other"
            if not gt["text"] or (folder.name in ("shapedev", "punctdev") and group == "other"):
                continue
            x, y, r, b = field["box"]
            crop = image[y:b, x:r]
            mask = rule_mask(raw, field["box"])
            meta, ink, _ = prepare(crop, rotation, mask)
            if corrected:
                ink = compensate(crop, rotation, mask, meta, ink)
            jobs.append((ink, field["box"], rotation, meta["binary"]))
            keys.append((doc["id"], field["id"], t["version"], group))
        yield keys, jobs


def test(folder, directory, out, corrected):
    guard = ShapeGuard(directory, threads=2)
    counts = defaultdict(Counter)
    rows = []
    for keys, batch in cases(folder, corrected):
        for key, check in zip(keys, guard.run(batch), strict=True):
            c = counts[key[2]]
            c[key[3]] += 1
            c["alarm_" + key[3]] += int(check["score"] >= check["threshold"])
            rows.append([*key, check])
    dump(
        out,
        dict(
            model=guard.sha256,
            source=digest(folder / "manifest.json"),
            counts=counts,
            corrected=corrected,
            rows=rows,
        ),
    )
    print(
        out.stem,
        " ".join(
            k + " " + ",".join(f"{v['alarm_' + t]}/{v[t]}" for t in ("unknown", "known", "other") if v[t])
            for k, v in counts.items()
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--corrected", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    test(a.folder, a.model, a.out, a.corrected)
