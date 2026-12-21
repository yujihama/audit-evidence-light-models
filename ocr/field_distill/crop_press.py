"""Matched re-scans of an independent training ledger for selecting visible strings."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from field_audit.bundle import LOCK
from field_audit.crop_reader import compact, VERSION_FEATURES
from field_audit.illumination import VERSION
from .crop_fit import readers
from .degrade import MODES, lost_glyphs, simulate
from .paper import load_bank
from .sources import checked, digest, dump, read_json

HERE = Path(__file__).resolve().parent
SEED = 81713295
COPIES = 2


def render(gray, ref, bank, k):
    i = k % len(MODES)
    record = bank[(k * 73 + 17) % len(bank)]
    hard = []
    missing = set()
    method = MODES[i]
    for paper in (None, record):
        image, signal = simulate(gray, method, SEED + k, paper)
        missing.update(
            key
            for key, g in ref.items()
            if len(g["text"]) != len(g["glyphs"]) or lost_glyphs(gray, signal, g["glyphs"])
        )
        hard.append(image)
    return hard, missing


def run(root, threads):
    cv2.setNumThreads(1)
    spec = read_json(LOCK)
    reader = readers(root, threads, spec)
    risk = spec["partitions"]["risk"]
    folder = root / "fit" / "risk"
    docs = read_json(checked(folder / "manifest.json", risk["manifest_sha256"]))["documents"]
    truth = read_json(checked(folder / "truth.json", risk["truth_sha256"]))
    docs = [d for d in docs if d["id"].endswith("-clean")]
    if len(docs) != 448:
        raise ValueError("Wrong training split")
    bank = load_bank(HERE / "material_bank", read_json(HERE / "paper.lock.json")["sha256"])
    target = root / "cropfit"
    target.mkdir(exist_ok=True)
    out = target / "rescans.jsonl"
    if out.exists():
        raise FileExistsError(out)
    count = skipped = 0
    with out.with_suffix(".part").open("w", encoding="utf-8", newline="\n") as f:
        for ix, d in enumerate(docs):
            path = checked(folder / d["file"], d["sha256"])
            gray = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            (page,) = d["pages"]
            ref = truth[d["id"]]["fields"]
            for j in range(COPIES):
                k = ix + j * len(docs)
                scans, missing = render(gray, ref, bank, k)
                skipped += len(missing)
                for arm, scan in zip(("flat", "paper"), scans, strict=True):
                    image = cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR)
                    obs = reader.read(image, page)
                    if {o["id"] for o in obs} != set(ref) or any("error" in o for o in obs):
                        raise ValueError("Missing declaration")
                    sample = {o["id"]: compact(o) for o in obs if o["id"] not in missing}
                    q = dict(
                        id=d["id"],
                        arm=arm,
                        index=k,
                        mode=MODES[k % len(MODES)],
                        image=hashlib.sha256(scan.tobytes()).hexdigest(),
                        skip=sorted(missing),
                        fields=sample,
                    )
                    f.write(json.dumps(q, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
                    count += len(sample)
            if (ix + 1) % 32 == 0:
                print(ix + 1, count, skipped, flush=True)
    if count // 2 + skipped != risk["fields"] * COPIES // 2:
        raise ValueError("Unequal paired input counts")
    out.with_suffix(".part").replace(out)
    meta = dict(
        models=reader.fingerprints,
        features=VERSION_FEATURES,
        preprocess=VERSION,
        originals=len(docs),
        copies=COPIES,
        seed=SEED,
        paper=spec["paper"],
        manifest=risk["manifest_sha256"],
        truth=risk["truth_sha256"],
        fields=count // 2,
        skipped=skipped,
        observations=digest(out),
    )
    dump(out.with_suffix(".json"), meta)
    print("completed", count // 2, skipped, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    run(a.root, a.threads)
