"""Verify synthetic sources and stage both crop readers and their ordering model for offline review."""

import argparse
from pathlib import Path
import shutil

from field_audit.bundle import LOCK
from field_audit.printed import PARTS, verify
from .crop_fit import MODELS, SEEDS
from .crop_train import ARMS, EPOCHS, TARGET_POLICY, inputs_for
from .sources import read_json, checked, dump, digest, FONTS_SHA, TEACHER_SHA


def release(root, arm, out):
    if arm not in ARMS or out.exists() or (out.parent / "crop_only.lock.json").exists():
        raise ValueError("Unknown arm or existing crop bundle")
    staged = out.parent / "distilled.lock.json"
    base = read_json(staged if staged.exists() else LOCK)
    pinned = read_json(LOCK)
    if any(base[k] != pinned[k] for k in ("originals", "partitions", "paper", "cache")):
        raise ValueError("Different primary data sources")
    first, second = (root / "run" / n for n in MODELS)
    folder = root / "cropfit"
    selector = folder / (arm + ".rank.json")
    cfg = read_json(selector)
    partition = base["partitions"]["risk"]
    jobs = inputs_for(arm)
    total = 0
    for name in jobs:
        meta = read_json(folder / (name + ".json"))
        checked(folder / (name + ".jsonl"), meta["observations"])
        if name == "cropvar":
            from .crop_variety import check_source

            check_source(meta)
            for k in ("manifest", "truth"):
                checked(root / "fit" / "cropvar" / (k + ".json"), meta[k])
        if (
            meta != cfg["sources"][name + ".json"]
            or meta["models"] != cfg["models"]
            or (
                name != "cropvar"
                and (
                    meta["manifest"] != partition["manifest_sha256"]
                    or meta["truth"] != partition["truth_sha256"]
                )
            )
        ):
            raise ValueError("Changed selector training records")
        total += meta["fields"]
    if (
        len(cfg["sources"]) != len(jobs)
        or cfg["policy"] != TARGET_POLICY
        or cfg["stats"]["negative_only"] < 228
        or cfg["stats"]["observations"] != total
        or cfg["arm"] != arm
        or cfg["epochs"] != EPOCHS
        or cfg["seeds"] != list(SEEDS)
        or len(cfg["weights"]) != len(SEEDS)
        or cfg["stats"]["ordered_pairs"] <= 0
    ):
        raise ValueError("Incomplete crop model fit")
    primary = {name: digest(first / name) for name in PARTS}
    if any(h != base["student"][k] for k, h in primary.items()):
        raise ValueError("Different primary field model")
    out.mkdir(parents=True)
    for name in PARTS:
        shutil.copyfile(second / name, out / name)
    shutil.copyfile(selector, out / "rank.json")
    spec = dict(
        primary=primary,
        micro={name: digest(second / name) for name in PARTS},
        selector=digest(selector),
        arm=arm,
        varied=cfg["sources"].get("cropvar.json"),
        originals=base["originals"],
        parent=TEACHER_SHA,
        paper=base["paper"],
        fonts=FONTS_SHA,
        microprint=read_json(Path(__file__).with_name("microprint.lock.json"))["sha256"],
        risk=partition["manifest_sha256"],
    )
    lock = out.parent / "crop_only.lock.json"
    dump(lock, spec)
    verify(first, out, lock)
    print("Checked", arm, spec["selector"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    release(a.root, a.arm, a.out)
