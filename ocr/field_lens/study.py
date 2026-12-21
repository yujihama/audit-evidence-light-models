"""Select patch rereads only on development. Seal the policy before generating new forms."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2

from field_audit import printed
from field_audit.__main__ import validate
from field_distill.sources import checked, digest, read_json, dump, pixels
from .optics import targets, PAIRS, disagreement, H, W, LABELS
from .reader import Reader

HERE = Path(__file__).resolve().parent
DEV = "227e0844622c96863dbe1197492bfd7c431a161dc6f634aa06cbce44cabd160f"
ARMS = ("clear", "flat", "flat_kd", "paper", "paper_kd")
FLOORS = (0.75, 0.90, 0.97, 0.99, 0.995, 0.999, 1.0)
REFERENCE = {
    "drill": (9500, 9320),
    "formatdev": (3040, 2770),
    "shapedev": (9120, 7506),
    "punctdev": (4560, 3843),
}


def sources():
    files = sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.lock.json"))
    files += sorted(printed.HERE.glob("*.py")) + [printed.LOCK]
    return {p.relative_to(HERE.parent).as_posix(): digest(p) for p in files}


def models(root):
    out = {}
    pin = read_json(HERE / "training.lock.json")
    checked(root / "data/input.json", pin["input"])
    weights = None
    for arm in ARMS:
        folder = root / arm
        meta = read_json(folder / "training.json")
        if (
            meta["arm"] != arm
            or meta["labels"] != LABELS
            or meta["shape"] != [H, W]
            or meta["seed"] != 21928897
            or meta["smoke"]
            or meta["epochs"] != 12
            or meta["steps"] != 9216
            or meta["batch"] != 128
            or meta["init"] != "random"
            or meta["script"] != digest(HERE / "train.py")
            or meta["input"] != pin["input"]
        ):
            raise ValueError(f"Unrecognized visual checker {arm}")
        kd = meta["distillation"]
        if arm == "clear":
            weights = meta["weights"]
        if bool(kd) != arm.endswith("_kd") or (kd and (kd["teacher"] != weights or kd["eligible"] <= 0)):
            raise ValueError("Different clear-print teacher")
        checked(folder / "lens.onnx", meta["model"])
        checked(folder / "ema.pt", meta["weights"])
        out[arm] = dict(model=meta["model"], training=digest(folder / "training.json"), distillation=kd)
    return out


def predict(folder, root, out, registry):
    """This function never opens ground truth, including when it resumes."""
    cv2.setNumThreads(1)
    fingerprint = digest(folder / "manifest.json")
    lines = out.with_suffix(".jsonl")
    if out.exists():
        prev = read_json(out)
        if prev["manifest"] != fingerprint or prev["registry"] != registry or prev["source"] != sources():
            raise ValueError("Different input or checker for stored predictions")
        checked(lines, prev["predictions"])
        return prev
    spec = read_json(folder / "manifest.json")
    validate(spec)
    initial = printed.Regions(threads=4, lines=False)
    readers = {key: Reader(root / key / "lens.onnx", val["model"], 4) for key, val in registry.items()}
    wall = Counter()
    cpu = Counter()
    total = 0

    def timed(what, fn, *args):
        t = time.perf_counter()
        u = time.process_time()
        v = fn(*args)
        cpu[what] += time.process_time() - u
        wall[what] += time.perf_counter() - t
        return v

    part = lines.with_suffix(".part")
    with part.open("x", encoding="utf8", newline="\n") as f:
        for d in spec["documents"]:
            (page,) = d["pages"]
            image = pixels(folder, d)
            base = timed("base", initial, image, page)["fields"]
            check = [s["id"] for s in page["fields"]]
            if [v["id"] for v in base] != check or any(
                v["auto_value"] is not None or v["coverage_verified"] or v["status"] == "処理失敗"
                for v in base
            ):
                raise ValueError("Lost a field or changed review policy")
            jobs = timed("extract", lambda: list(targets(image, base)))
            slots = {k: timed(k, reader.inspect, jobs) for k, reader in readers.items()}
            fields = []
            for i, b in enumerate(base):
                fields.append(
                    dict(
                        id=b["id"],
                        candidate=b["candidate"],
                        kind=b["kind"],
                        status=b["status"],
                        slots={a: values.get(i, []) for a, values in slots.items()},
                    )
                )
            total += len(fields)
            f.write(
                json.dumps(dict(id=d["id"], fields=fields), separators=(",", ":"), ensure_ascii=False) + "\n"
            )
    part.rename(lines)
    rec = dict(
        manifest=fingerprint,
        registry=registry,
        predictions=digest(lines),
        source=sources(),
        pages=len(spec["documents"]),
        n=total,
        wall=wall,
        cpu=cpu,
    )
    dump(out, rec)
    return rec


def rows(folder, file, arm, subset):
    receipt = read_json(file)
    manifest = read_json(checked(folder / "manifest.json", receipt["manifest"]))
    truth = read_json(folder / "truth.json")
    lines = checked(file.with_suffix(".jsonl"), receipt["predictions"])
    seen = set()
    total = 0
    with lines.open(encoding="utf8") as f:
        for d, line in zip(manifest["documents"], f, strict=True):
            item = json.loads(line)
            if d["id"] != item["id"] or item["id"] in seen:
                raise ValueError("Unpaired pages")
            seen.add(d["id"])
            ref = truth[d["id"]]
            if len(ref["fields"]) != len(item["fields"]):
                raise ValueError("Lost a reference slot")
            for spec, b in zip(d["pages"][0]["fields"], item["fields"], strict=True):
                if b["id"] != spec["id"] or b["kind"] != spec["kind"]:
                    raise ValueError("Slot drift")
                t = ref["fields"][b["id"]]
                total += 1
                yield (
                    subset,
                    ref["pair"],
                    t.get("section", b["kind"]),
                    b["candidate"],
                    t["text"],
                    b["slots"][arm],
                )
    if set(truth) != seen or total != receipt["n"]:
        raise ValueError("Unmatched original pages")


def score(data, cutoffs):
    s = Counter()
    for _, _, _, orig, target, slots in data:
        got = disagreement(orig, slots, cutoffs) if slots else orig
        s.update(
            n=1,
            base=int(orig == target),
            proposed=int(got == target),
            changed=int(got != orig),
            fixes=int(got != orig and got == target),
            harm=int(got != orig and orig == target),
            untouched_error=int(got != target and orig == got),
            changed_error=int(got != target and orig != target and got != orig),
        )
    return dict(s)


def select(data):
    """One cut-off per character pair. Deliberately charge more for spoiling a correct reading."""
    result = {g: 1.0 for g in PAIRS}
    bygroup = {}
    for g in PAIRS:
        subset = [row for row in data if any(s["group"] == g for s in row[-1])]
        if not subset:
            continue
        grid = []
        for v in FLOORS:
            cut = {k: v if k == g else 1.0 for k in PAIRS}
            a = score(subset, cut)
            grid.append(dict(floor=v, utility=8 * a["fixes"] - 24 * a["harm"] - a["changed_error"], **a))
        best = max(grid, key=lambda g: (g["utility"], g["floor"]))
        result[g] = best["floor"]
        bygroup[g] = grid
    scores = {key: score([r for r in data if r[0] == key], result) for key in REFERENCE}
    all_fields = score(data, result)
    for key, v in scores.items():
        if (v["n"], v["base"]) != REFERENCE[key]:
            raise ValueError(f"Different production development output {key} {v}")
    admissible = all_fields["proposed"] >= all_fields["base"] + 16 and all(
        v["proposed"] >= v["base"] for v in scores.values()
    )
    return dict(
        cutoffs=result,
        development=scores,
        all=all_fields,
        grid=bygroup,
        eligible=admissible,
        utility=8 * all_fields["fixes"] - 24 * all_fields["harm"] - all_fields["changed_error"],
    )


def winner(candidates):
    ok = [k for k, v in candidates.items() if v["eligible"] and v["utility"] > 0]
    return max(ok, key=lambda k: (candidates[k]["utility"], -candidates[k]["all"]["harm"])) if ok else None


def development(work):
    root = work / "lens"
    out = root / "development"
    out.mkdir(exist_ok=True)
    if (root / "choice.json").exists() or (root / "proof").exists():
        raise FileExistsError("Development closed")
    registry = models(root)
    dev = read_json(checked(HERE / "dev.lock.json", DEV))
    fingerprints = {}
    for name in REFERENCE:
        folder = work / "fit" / name
        manifest = dev[name]
        checked(folder / "manifest.json", manifest["manifest"])
        checked(folder / "truth.json", manifest["truth"])
        record = out / (name + ".json")
        fingerprints[name] = predict(folder, root, record, registry)
        print(name, fingerprints[name]["n"], fingerprints[name]["wall"], flush=True)
    candidates = {}
    for arm in ARMS:
        data = [r for name in REFERENCE for r in rows(work / "fit" / name, out / (name + ".json"), arm, name)]
        v = candidates[arm] = select(data)
        print(arm, v["eligible"], v["cutoffs"], v["all"], flush=True)
    chosen = winner(candidates)
    d = dict(
        selected=chosen,
        candidates=candidates,
        models=registry,
        dev=fingerprints,
        sources=sources(),
        gate="positive cluster CI, no losses on normal marks, amount, id, blank or matched pairs",
    )
    dump(root / "choice.json", d)
    print("Selected", chosen, digest(root / "choice.json"), flush=True)


def frozen(root):
    rec = read_json(root / "choice.json")
    if (
        rec["models"] != models(root)
        or rec["sources"] != sources()
        or rec["selected"] != winner(rec["candidates"])
        or set(rec["dev"]) != set(REFERENCE)
    ):
        raise ValueError("The development choice or checker changed")
    for k in REFERENCE:
        f = root / "development" / (k + ".json")
        if read_json(f) != rec["dev"][k]:
            raise ValueError("Changed development measurement")
        checked(f.with_suffix(".jsonl"), rec["dev"][k]["predictions"])
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    development(p.parse_args().work)
