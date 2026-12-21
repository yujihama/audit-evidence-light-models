"""Decide with development only. Compare letter advances at a common operating point."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2

from field_audit import printed
from field_audit.__main__ import validate
from field_distill.sources import checked, digest, dump, pixels, read_json
from field_lens import study as first
from field_lens.optics import LABELS, PAIRS, targets
from field_lens.reader import Reader
from .decision import SUPPORT, allowed, support

HERE = Path(__file__).resolve().parent
ARMS = ("clear", "control", "flat", "flat_kd", "paper", "paper_kd")
COMMON = {pair: 0.97 for pair in PAIRS}
SPLITS = tuple(first.REFERENCE)


def sources():
    refs = first.sources()
    names = ("data.py", "train.py", "study.py", "decision.py", "proof.py", "training.lock.json")
    refs.update({"field_spacing/" + name: digest(HERE / name) for name in names})
    return refs


def inventory(root):
    pin = read_json(HERE / "training.lock.json")
    meta = read_json(checked(root / "data/input.json", pin["input"]))
    if (
        meta["script"] != digest(HERE / "data.py")
        or meta["fixed"] != pin["fixed"]
        or meta["smoke"]
        or meta["original_script"] != digest(first.HERE / "data.py")
        or meta["sha256"] != pin["sha256"]
    ):
        raise ValueError("Unexpected native face source")
    out = {}
    for key in ARMS:
        run = root / key
        r = read_json(run / "training.json")
        if (
            r["script"] != digest(HERE / "train.py")
            or r["recipe"] != digest(first.HERE / "train.py")
            or r["input"] != pin["input"]
            or r["smoke"]
            or r["arm"] != key
            or r["labels"] != LABELS
            or r["epochs"] != 12
            or r["seed"] != 21928897
            or r["batch"] != 128
            or r["steps"] != 9216
            or r["init"] != "random"
            or (key != "clear" and r["training"] != meta["both_layouts"])
            or bool(r["distillation"]) != key.endswith("_kd")
        ):
            raise ValueError("Unexpected patch training")
        if key.endswith("_kd") and r["distillation"]["teacher"] != out["clear"]["weights"]:
            raise ValueError("Expected the clear typeface reference")
        checked(run / "lens.onnx", r["model"])
        out[key] = dict(training=digest(run / "training.json"), model=r["model"], weights=r["weights"])
    if len({r["model"] for r in out.values()}) != len(ARMS):
        raise ValueError("Duplicated classifiers")
    return out


def extract(image, base):
    jobs = list(targets(image, base))
    levels = {(i, j): support(base[i], j, group) for i, j, group, *_ in jobs}
    if len(jobs) != len(levels):
        raise ValueError("Two locations for one slot")
    return jobs, levels


def predict(folder, root, result, models):
    """Read only the ledger and images, leaving labels for offline scoring."""
    manifest = folder / "manifest.json"
    stream = result.with_suffix(".jsonl")
    if result.exists():
        record = read_json(result)
        if (
            record["models"] != models
            or record["sources"] != sources()
            or record["manifest"] != digest(manifest)
        ):
            raise ValueError("Changed evidence")
        checked(stream, record["predictions"])
        return record
    cv2.setNumThreads(1)
    spec = read_json(manifest)
    validate(spec)
    pipeline = printed.Regions(threads=4, lines=False)
    readers = {k: Reader(root / k / "lens.onnx", v["model"], 4) for k, v in models.items()}
    times, cpu = Counter(), Counter()
    n = 0

    def timed(name, f, *args):
        t, u = time.perf_counter(), time.process_time()
        value = f(*args)
        times[name] += time.perf_counter() - t
        cpu[name] += time.process_time() - u
        return value

    tmp = stream.with_suffix(".part")
    with tmp.open("x", encoding="utf8", newline="\n") as f:
        for d in spec["documents"]:
            (page,) = d["pages"]
            image = pixels(folder, d)
            fields = timed("base", pipeline, image, page)["fields"]
            if [x["id"] for x in fields] != [x["id"] for x in page["fields"]] or any(
                x["status"] == "処理失敗" or x["auto_value"] is not None or x["coverage_verified"]
                for x in fields
            ):
                raise ValueError("Only unconfirmed candidates with a complete ledger")
            jobs, levels = timed("locate", extract, image, fields)
            answers = {k: timed(k, reader.inspect, jobs) for k, reader in readers.items()}
            slim = []
            for i, b in enumerate(fields):
                slots = {
                    k: [dict(q, support=levels[i, q["index"]]) for q in records.get(i, [])]
                    for k, records in answers.items()
                }
                slim.append(
                    dict(
                        id=b["id"], kind=b["kind"], candidate=b["candidate"], status=b["status"], slots=slots
                    )
                )
            f.write(
                json.dumps(dict(id=d["id"], fields=slim), ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            n += len(fields)
    tmp.rename(stream)
    record = dict(
        manifest=digest(manifest),
        predictions=digest(stream),
        sources=sources(),
        models=models,
        pages=len(spec["documents"]),
        n=n,
        wall=times,
        cpu=cpu,
    )
    dump(result, record)
    return record


def most(candidates):
    return first.winner({name: v for name, v in candidates.items() if not name.startswith("control/")})


def compare(work, arm):
    rows = [
        row
        for k in SPLITS
        for row in first.rows(work / "fit" / k, work / "spacing/development" / (k + ".json"), arm, k)
    ]
    # Compare before applying any corroboration or per-pair development choice.
    broad = dict(all=first.score(rows, COMMON))
    for group in PAIRS:
        broad[group] = first.score(rows, {g: (COMMON[g] if g == group else 1.0) for g in PAIRS})
    tuned = {}
    for k in SUPPORT:
        data = [
            (name, pair, section, text, truth, allowed(slots, k))
            for name, pair, section, text, truth, slots in rows
        ]
        tuned[arm + "/" + k] = first.select(data)
    return broad, tuned


def verify_dev(work):
    expected = read_json(checked(first.HERE / "dev.lock.json", first.DEV))
    for k in SPLITS:
        for name in ("manifest", "truth"):
            checked(work / "fit" / k / (name + ".json"), expected[k][name])
    return expected


def score(work):
    broad, candidates = {}, {}
    for a in ARMS:
        broad[a], v = compare(work, a)
        candidates.update(v)
    return dict(selected=most(candidates), candidates=candidates, common=broad)


def freeze(work):
    root = work / "spacing"
    registry = inventory(root)
    if (root / "proof").exists() or (root / "choice.json").exists():
        raise FileExistsError("Selection is closed")
    (root / "development").mkdir(exist_ok=True)
    inputs = verify_dev(work)
    measurements = {}
    for name in SPLITS:
        f = root / "development" / (name + ".json")
        v = predict(work / "fit" / name, root, f, registry)
        measurements[name] = digest(f)
        print("Captured", name, v["n"], round(v["wall"]["base"], 2), flush=True)
    choice = score(work)
    for k, v in choice["candidates"].items():
        print(k, v["eligible"], v["cutoffs"], v["all"], flush=True)
    choice.update(inputs=inputs, measurements=measurements, models=registry, sources=sources())
    dump(root / "choice.json", choice)
    print("Selected", choice["selected"], digest(root / "choice.json"), flush=True)


def frozen(work):
    root = work / "spacing"
    v = read_json(root / "choice.json")
    if (
        v["sources"] != sources()
        or v["models"] != inventory(root)
        or v["inputs"] != verify_dev(work)
        or v["selected"] != most(v["candidates"])
        or set(v["measurements"]) != set(SPLITS)
    ):
        raise ValueError("A registered condition changed")
    for name, pin in v["measurements"].items():
        f = root / "development" / (name + ".json")
        stamp = read_json(checked(f, pin))
        checked(f.with_suffix(".jsonl"), stamp["predictions"])
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    freeze(p.parse_args().work)
