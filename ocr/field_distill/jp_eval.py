"""Measure the line reader alone. Every run processes the same pre-rendered crops with the CPU provider."""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

from field_audit.image import ROOT, MODEL
from field_audit.provenance import PROFILES, expected_models, fingerprint, optional_heads
from .fixtures import MODES, variants
from .japanese import H, HERE, PARENT, PINS, SEEDS, SIZES, W, faces, original, parent, sha_pixels
from .sources import checked, digest, dump, read_json
from .print_release import PRINT_READERS, check_run

MAIN_READERS = {(ROOT / expected_models(p, True)["main"]).parent: p for p in PROFILES}


def check_reader(model):
    """Page-profile recognizers are comparators only. Never admit them to the training lineage."""
    if model.name in PRINT_READERS:
        check_run(model)
        return None
    profile = MAIN_READERS.get(model.resolve())
    body = model / "line_body.onnx"
    if profile:
        policy = read_json(MODEL / f"risk_{profile}.json")
        if (
            fingerprint(profile, True) != policy["source"]
            or optional_heads(profile) != policy["optional_heads"]
        ):
            raise ValueError("Changed commercial line comparator")
        return None
    for filename in ("chars.txt", "line_head.npz"):
        checked(model / filename, PINS[filename])
    if (model / "line_head_delta.json").exists():
        raise ValueError("Unexpected spelling delta")
    if model.resolve() == PARENT.resolve():
        checked(body, PINS[body.name])
        return None
    meta = read_json(model / "transfer.json")
    if meta["parent"] != PINS:
        raise ValueError("Unexpected parent")
    checked(body, meta["body"])
    return meta


def fax_copy(clean, seed):
    rng = np.random.default_rng(seed)
    # Independent sampling phase, size and threshold. No learned paper statistics.
    h = rng.integers(13, 24)
    w = rng.integers(193, 331)
    base = cv2.resize(clean, (w, h), interpolation=cv2.INTER_AREA)
    base = cv2.GaussianBlur(base, (3, 3), rng.uniform(0.10, 0.52))
    cut = base + rng.normal(0, rng.uniform(0.5, 5.3), base.shape) < rng.uniform(142, 194)
    return cv2.resize(255 - 255 * cut.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)


def blanks(i):
    a = np.full((H, W), 255, np.uint8)
    if i % 3 == 1:
        a[:1] = 0
        a[-1:] = 0
    if i % 3 == 2:
        a[:, 1:2] = 0
        a[:, -2:-1] = 0
    return a


def extra_training(folder):
    if folder.name not in ("extra", "context"):
        raise ValueError("Unregistered additional data")
    pin = read_json(HERE / f"{folder.name}.lock.json")["sha256"]
    extra = read_json(checked(folder / "input.json", pin))
    return read_json(checked(folder / "originals.json", extra["labels"]))


def validate_extension(source, labels, metadata):
    for name in ("extra", "context"):
        if not metadata.get(name):
            continue
        additional = extra_training(source / name)
        if (
            metadata[name] != read_json(HERE / f"{name}.lock.json")["sha256"]
            or {q["text"] for q in additional} & {r["text"] for r in labels}
            or {q["clean_sha256"] for q in additional}
            & {r["clean_sha256"] for r in labels if "clean_sha256" in r}
        ):
            raise ValueError("Unregistered additional data or a repeated Japanese example")


def generate(root, name):
    if name not in ("dev", "exam"):
        raise ValueError("Unexpected holdout")
    folder = root / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    table = faces(name)
    training = read_json(root / "train" / "originals.json")
    if name == "exam":
        training.extend(extra_training(root / "extra"))
        training.extend(extra_training(root / "context"))
        training.extend(read_json(root / "widths_dev" / "manifest.json")["rows"])
    held_text = {r["text"] for r in training}
    held_clean = {r["clean_sha256"] for r in training if "clean_sha256" in r}
    if name == "exam":
        prev = read_json(root / "dev" / "manifest.json")["rows"]
        held_text.update(r["text"] for r in prev)
        held_clean.update(r["clean_sha256"] for r in prev)
    n = SIZES[name]
    count = n + n // 8
    path = folder / "views.npy"
    a = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(count, len(MODES), H, W))
    rows = []
    for i in range(count):
        if i < n:
            j = i
            for attempt in range(65):
                clean, _, meta = original(name, j, table)
                sha = sha_pixels(clean)
                if sha not in held_clean and meta["text"] not in held_text:
                    held_clean.add(sha)
                    held_text.add(meta["text"])
                    break
                j += n
            else:
                raise ValueError("Failed to obtain a disjoint original")
        else:
            clean, meta = blanks(i), dict(text="", kind="blank", style="none", face=None)
        seed = SEEDS[name] * 13 + i
        samples = dict(variants(clean, fax_copy(clean, seed), seed + 256000))
        if tuple(samples) != MODES:
            raise ValueError("Missing stress process")
        a[i] = np.stack(list(samples.values()))
        rows.append(dict(index=i, clean_sha256=sha_pixels(clean), **meta))
    a.flush()
    manifest = dict(
        name=name,
        originals=n,
        negatives=count - n,
        seed=SEEDS[name],
        modes=list(MODES),
        source=digest(root / "train" / "input.json"),
        sha256=digest(path),
        parent=PINS,
        rows=rows,
    )
    dump(folder / "manifest.json", manifest)
    print(
        "Wrote", name, n, "original lines", count - n, "blanks and", len(MODES), "variants each", flush=True
    )


def evaluate(folder, model, out, threads, retry=False):
    from field_audit.line_review import read_lines, RETRY_BELOW
    from ocr_pipe import LineReader

    parent()
    cv2.setNumThreads(1)
    manifest = read_json(folder / "manifest.json")
    views = np.load(checked(folder / "views.npy", manifest["sha256"]), allow_pickle=False, mmap_mode="r")
    labels = manifest["rows"]
    if (
        tuple(manifest["modes"]) != MODES
        or manifest["parent"] != PINS
        or views.shape != (len(labels), len(MODES), H, W)
        or any(row["clean_sha256"] != sha_pixels(block[0]) for row, block in zip(labels, views, strict=True))
    ):
        raise ValueError("Unexpected evaluation set")
    body = model / "line_body.onnx"
    metadata = check_reader(model)
    if metadata is not None:
        validate_extension(folder.parent, labels, metadata)
        if metadata["parent"] != PINS or manifest["source"] != metadata["input"]:
            raise ValueError("Wrong model or training inputs")
        checked(body, metadata["body"])
    reader = LineReader(str(body), threads=threads, fix=False)
    crops = views.reshape(-1, H, W)
    if reader.fixes or reader.sess.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Need the rule-free CPU reader")
    reader(crops[:32])
    output = []
    retried = changed = 0
    elapsed, cpu = time.perf_counter(), time.process_time()
    for offset in range(0, len(crops), 128):
        pred, conf, evidence = read_lines(reader, crops[offset : offset + 128], retry)
        retried += sum(bool(row) for row in evidence)
        changed += sum(bool(row) and row[0]["text"] != p for row, p in zip(evidence, pred, strict=True))
        output.extend(zip(pred, map(float, conf), strict=True))
    elapsed, cpu = time.perf_counter() - elapsed, time.process_time() - cpu
    if len(output) != len(crops):
        raise ValueError("Partial evaluation")
    rows = []
    totals = defaultdict(Counter)
    for i, (s, p) in enumerate(output):
        pair, j = divmod(i, len(MODES))
        ref = labels[pair]
        text, mode = ref["text"], MODES[j]
        errors = Counter(
            {"replace": "S", "delete": "D", "insert": "I"}[op] for op, *_ in Levenshtein.editops(text, s)
        )
        units = dict(
            n=1,
            exact=int(text == s),
            chars=len(text),
            wrong=int(s != text),
            edits=sum(errors.values()),
            **errors,
        )
        if text:
            groups = [
                "all",
                mode,
                ref["kind"],
                ref["style"],
                mode + "_" + ref["kind"],
                mode + "_" + ref["style"],
            ]
        else:
            groups = ["blank", "blank_" + mode]
        for group in groups:
            totals[group].update(units)
        rows.append([pair, mode, s, round(p, 7), sum(errors.values())])
    for group, c in totals.items():
        if c["chars"]:
            c["cer"] = round(c["edits"] / c["chars"], 7)
    result = dict(
        body=digest(body),
        labels=digest(folder / "manifest.json"),
        seconds=elapsed,
        retry_below=RETRY_BELOW if retry else None,
        retried=retried,
        changed=changed,
        cpu=cpu,
        threads=threads,
        count=len(output),
        metrics=totals,
        rows=rows,
    )
    dump(out, result)
    print(
        model.name,
        " ".join(
            k + " " + str(totals[k]["exact"]) + "/" + str(totals[k]["n"]) for k in ("all", *MODES, "blank")
        ),
        "CER",
        totals["all"]["cer"],
        round(elapsed, 2),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["dev", "exam"])
    p.add_argument("--generate", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--model", type=Path, default=PARENT)
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.generate:
        generate(args.root, args.split)
    evaluate(
        args.root / args.split,
        args.model,
        args.out or args.root / args.split / (args.model.name + ("_retry.json" if args.retry else ".json")),
        args.threads,
        args.retry,
    )
