"""Measure each frozen continuation on exactly the same held-out inputs on four CPUs."""

import argparse
import hashlib
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

from field_audit.line_review import read_lines, prepare_line
from field_distill.report import paired
from field_distill.sources import checked, digest, dump, read_json
from . import ARMS, BASE, PROOF_FONTS
from .proof import MODES, N, EMPTY, frozen, sample
from .readers import folders, Reader


def inputs(folder):
    path = folder / "manifest.json"
    spec = read_json(path)
    if (
        spec["selection"] != digest(folder.parent / "choice.json")
        or spec["fonts"] != PROOF_FONTS
        or len(spec["rows"]) != (N + EMPTY) * 2 * len(MODES)
        or spec["labels"] != 2 * N
    ):
        raise ValueError("Invalid independent exam")
    crops = []
    for i, r in enumerate(spec["rows"]):
        pair, offset = divmod(i, len(MODES))
        group, k = divmod(pair, 2)
        _, px, kind, texts = sample(group)
        if (r["group"], r["variant"], r["mode"], r["text"], r["px"], r["kind"]) != (
            group,
            k,
            MODES[offset],
            "".join(texts[k]),
            px,
            kind,
        ):
            raise ValueError("Changed exam order or label")
        raw = checked(folder / r["path"], r["sha256"]).read_bytes()
        crop = prepare_line(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE))
        if hashlib.sha256(crop.tobytes()).hexdigest() != r["input"]:
            raise ValueError("Model input diverged from proof")
        crops.append(crop)
    return crops, spec


def run(folder, receipt, crops):
    review = Reader(folder, receipt)
    review.reader(crops[:64])
    output = []
    begin, cpu = time.perf_counter(), time.process_time()
    for i in range(0, len(crops), 64):
        words, confs, audit = read_lines(review.reader, crops[i : i + 64], True)
        output.extend(
            [w, round(float(p), 7), records[0]["text"] if records else w, bool(records)]
            for w, p, records in zip(words, confs, audit, strict=True)
        )
    wall, cost = time.perf_counter() - begin, time.process_time() - cpu
    return dict(
        arm=receipt,
        wall=wall,
        cpu=cost,
        threads=4,
        affinity=sorted(os.sched_getaffinity(0)),
        wall_ms=1000 * wall / len(crops),
        cpu_ms=1000 * cost / len(crops),
        outputs=output,
    )


def membership(r):
    if not r["text"]:
        return ("blank", "blank_" + r["mode"])
    return ("all", r["mode"], r["kind"], r["face"], "small" if r["px"] <= 19 else "normal")


def grade(rows, outputs):
    groups = defaultdict(Counter)
    pairs = defaultdict(list)
    for r, (value, p, initial, again) in zip(rows, outputs, strict=True):
        text = r["text"]
        if not (0 <= p <= 1) or not again and value != initial:
            raise ValueError("Corrupt line evidence")
        ops = Counter(x.tag for x in Levenshtein.editops(text, value))
        c = Counter(
            n=1,
            exact=int(value == text),
            chars=len(text),
            edits=sum(ops.values()),
            same_length_wrong=int(text != value and len(text) == len(value)),
            lost=int(bool(text) and not value),
            retry=int(again),
            initial=int(initial == text),
            fixed=int(initial != text and value == text),
            damaged=int(initial == text and value != text),
            **ops,
        )
        for k in membership(r):
            groups[k].update(c)
        if r["kind"] in ("code", "similar"):
            pairs[r["kind"], r["group"], r["mode"]].append((text, value, r["input"]))
    for (kind, _, _mode), parts in pairs.items():
        (t1, a, h1), (t2, b, h2) = parts
        if t1 == t2:
            raise ValueError("Missing counterfactual")
        groups[kind].update(
            pairs=1,
            identical_pixels=int(h1 == h2),
            both=int(a == t1 and b == t2),
            collapsed=int(a == b),
            opposite=int(a == t2) + int(b == t1),
        )
    return dict(groups)


def change(rows, first, second):
    clusters = defaultdict(lambda: defaultdict(Counter))
    for r, a, b in zip(rows, first, second, strict=True):
        text = r["text"]
        hit = int(b[0] == text) - int(a[0] == text)
        edits = Levenshtein.distance(text, b[0]) - Levenshtein.distance(text, a[0])
        for g in membership(r)[:3]:
            clusters[g][r["group"]].update(
                n=1, chars=len(text), gain=hit, edits=edits, fixed=int(hit > 0), damaged=int(hit < 0)
            )
    out = {}
    for g, records in clusters.items():
        out[g] = paired(records, dict(exact=("gain", "n"), cer=("edits", "chars")))
        out[g].update(
            fixed=sum(x["fixed"] for x in records.values()),
            damaged=sum(x["damaged"] for x in records.values()),
        )
    return out


def eligible(chosen, summary, changes):
    """Ship only the single dev winner. No testing alternatives against the promotion rule."""
    if chosen == BASE:
        return False
    gain = changes[BASE + "_to_" + chosen]
    base, current = [summary[k]["groups"] for k in (BASE, chosen)]
    return bool(
        gain["all"]["exact"]["ci95"][0] > 0
        and gain["ordinary"]["exact"]["total"] >= 0
        and current["blank"]["exact"] >= base["blank"]["exact"]
        and current["all"]["edits"] <= base["all"]["edits"]
        and current["code"]["both"] >= base["code"]["both"]
    )


def measure(root):
    cv2.setNumThreads(1)
    if len(os.sched_getaffinity(0)) != 4:
        raise ValueError("Four-CPU affinity required")
    folder = root / "separate" / "proof"
    choice = frozen(root)
    crops, spec = inputs(folder)
    receipt = digest(folder / "manifest.json")
    summary = {}
    preds = {}
    for arm, path in folders(root).items():
        target = folder / (arm + ".json")
        reader = choice["readers"][arm]
        if not target.exists():
            result = run(path, reader, crops)
            dump(target, dict(result, manifest=receipt))
        doc = read_json(target)
        if (
            doc["arm"] != reader
            or doc["manifest"] != receipt
            or doc["threads"] != 4
            or doc["affinity"] != sorted(os.sched_getaffinity(0))
        ):
            raise ValueError("Changed comparison conditions")
        preds[arm] = doc.pop("outputs")
        scores = grade(spec["rows"], preds[arm])
        summary[arm] = dict(doc, groups=scores, predictions=digest(target))
        print(
            arm,
            [scores[k]["exact"] for k in ("all", "ordinary", "similar", "code", "blank")],
            round(doc["wall_ms"], 4),
            flush=True,
        )
    contrast = [(BASE, k) for k in ARMS] + [("repeat", "flat"), ("flat", "paper"), ("repeat", "paper")]
    comparisons = {a + "_to_" + b: change(spec["rows"], preds[a], preds[b]) for a, b in contrast}
    winner = choice["chosen"]
    out = dict(
        choice=spec["selection"],
        winner=winner,
        counts=summary,
        paired=comparisons,
        ties=spec["ties"],
        manifest=receipt,
        eligible=eligible(winner, summary, comparisons),
    )
    target = folder / "comparison.json"
    if target.exists() and read_json(target) != out:
        raise ValueError("Conflicting proof results")
    if not target.exists():
        dump(target, out)
    print("Dev winner", winner, "meets separate release criteria", out["eligible"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    measure(p.parse_args().root)
