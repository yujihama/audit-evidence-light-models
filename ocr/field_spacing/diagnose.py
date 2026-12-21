"""Evaluate both typographies on the same paired control examples. Does the classifier use the gap?"""

import argparse
from pathlib import Path

import numpy as np
from field_distill.sources import checked, digest, dump, read_json
from field_lens.optics import LABELS, PAIRS
from field_lens.reader import Reader
from .data import fixed, load
from .study import inventory


def check(guess, ref, use):
    take = np.flatnonzero(use)
    correct = guess[take] == ref[take]
    return dict(
        pairs=len(take),
        both=int(correct.all(1).sum()),
        letters=int(correct.sum()),
        first=int(correct[:, 0].sum()),
        second=int(correct[:, 1].sum()),
    )


def cross(work):
    root = work / "spacing"
    registry = inventory(root)
    x, n, sha = load(root / "data")
    y, m, parent = fixed.load(work / "lens/data", False)
    if n != m or len(x) != len(y) or not np.array_equal(x["gold"], y["gold"]):
        raise ValueError("Unpaired sanity check")
    a, b = x[n:], y[n:]
    keep = np.all(a["visible"] & b["visible"], axis=1) & (a["gold"][:, 0] != len(LABELS))
    info = read_json(checked(root / "data/input.json", sha))
    if int(keep.sum()) != info["check_both"]:
        raise ValueError("Reference mask changed")
    result = {}
    for train in ("control", "paper"):
        reader = Reader(root / train / "lens.onnx", registry[train]["model"], 4)
        answers = {}
        for name, data in (("fixed", b), ("native", a)):
            raw = data["views"][:, 2]
            k, members, h, w = raw.shape
            probs = np.array(list(reader.predict(raw.reshape((k * members, h, w)))))
            guess = probs.argmax(1).reshape(k, members)
            stats = {"all": check(guess, a["gold"], keep)}
            for g in PAIRS:
                stats[g] = check(guess, a["gold"], keep & (a["gold"][:, 0] == LABELS.index(g[0])))
            if sum(stats[g]["pairs"] for g in PAIRS) != stats["all"]["pairs"]:
                raise ValueError("Unmapped validation glyphs")
            answers[name] = stats
            print(train, name, stats["all"], stats["0O"], flush=True)
        result[train] = answers
    out = root / "cross.json"
    dump(
        out,
        dict(training=sha, prior=parent, models=registry, script=digest(Path(__file__)), comparison=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    cross(p.parse_args().work)
