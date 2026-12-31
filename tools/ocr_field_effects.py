"""Estimate paired field and document effects of secondary checks after a locked run."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def paired(rows, names, trials=4000, seed=425201):
    """Each resampling unit is a source document with both scans and all rows intact."""
    values = np.asarray([[counts[key] for key in names] for counts in rows.values()], np.int64)
    gen = np.random.default_rng(seed)
    # Multinomial counts avoid a large trials x documents x metrics allocation.
    n = len(values)
    weights = gen.multinomial(n, np.full(n, 1 / n), size=trials)
    sample = weights @ values
    estimates = {}
    for j, key in enumerate(names[1:], start=1):
        ok = sample[:, 0] > 0
        changes = sample[ok, j] / sample[ok, 0]
        estimates[key] = dict(
            delta=int(values[:, j].sum()),
            rate=round(float(values[:, j].sum() / values[:, 0].sum()), 7),
            ci95=np.quantile(changes, [0.025, 0.975]).round(7).tolist(),
        )
    return dict(n_pairs=n, denominator=int(values[:, 0].sum()), seed=seed, trials=trials, estimates=estimates)


def accepted(field):
    if (field["status"] == "確定") != (field["auto_value"] is not None):
        raise ValueError("Inconsistent field disposition")
    return field["auto_value"] is not None


def correct(field, wanted):
    return norm(field["candidate"]) == norm(wanted)


def unknown(field):
    return field["status"] in ("部分不明", "読取不能")


def complete(page):
    return all(accepted(f) or f["status"] == "確認済み空欄" for f in page["fields"])


def calculate(folder, reference, tag):
    left = folder / f"{tag}-plain1"
    right = folder / f"{tag}-rust1"
    groups = defaultdict(lambda: defaultdict(Counter))
    by_symbol = defaultdict(Counter)
    seen = set()
    for a, b in zip(load(left / "fields.json"), load(right / "fields.json"), strict=True):
        key = a["id"]
        if key != b["id"] or key in seen:
            raise ValueError("Document alignment failure")
        seen.add(key)
        gt = reference[key]
        pair = gt["pair"]
        groups["documents"][pair].update(n=1, completed=int(complete(b)) - int(complete(a)))
        if [f["id"] for f in a["fields"]] != list(gt["fields"]):
            raise ValueError("Omitted slots")
        for x, y in zip(a["fields"], b["fields"], strict=True):
            field = x["id"]
            if y["id"] != field or x["box"] != y["box"]:
                raise ValueError("Field alignment failure")
            label = gt["fields"][field]
            g = label["text"]
            delta = dict(
                n=1,
                adopted=int(accepted(y)) - int(accepted(x)),
                wrongly_adopted=int(accepted(y) and not correct(y, g)) - int(accepted(x) and not correct(x, g)),
                proposed_exact=int(correct(y, g)) - int(correct(x, g)),
                marked_unknown=int(unknown(y)) - int(unknown(x)),
            )
            for k in ("all", gt["version"]):
                groups[k][pair].update(delta)
            if label["control"]:
                groups[label["control"]][pair].update(delta)
            if label["control"] != "unknown":
                continue
            # In the new symbol challenge, the next row is the corresponding control.
            row, col = field[1:].split("c")
            match = f"r{int(row) + 1}c{col}"
            control = gt["fields"][match]
            (symbol,) = [v for v, w in zip(g, control["text"], strict=True) if v != w]
            if control["control"] != "known":
                raise ValueError("Unmatched symbol control")
            by_symbol[symbol].update(
                n=1,
                baseline_accepted=int(accepted(x)),
                accepted=int(accepted(y)),
                marked_unknown=int(unknown(y)),
                held=int(not accepted(y)),
            )
    if seen != set(reference):
        raise ValueError("Missing source forms")
    data = {
        k: paired(
            rows,
            ("n", "completed")
            if k == "documents"
            else ("n", "adopted", "wrongly_adopted", "proposed_exact", "marked_unknown"),
        )
        for k, rows in groups.items()
    }
    comparison = load(folder / (tag + "-recheck.json"))
    previous, current = (load(d / "metrics.json") for d in (left, right))
    if (
        data["all"]["denominator"] != comparison["fields"]
        or data["documents"]["estimates"]["completed"]["delta"]
        != current["pages"]["complete"] - previous["pages"]["complete"]
        or data["all"]["estimates"]["adopted"]["delta"] != comparison["newly_accepted"] - comparison["now_held"]
    ):
        raise ValueError("Reported totals do not match")
    if tag.startswith("unseen-"):
        if len(by_symbol) != 16 or {c["n"] for c in by_symbol.values()} != {64}:
            raise ValueError("Each reserved symbol must appear 64 times")
        data["by_symbol"] = {k: v for k, v in sorted(by_symbol.items())}
    return data


def analyze(root, folder):
    lock = folder / "frozen.json"
    state = load(lock)["state"]
    if digest(lock) != load(folder / "finished.json")["frozen"] or state["primary"] != "confirm":
        raise ValueError("Requires a complete confirmation run")
    result = dict(
        frozen=digest(lock),
        direction="recheck minus plain, identical Rust profile and pages",
        note="Paired resampling by original form, conditional on the synthetic layouts and chosen symbols. Rates divide by all fields in the corresponding subgroup or by documents.",
    )
    for split in ("confirm", "unseen"):
        labels = root / split / "truth.json"
        if digest(labels) != state["corpus"][split]["truth_sha256"]:
            raise ValueError("Changed reference")
        ref = load(labels)
        for profile in ("int8", "std"):
            tag = f"{split}-{profile}"
            result[tag] = calculate(folder, ref, tag)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root, args.experiment)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf8"
    )
