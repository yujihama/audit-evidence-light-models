"""Make a compact reproducible report from the frozen CPU runs, after inference only.

Keep table and transfer pages separate. Combine the two primary sets at field-level
for accuracy and at run-level for latency. Bootstrap entire pages, never individual
cells or repeated measurements as independent samples.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from ocr_assist_score import ARMS, latency, read_lines

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "ledger": ("blind", "benchmark"),
    "forms": ("voucher", "benchmark-forms"),
    "with_table": ("blind", "benchmark-table"),
    "transfer": ("transfer", "benchmark-transfer"),
}
SUBSET = "n exact wrong wrong_detected no_line no_overlap wrong_same_length fields_with_deletion caught false_alert corrected_candidate corrected_available correct_at_risk".split()
SEED = 29068293
DRAWS = 8000


def digest(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(f):
    h = sha256()
    while block := f.read(1024 * 1024):
        h.update(block)
    return h.hexdigest()


def read(folder, name):
    s = json.loads((folder / "summary.json").read_bytes())
    cfg = json.loads((folder / "freeze.json").read_bytes())
    for path, expected in s["hashes"].items():
        if digest(folder / path) != expected:
            raise ValueError(f"Modified evidence: {folder / path}")
    meta = cfg["dataset"]
    data = folder.parent / GROUPS[name][0]
    if meta != json.loads((data / "generation.json").read_bytes()):
        raise ValueError("Generation record changed")
    for filename in ("inventory", "truth"):
        if digest(data / (filename + ".json")) != meta[filename]:
            raise ValueError(f"Changed {filename}")
    records = defaultdict(list)
    for sample in read_lines(folder / "results.jsonl"):
        records[sample["arm"]].append(
            {k: sample[k] for k in ("file", "wall_ms", "assist_ms", "cpu_ms", "cycle")}
        )
    for mode in ARMS:
        if latency(records[mode], s["logical"]) != s["arms"][mode]["time"]:
            raise ValueError(f"Inconsistent times {folder} {mode}")
    return s, cfg, records


def check_sources(cfg):
    for path, expected in cfg["fingerprint"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"The measured code differs from the working copy: {path}")
    for path, expected in cfg["weight_hashes"].items():
        if digest(ROOT / "ocr" / path) != expected:
            raise ValueError(f"Model changed: {path}")
    meta = cfg["dataset"]
    generator = (
        "ocr_assist_transfer.py"
        if meta["split"] == "transfer"
        else "ocr_assist_cases.py"
    )
    if digest(ROOT / "tools" / generator) != meta["source"]:
        raise ValueError("Generator changed")


def compact(s, cfg):
    out = dict(
        pages=s["pages"],
        rounds=cfg["rounds"],
        start_utc=cfg["date_utc"],
        dataset=cfg["dataset"],
        options=cfg["options"],
        checks=s["checks"],
        hashes=s["hashes"],
    )
    for mode, d in s["arms"].items():
        out[mode] = {k: d[k] for k in ("time", "critical", "aux")}
        out[mode]["japanese"] = {k: d["japanese"][k] for k in SUBSET}
        if mode == "auto":
            for k in ("quality", "kind", "role"):
                out[mode][k] = {
                    v: {metric: counts[metric] for metric in SUBSET}
                    for v, counts in d[k].items()
                    if counts.get("n")
                }
    return out


def totals(summaries, key):
    c = Counter()
    for s in summaries:
        c.update(s[key])
    return dict(c)


def paired(root, names, mode, records):
    """Aggregate matched warning decisions, unreviewed errors, and changes by page."""
    rows = defaultdict(dict)
    for name in names:
        path = root / GROUPS[name][1] / "fields.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["truth"] and r["critical"] == "True":
                    rows[(r["file"], r["field"])][r["arm"]] = r
    by_page = defaultdict(Counter)
    for (doc, _), arms in rows.items():
        a, b = arms["off"], arms[mode]
        assert a["truth"] == b["truth"] and a["original"] == b["original"]
        was = a["warning"] == "True"
        now = b["warning"] == "True"
        good = b["exact"] == "True"
        changed = bool(b["candidate"]) and b["candidate"] != b["original"]
        helpful = b["candidate"] == b["truth"] and not good
        by_page[doc].update(
            dict(
                ok=int(good),
                wrong=int(not good),
                new_warnings_on_error=int(not good and now and not was),
                warnings_lost_on_error=int(not good and was and not now),
                new_warnings_on_correct=int(good and now and not was),
                warnings_lost_on_correct=int(good and was and not now),
                caught=int(now and not good),
                false_alert=int(now and good),
                changed_suggestions=int(changed),
                corrected_candidate=int(helpful),
                wrong_to_wrong=int(changed and not good and not helpful),
                correct_to_wrong=int(good and changed),
                changed_with_warning=int(changed and now),
                helpful_with_warning=int(helpful and now),
                corrected_available=int(
                    helpful
                    and (b["actionable"] == "True" or b["group_actionable"] == "True")
                ),
            )
        )
    changes = {}
    for k in ("wall_ms", "cpu_ms"):
        off = {(r["file"], r["cycle"]): r[k] for r in records["off"]}
        for r in records[mode]:
            delta = r[k] - off[r["file"], r["cycle"]]
            by_page[r["file"]][k] += delta
        changes[k] = round(sum(c[k] for c in by_page.values()) / len(off), 2)
    pages = list(by_page.values())
    sums = Counter()
    for c in pages:
        sums.update(c)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(pages), size=(DRAWS, len(pages)))

    def sampled(k):
        return np.array([c[k] for c in pages])[indices].sum(axis=1)

    def limits(x):
        return [round(float(y), 2) for y in np.percentile(x, [2.5, 97.5])]

    intervals = {
        k: limits(100 * sampled(k) / sampled(den))
        for k, den in [
            ("caught", "wrong"),
            ("false_alert", "ok"),
            ("corrected_candidate", "wrong"),
            ("corrected_available", "wrong"),
        ]
    }
    for k in ("wall_ms", "cpu_ms"):
        intervals["extra_" + k] = limits(sampled(k) / len(records[mode]))
        del sums[k]
    return dict(
        fields=dict(sums), extra_mean_ms=changes, paired_page_bootstrap_95=intervals
    )


def report(root):
    main = ("ledger", "forms")
    report = {
        "bootstrap": {
            "unit": "page",
            "draws": DRAWS,
            "seed": SEED,
            "rates": "percent",
            "time_deltas": "mean ms per page vs off",
        }
    }
    conditions = {}
    pooled = defaultdict(list)
    seen = set()
    for name, (data, folder) in GROUPS.items():
        s, cfg, times = read(root / folder, name)
        check_sources(cfg)
        manifest = json.loads((root / data / "inventory.json").read_bytes())
        if name != "with_table":
            for d in manifest["documents"]:
                if (
                    d["sha256"] in seen
                    or digest(root / data / d["file"]) != d["sha256"]
                ):
                    raise ValueError("Duplicate or modified fixture")
                seen.add(d["sha256"])
        stable = {
            k: v
            for k, v in cfg.items()
            if k not in ("dataset", "options", "rounds", "date_utc")
        }
        if name == "ledger":
            report["environment"] = stable
            base_opts = cfg["options"]
        if name == "with_table":
            stable["weight_hashes"] = dict(cfg["weight_hashes"])
            report["table_model"] = {
                "models/t2/t2.onnx": stable["weight_hashes"].pop("models/t2/t2.onnx")
            }
        if stable != report["environment"] or cfg["options"] != dict(
            base_opts, do_table=name == "with_table"
        ):
            raise ValueError("Configuration varies across runs")
        if name in main:
            for mode in ARMS:
                pooled[mode].extend(times[mode])
        conditions[name] = compact(s, cfg)
    summary = dict(pages=sum(conditions[n]["pages"] for n in main))
    summary["checks"] = totals([conditions[n] for n in main], "checks")
    for mode in ARMS:
        arms = [conditions[n][mode] for n in main]
        summary[mode] = dict(
            time=latency(pooled[mode], report["environment"]["available_logic"]),
            **{k: totals(arms, k) for k in ("critical", "japanese", "aux")},
        )
        if mode != "off":
            pair = paired(root, main, mode, pooled)
            scores = summary[mode]["critical"]
            for item in (
                "wrong",
                "false_alert",
                "caught",
                "corrected_candidate",
                "corrected_available",
            ):
                if pair["fields"][item] != scores[item]:
                    raise ValueError("CSV totals inconsistent")
            summary[mode]["paired"] = pair
            for key in ("quality", "kind", "role"):
                summary[mode][key] = {
                    v: totals([a[key] for a in arms if v in a[key]], v)
                    for v in sorted({v for a in arms for v in a.get(key, {})})
                }
    report["primary"] = summary
    report["studies"] = conditions
    return report


def confirm_repeat(root, previous, current):
    """An exact replay validates consistency but supplies no extra independent examples."""
    if root.samefile(previous):
        raise ValueError("Select separate runs")

    def outputs(path):
        for r in read_lines(path / "results.jsonl"):
            yield (r["file"], r["cycle"], r["arm"], r["sha256"], r["base"], r["review"])

    matches = {}
    pooled = defaultdict(list)
    for name, (_, folder) in GROUPS.items():
        before, config, times = read(previous / folder, name)
        after = current["studies"][name]
        for key, value in current["environment"].items():
            if key == "fingerprint":
                continue
            if key == "weight_hashes" and name == "with_table":
                value = {**value, **current["table_model"]}
            if config.get(key) != value:
                raise ValueError(f"Runs differ in {key} for {name}")
        for key in ("dataset", "rounds", "options"):
            if config[key] != after[key]:
                raise ValueError(f"Different {key} for {name}")
        for key in ("exports.jsonl", "fields.csv"):
            if before["hashes"][key] != after["hashes"][key]:
                raise ValueError(f"Different UX results or field scores for {name}")
        n = 0
        for old, new in zip(
            outputs(previous / folder), outputs(root / folder), strict=True
        ):
            if old != new:
                raise ValueError(f"Changed base or review for {name} {old[:3]}")
            n += 1
        if n != after["pages"] * after["rounds"] * len(ARMS):
            raise ValueError(f"Unexpected execution count for {name}")
        changes = sorted(
            k
            for k, h in config["fingerprint"].items()
            if current["environment"]["fingerprint"].get(k) != h
        )
        matches[name] = dict(
            same_results=n,
            prior_hashes=before["hashes"],
            prior_start_utc=config["date_utc"],
            changed_sources=changes,
            identical_exports_and_field_scores=True,
        )
        if name in ("ledger", "forms"):
            for mode in ARMS:
                pooled[mode].extend(times[mode])
    return dict(
        matches=matches,
        same_results=sum(s["same_results"] for s in matches.values()),
        original_primary_times={
            m: latency(pooled[m], current["environment"]["available_logic"])
            for m in ARMS
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare-to",
        type=Path,
        help="optional first run of the very same images and conditions",
    )
    args = parser.parse_args()
    data = report(args.results.resolve())
    if args.compare_to:
        data["replication"] = confirm_repeat(
            args.results.resolve(), args.compare_to.resolve(), data
        )
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(args.output, data["primary"]["pages"], "primary pages")
