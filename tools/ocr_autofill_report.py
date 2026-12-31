"""Summarize paired runs *after* export and independent field scoring.

The main estimate counts each page exactly once for accuracy and time. A second
pass reports the measured latency over all timed cycles by dataset. Extra table
runs on reused pages are deliberately outside of the main denominator.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from ocr_assist_bench import fingerprint
from ocr_assist_score import latency
from ocr_autofill_score import ARMS, sha, check_no_overlap

SETS = ("blind", "voucher", "transfer", "dense", "boundary")
RUNTIME = (
    "cpu",
    "platform",
    "python",
    "cv",
    "ort",
    "available_logic",
    "physical",
    "det_threads",
    "read_threads",
    "seal_threads",
    "assist_threads",
    "batch_parallel",
    "sub_parallel",
    "cv_threads",
    "affinity",
    "weight_hashes",
    "readers",
    "jp",
    "orders",
    "decisions",
)
SCORES = (
    "all_fields",
    "critical",
    "counts",
    "edits",
    "rules",
    "critical_edits",
    "rule_outcomes",
)


def read(root, name, source):
    folder = root / name
    report = json.loads((folder / "auto_report.json").read_bytes())
    config = json.loads((folder / "freeze.json").read_bytes())
    events = json.loads((folder / "auto_events.json").read_bytes())
    assert config["fingerprint"] == source, "Scored code has changed"
    for file, digest in report["hashes"].items():
        assert digest == sha(folder / file), (file, "changed since scoring")
    n = report["pages"]
    paired = report["paired"]
    assert paired["base_identical_pages"] == paired["same_candidates"] == n
    assert paired["identical_repeats"] == paired["page_arms"] == n * len(ARMS)
    assert config["rounds"] == paired["cycles"]
    records = defaultdict(dict)
    first_pass = {}
    with (folder / "results.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            key = (r["sha256"], r["cycle"])
            assert key not in records[r["arm"]]
            # The runner stores full page data once, then just timing and digests.
            identity = r["sha256"], r["arm"]
            trace = r["base"], r["review"]
            if r["cycle"] == 0:
                a = r["result"]["assist"]
                assert a["state"] in ("done", "empty") and not a.get("errors")
                assert a["auto_enabled"] == (r["arm"] != "review")
                assert a["auto_policy"] == "print-consensus-4"
                first_pass[identity] = trace
            else:
                assert 0 < r["cycle"] < config["rounds"]
                assert first_pass[identity] == trace, "Result changed across rounds"
            records[r["arm"]][key] = {
                k: r[k] for k in ("wall_ms", "cpu_ms", "assist_ms")
            }
    keys = set(records["review"])
    assert len(keys) == n * config["rounds"]
    assert len(set(c for _, c in keys)) == config["rounds"]
    assert len(set(h for h, _ in keys)) == n
    for arm in ARMS:
        assert set(records[arm]) == keys
        dest = report["arms"][arm]
        assert dest["timing"] == latency(
            list(records[arm].values()), config["available_logic"]
        )
        assert dest["edits"] == Counter(e["state"] for e in events[arm])
        assert dest["rules"] == Counter(e["verification"]["rule"] for e in events[arm])
        for group in ("critical", "all_fields"):
            s = dest[group]
            prev = report["arms"]["review"][group]
            assert s["exact"] + s["wrong"] == s["n"] == prev["n"]
            assert s["no_line"] <= prev["no_line"]
            assert s["exact"] - prev["exact"] == s["improved"] - s["worsened"]
            assert s["caught"] + s["unflagged"] == s["wrong"]
        # Only generated cases are scored. Keep the before/after evidence with
        # the report so every automatic edit can be checked without the raw logs.
        dest["changes"] = [
            dict(
                file=e["file"],
                field=e["field"],
                box=e["box"],
                kind=e["kind"],
                before=e["before"],
                after=e["after"],
                truth=e["truth"],
                rule=e["verification"]["rule"],
                state=e["state"],
            )
            for e in events[arm]
        ]
        dest["critical_edits"] = dict(
            Counter(e["state"] for e in events[arm] if e["critical"])
        )
        dest["rule_outcomes"] = dict(
            Counter(e["verification"]["rule"] + "." + e["state"] for e in events[arm])
        )
    report["hashes"].update(
        {f: sha(folder / f) for f in ("auto_events.json", "auto_report.json")}
    )
    report["auto_minus_review_ms"] = extra_time(records)
    return report, config, records


def extra_time(records):
    """Pair each measurement to its own page and cycle. Signed differences are intentional."""
    baseline = records["review"]
    output = {}
    for key in ("wall_ms", "cpu_ms", "assist_ms"):
        delta = [records["auto"][k][key] - v[key] for k, v in baseline.items()]
        output[key] = dict(mean=round(mean(delta), 3), median=round(median(delta), 3))
    return output


def aggregate(data, members, logical):
    n = sum(data[k][0]["pages"] for k in members)
    arm_data = {}
    per_page = defaultdict(dict)
    for arm in ARMS:
        by_kind = defaultdict(Counter)
        scores = defaultdict(Counter)
        first = []
        seen = set()
        for name in members:
            report, _, timings = data[name]
            a = report["arms"][arm]
            for kind, counts in a["critical_by"]["kind"].items():
                by_kind[kind].update(counts)
            cycle = min(c for _, c in timings[arm])
            for (digest, c), t in timings[arm].items():
                if c == cycle:
                    assert digest not in seen, "Repeated page in aggregate"
                    seen.add(digest)
                    first.append(t)
                    per_page[arm][digest] = t
            for group in SCORES:
                scores[group].update(a[group])
        assert len(first) == n
        for metric in (
            "n",
            "exact",
            "wrong",
            "corrected_candidate",
            "improved",
            "worsened",
            "no_line",
        ):
            assert (
                sum(u[metric] for u in by_kind.values()) == scores["critical"][metric]
            )
        arm_data[arm] = dict(
            **scores, critical_by_kind=by_kind, timing=latency(first, logical)
        )
    return dict(
        pages=n, arms=arm_data, sets=members, auto_minus_review_ms=extra_time(per_page)
    )


def combined(root, inputs=None, previous=()):
    if previous and not inputs:
        raise ValueError(
            "Specify the new input directory when checking against older inputs"
        )
    overlap = (
        check_no_overlap(inputs, previous)
        if inputs
        else json.loads((root / "overlap.json").read_bytes())
    )
    source = fingerprint()
    names = list(SETS)
    if (root / "with-table").exists():
        names.append("with-table")
    data = {name: read(root, name, source) for name in names}
    ref = data[SETS[0]][1]
    logical = ref["available_logic"]
    settings = {k: ref[k] for k in RUNTIME}
    groups = {"main_forms": SETS[:2], "all_unique": SETS}
    summary = {
        name: aggregate(data, subset, logical) for name, subset in groups.items()
    }
    hashes = sorted({h for name in SETS for h, _ in data[name][2]["review"]})
    assert overlap["pages"] == summary["all_unique"]["pages"] == len(hashes)
    assert overlap["duplicates"] == 0
    assert overlap["sha256"] == sha256("\n".join(hashes).encode()).hexdigest()
    runs = {}
    for name, (report, cfg, records) in data.items():
        table = name == "with-table"
        extra_models = {
            k: v
            for k, v in cfg["weight_hashes"].items()
            if k not in ref["weight_hashes"]
        }
        if table:
            assert set(extra_models) == {"models/t2/t2.onnx"}
        else:
            assert not extra_models
        assert {k: cfg[k] for k in RUNTIME} == dict(
            settings, weight_hashes={**ref["weight_hashes"], **extra_models}
        )
        report["additional_models"] = extra_models
        assert cfg["options"] == dict(ref["options"], do_table=table)
        if table:
            assert cfg["dataset"] == ref["dataset"]
            assert {h for h, c in records["review"]} == {
                h for h, c in data["blind"][2]["review"]
            }
        else:
            assert cfg["dataset"]["count"] == report["pages"]
        for arm in ARMS:
            part = report["arms"][arm]
            del part["critical_by"]
        runs[name] = dict(**report, options=cfg["options"], dataset=cfg["dataset"])
    return dict(
        policy="print-consensus-4",
        runtime=settings,
        overlap=overlap,
        generation_and_inference=source,
        scoring={
            k: sha(Path(__file__).with_name(k))
            for k in ("ocr_autofill_report.py", "ocr_autofill_score.py")
        },
        summary=summary,
        runs=runs,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--inputs", type=Path, help="Recheck hashes of the new test pages")
    ap.add_argument(
        "--previous",
        type=Path,
        action="append",
        default=[],
        help="Previous synthetic data root to exclude (repeatable)",
    )
    args = ap.parse_args()
    report = combined(args.runs, args.inputs, args.previous)
    args.destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for name, row in (*report["runs"].items(), *report["summary"].items()):
        for mode, arm in row["arms"].items():
            s = arm["critical"]
            print(
                name,
                mode,
                row["pages"],
                f"{s['exact']}/{s['n']}",
                dict(arm["edits"]),
                arm["timing"]["wall_ms"]["mean"],
            )
