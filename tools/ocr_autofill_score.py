"""Post-run scoring for --verify-edits, after browser text has been exported.

Use the same field assignment as the review-only benchmark. The unit of success
is the complete exported field, including every retained fragment. Count a
wrong-to-wrong rewrite as an error even when it reduces edit distance.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from ocr_assist_score import (
    field_rows,
    latency,
    locate,
    normalized,
    order,
    read_lines,
    rect,
    stats,
)

ARMS = ("review", "auto", "declared")


def sha(path):
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_overlap(fresh, previous):
    def keys(directory):
        for file in directory.rglob("inventory.json"):
            if (file.parent / "generation.json").exists():
                for doc in json.loads(file.read_bytes())["documents"]:
                    yield doc["sha256"]

    tested = list(keys(fresh))
    old = {h for directory in previous for h in keys(directory)}
    if not tested or len(set(tested)) != len(tested) or set(tested) & old:
        raise ValueError("Missing or overlapping test pages")
    return dict(
        pages=len(tested),
        compared_unique=len(old),
        duplicates=0,
        sha256=sha256("\n".join(sorted(tested)).encode()).hexdigest(),
    )


def original_text(page, result):
    # An independent copy of the assignment on the unedited lines. The exported
    # rows must have exactly the same indices: no insertions or deleted lines.
    raw = defaultdict(list)
    for j, line in enumerate(result["lines"]):
        box = rect(line["box"])
        k = locate(page["fields"], box)
        raw[k].append((order(box, page["rotation"]), line["text"], j))
    return {k: normalized("".join(o[1] for o in sorted(raw[k]))) for k in raw}


def check_edit(name, answer, page, result, edit, before, after, touched):
    item = next(i for i in result["assist"]["items"] if i["id"] == edit["id"])
    assert edit["text"] == item["candidate"] == item["auto_value"]
    assert item["verification"]["passed"] and not item["needs_review"]
    slots = page["fields"]
    act = item["verification"].get("auto_action")
    if act == "spanning_split" and edit.get("pieces"):
        piece_states = []
        for p in edit["pieces"]:
            pfid = locate(slots, tuple(p["box"]))
            if pfid is None:
                continue
            truth = after[pfid]["truth"]
            old = before.get(pfid, "")
            new = after[pfid]["original"]
            st = (
                "corrected"
                if (new == truth and old != truth)
                else "regressed"
                if (old == truth and new != truth)
                else "still_wrong"
                if new != truth
                else "unchanged"
            )
            piece_states.append((pfid, st, old, new, truth))
        states = {s for _, s, *_ in piece_states}
        if "regressed" in states:
            state = "regressed"
        elif "still_wrong" in states:
            state = "still_wrong"
        elif "corrected" in states:
            state = "corrected"
        elif piece_states:
            state = "unchanged"
        else:
            state = "unscored"
        fid = piece_states[0][0] if piece_states else None
        old = " | ".join(f"{o}" for _, _, o, _, _ in piece_states)
        new = " | ".join(f"{n}" for _, _, _, n, _ in piece_states)
        truth = " | ".join(f"{t}" for _, _, _, _, t in piece_states)
        crit = any(after[pf]["critical"] for pf, *_ in piece_states)
        return dict(
            file=name,
            quality=answer["quality"],
            rotation=page["rotation"],
            field=fid,
            kind="spanning_split",
            role="spanning",
            critical=crit,
            state=state,
            truth=truth,
            before=old,
            after=new,
            source=item["source"],
            value=edit["text"],
            box=item["box"],
            verification=item["verification"],
        )
    if act == "missing_add":
        assert item["line_ids"] == []
        fid = locate(slots, tuple(item["box"]))
    else:
        assert item["line_ids"] and "".join(result["lines"][i]["text"] for i in item["line_ids"]) == item["source"]
        fid = locate(slots, tuple(item["box"]))
    truth = after[fid]["truth"] if fid is not None else None
    old = before.get(fid, "")
    new = after[fid]["original"] if fid is not None else None
    if fid is None or touched[fid] != 1:
        state = "unscored"
    elif new == truth and old != truth:
        state = "corrected"
    elif old == truth and new != truth:
        state = "regressed"
    elif new != truth:
        state = "still_wrong"
    else:
        state = "unchanged"
    return dict(
        file=name,
        quality=answer["quality"],
        rotation=page["rotation"],
        field=fid,
        kind=after[fid]["kind"] if fid is not None else None,
        role=after[fid]["role"] if fid is not None else None,
        critical=after[fid]["critical"] if fid is not None else None,
        state=state,
        truth=truth,
        before=old,
        after=new,
        source=item["source"],
        value=edit["text"],
        box=item["box"],
        verification=item["verification"],
    )


def summarize(data, output):
    cfg = json.loads((output / "freeze.json").read_bytes())
    decisions = cfg["decisions"]
    assert set(decisions) == set(ARMS)
    for arm in ARMS:
        assert decisions[arm] == dict(assist=True, auto_apply=arm != "review")
    for key in ("inventory", "truth"):
        assert sha(data / (key + ".json")) == cfg["dataset"][key]
    inventory = {
        doc["file"]: doc
        for doc in json.loads((data / "inventory.json").read_bytes())["documents"]
    }
    answers = {
        doc["file"]: doc
        for doc in json.loads((data / "truth.json").read_bytes())["documents"]
    }
    assert (
        inventory.keys() == answers.keys() and len(inventory) == cfg["dataset"]["count"]
    )
    exports = {
        (row["file"], row["arm"]): row for row in read_lines(output / "exports.jsonl")
    }
    assert len(exports) == len(ARMS) * len(inventory)
    times = defaultdict(list)
    traces = defaultdict(set)
    missing = {
        (name, arm, cycle)
        for name in inventory
        for arm in ARMS
        for cycle in range(cfg["rounds"])
    }
    rows = {a: [] for a in ARMS}
    counts = {a: Counter() for a in ARMS}
    events = {a: [] for a in ARMS}
    paired = Counter()
    for (cycle, name), runs in groupby(
        read_lines(output / "results.jsonl"), key=lambda r: (r["cycle"], r["file"])
    ):
        doc = inventory[name]
        group = list(runs)
        assert len(group) == len(ARMS) and {r["arm"] for r in group} == set(ARMS)
        assert len({r["base"] for r in group}) == 1, (
            "whole-page OCR differs between arms"
        )
        for r in group:
            arm = r["arm"]
            missing.remove((name, arm, cycle))
            assert r["sha256"] == doc["sha256"]
            times[arm].append({k: r[k] for k in ("wall_ms", "cpu_ms", "assist_ms")})
            traces[name, arm].add((r["base"], r["review"]))
        if cycle:
            continue
        page = doc["pages"][0]
        answer = answers[name]
        results = {r["arm"]: r["result"] for r in group}
        raw = original_text(page, results["review"])

        def hypotheses(a):
            return [
                (
                    i["id"],
                    i["box"],
                    i["source"],
                    i["candidate"],
                    i["status"],
                    i["action"],
                )
                for i in results[a]["assist"]["items"]
            ]

        assert hypotheses("review") == hypotheses("auto"), (
            "auto-apply changed proposal generation"
        )
        paired["same_candidates"] += 1
        for arm in ARMS:
            result = results[arm]
            report = result["assist"]
            export = exports[name, arm]
            applied = export["applied"]
            assert len(applied) == report["auto_applied"]
            assert arm != "review" or not applied
            removed_indices = {
                lid
                for x in applied
                if x.get("action") != "missing_add"
                for lid in x.get("line_ids", ())
                if lid != min(x["line_ids"])
            }
            expected_indices = [
                i for i in range(len(result["lines"])) if i not in removed_indices
            ] + [None] * sum(1 for x in applied if x.get("action") == "missing_add")
            assert [r["index"] for r in export["rows"]] == expected_indices
            assert "\n".join(r["text"] for r in export["rows"]) == report["text"]
            assert sha256(report["text"].encode()).hexdigest() == export["hash"]
            fields, aux = field_rows(page, answer, result, export)
            counts[arm].update(aux)
            counts[arm]["pages_with_edits"] += bool(applied)
            counts[arm]["review_cards"] += report["needs_review"]
            hits = Counter()
            for x in applied:
                if x.get("pieces"):
                    for p in x["pieces"]:
                        pfid = locate(page["fields"], tuple(p["box"]))
                        if pfid is not None:
                            hits[pfid] += 1
                else:
                    loc_b = tuple(x["box"]) if x.get("box") else rect(result["lines"][x["index"]]["box"])
                    lfid = locate(page["fields"], loc_b)
                    if lfid is not None:
                        hits[lfid] += 1
            for edit in applied:
                events[arm].append(
                    check_edit(name, answer, page, result, edit, raw, fields, hits)
                )
            for fid, row in fields.items():
                before = raw.get(fid, "")
                row.update(
                    off_exact=before == row["truth"],
                    quality=answer["quality"],
                    rotation=page["rotation"],
                )
                assert (row["original"] == before) or hits[fid]
                if (
                    before != row["original"]
                    and row["truth"]
                    and row["critical"]
                    and not row["off_exact"]
                    and not row["exact"]
                ):
                    counts[arm]["critical_wrong_to_wrong"] += 1
                rows[arm].append(row)
    assert not missing and len(traces) == len(inventory) * len(ARMS)
    paired["identical_repeats"] = sum(len(t) == 1 for t in traces.values())
    paired["page_arms"] = len(traces)
    paired["base_identical_pages"] = len(inventory)
    paired["cycles"] = cfg["rounds"]
    report = dict(
        pages=len(inventory),
        paired=paired,
        arms={},
        hashes={
            file: sha(output / file)
            for file in ("freeze.json", "results.jsonl", "exports.jsonl")
        },
    )
    for arm in ARMS:
        important = [row for row in rows[arm] if row["critical"]]
        edit_counts = Counter(e["state"] for e in events[arm])
        assert sum(edit_counts.values()) == len(events[arm])
        report["arms"][arm] = dict(
            timing=latency(times[arm], cfg["available_logic"]),
            all_fields=stats(rows[arm]),
            critical=stats(important),
            counts=counts[arm],
            edits=edit_counts,
            rules=Counter(e["verification"]["rule"] for e in events[arm]),
            critical_by={
                key: {
                    k: stats(r for r in important if r[key] == k)
                    for k in sorted({r[key] for r in important})
                }
                for key in ("quality", "rotation", "role", "kind")
            },
        )
    for file, value in [("auto_events", events), ("auto_report", report)]:
        (output / (file + ".json")).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    rep = summarize(args.data, args.results)
    print(rep["paired"])
    for arm, a in rep["arms"].items():
        c = a["critical"]
        print(arm, c["exact"], "/", c["n"], a["edits"], a["timing"]["wall_ms"])
