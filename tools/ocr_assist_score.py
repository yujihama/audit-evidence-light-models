"""Score AFTER inference and UI export verification. No truth is read by the demo."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import unicodedata

from rapidfuzz.distance import Levenshtein

ARMS = ("off", "auto", "declared")


def normalized(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def read_lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def rect(quad):
    xs, ys = zip(*quad)
    return min(xs), min(ys), max(xs), max(ys)


def overlap(a, b):
    x, y, r, d = a
    lft, top, u, v = b
    return (
        max(0, min(r, u) - max(x, lft))
        * max(0, min(d, v) - max(y, top))
        / max(1, min(area(a), area(b)))
    )


def locate(fields, box):
    # Ground-truth coordinates are used only at scoring. No matching by string or confidence.
    x, y = center(box)
    return next(
        (
            f["id"]
            for f in fields
            if f["box"][0] <= x < f["box"][2] and f["box"][1] <= y < f["box"][3]
        ),
        None,
    )


def order(box, rotation):
    x, y = center(box)
    return (x, y, -x, -y)[rotation // 90]


def group(page, result, export):
    slots = page["fields"]
    lines = defaultdict(list)
    touched = set()
    alerted = set()
    suggestions = defaultdict(list)
    aux = Counter()
    for row in export:
        pieces = row.get("pieces")
        if pieces:
            for piece in pieces:
                box = tuple(piece["box"])
                fid = locate(slots, box)
                if fid is not None:
                    lines[fid].append(
                        (order(box, page["rotation"]), piece["text"], row["index"])
                    )
                if piece["text"]:
                    touched.update(f["id"] for f in slots if overlap(f["box"], box) > 0.22)
            continue
        idx = row["index"]
        line = result["lines"][idx] if idx is not None else None
        box = tuple(row["box"]) if row.get("box") else rect(line["box"])
        fid = locate(slots, box)
        if fid is not None:
            lines[fid].append((order(box, page["rotation"]), row["text"], idx))
        impacted = {f["id"] for f in slots if overlap(f["box"], box) > 0.22}
        if row["text"]:
            touched.update(impacted)
        if line and (line.get("check") or line.get("has_unknown")):
            alerted.update(impacted)
            if fid is not None:
                alerted.add(fid)
            aux["baseline_warnings"] += 1
    assist = result.get("assist")
    if assist:
        # Count a warning only if it appears in the main review list. Skips do not count.
        alerted.clear()
        for item in assist["items"]:
            regions = item.get("pieces") or [item]
            hits = set()
            for part in regions:
                box = part["box"]
                fid = locate(slots, box)
                if fid is not None:
                    suggestions[fid].append(
                        (order(box, page["rotation"]), part["candidate"], item)
                    )
                    hits.add(fid)
                if item["needs_review"]:
                    hits.update(f["id"] for f in slots if overlap(f["box"], box) > 0.22)
            if item["needs_review"]:
                alerted.update(hits)
                aux["warning_cards"] += 1
                if not hits:
                    aux["outside_inventory"] += 1
        aux.update(
            {"review_items": len(assist["items"]), "read_regions": assist["crops"]}
        )
    return lines, touched, alerted, suggestions, aux


def field_rows(page, answer, result, export):
    lines, touched, alerts, suggestions, counts = group(page, result, export["rows"])
    actions = {a["id"]: a for a in export["actions"]}
    truth_by_id = {f["id"]: normalized(f["text"]) for f in answer["fields"]}
    # A correct fragment of a joined line is useful only if the ENTIRE selectable
    # rewrite is correct, in reading order, with no other source text removed.
    good_groups = set()
    for item in result.get("assist", {}).get("items", []):
        parts = item.get("pieces")
        approval = actions.get(item["id"])
        if not parts or not approval:
            continue
        ids = [locate(page["fields"], p["box"]) for p in parts]
        if None in ids or len(set(ids)) != len(ids):
            continue
        if any(len(suggestions[fid]) != 1 for fid in ids):
            continue
        expected = [truth_by_id[fid] for fid in ids]
        removed = {o[2] for fid in ids for o in lines[fid]}
        if (
            removed == set(approval["removed"])
            and [normalized(p["candidate"]) for p in parts] == expected
            and normalized(approval["text"]) == "".join(expected)
        ):
            good_groups.add(item["id"])
    counts["tested_actions"] = len(actions)
    counts["correct_group_actions"] = len(good_groups)
    kinds = {f["id"]: f["kind"] for f in page["fields"]}
    rows = {}
    for f in answer["fields"]:
        fid = f["id"]
        raw = sorted(lines[fid])
        fields = sorted(suggestions[fid], key=lambda o: o[0])
        original = normalized("".join(o[1] for o in raw))
        candidate = normalized("".join(o[1] for o in fields))
        truth = normalized(f["text"])
        p = fields[0][2] if len(fields) == 1 else None
        # Directly actionable corrections exclude multi-column and ambiguous fragments.
        actionable = bool(
            p
            and p["id"] in actions
            and not p.get("pieces")
            and {o[2] for o in raw} == set(p["line_ids"] + p["duplicate_ids"])
        )
        edits = Counter(op.tag for op in Levenshtein.editops(truth, original))
        rows[fid] = dict(
            kind=kinds[fid],
            role=f["role"],
            critical=f["critical"],
            truth=truth,
            original=original,
            candidate=candidate,
            status="|".join(o[2]["status"] for o in fields),
            exact=original == truth,
            found=bool(raw),
            touched=fid in touched,
            warning=fid in alerts,
            selected=bool(fields),
            actionable=actionable,
            group_actionable=bool(p and p["id"] in good_groups),
            delete=edits["delete"],
            insert=edits["insert"],
            replace=edits["replace"],
        )
    return rows, counts


def stats(rows):
    c = Counter()
    for row in rows:
        gt, txt, alt = row["truth"], row["original"], row["candidate"]
        if not gt:
            c["blank_controls"] += 1
            c["blank_text"] += int(bool(txt))
            c["blank_warning"] += int(row["warning"])
            c["blank_possible"] += int("空欄の可能性" in row["status"])
            c["blank_suggestion"] += int(bool(alt))
            continue
        good = row["exact"]
        missed = not row["found"]
        hidden = missed and not row["touched"]
        warned = row["warning"]
        correct = alt == gt
        wrong = not good
        flag = wrong and warned
        helpful = correct and wrong
        n = dict(
            n=1,
            exact=good,
            wrong=wrong,
            wrong_detected=wrong and not missed,
            no_line=missed,
            no_overlap=hidden,
            unassigned_overlapping=missed and row["touched"],
            wrong_same_length=wrong and len(txt) == len(gt),
            count_match=len(txt) == len(gt),
            truth_characters=len(gt),
            deletions=row["delete"],
            insertions=row["insert"],
            substitutions=row["replace"],
            deleted_detected=row["delete"] if not missed else 0,
            fields_with_deletion=bool(row["delete"]),
            warning=warned,
            caught=flag,
            false_alert=good and warned,
            unflagged=wrong and not warned,
            missed_caught=missed and warned,
            wrong_detected_caught=wrong and not missed and warned,
            wrong_same_length_caught=wrong and len(txt) == len(gt) and warned,
            hidden_caught=hidden and warned,
            deleted_caught=bool(row["delete"]) and warned,
            selected=row["selected"],
            candidates=bool(alt),
            candidate_exact=correct,
            wrong_with_candidate=wrong and bool(alt),
            corrected_candidate=helpful,
            corrected_visible=helpful and warned,
            corrected_actionable=helpful and row["actionable"],
            corrected_group=helpful and row["group_actionable"],
            corrected_available=helpful
            and (row["actionable"] or row["group_actionable"]),
            hidden_candidate=hidden and correct,
            missed_candidate=missed and correct,
            correct_at_risk=good and bool(alt) and not correct,
            offered=row["actionable"],
            offered_correct=row["actionable"] and correct,
            improved=good and not row["off_exact"],
            worsened=wrong and row["off_exact"],
        )
        c.update({k: int(v) for k, v in n.items()})
    return dict(c)


def latency(records, logical):
    def distribution(key):
        x = sorted(o[key] for o in records)
        return dict(
            mean=round(mean(x), 2),
            median=round(median(x), 2),
            p95=round(x[math.ceil(0.95 * len(x)) - 1], 2),
        )

    cores = sum(r["cpu_ms"] for r in records) / sum(r["wall_ms"] for r in records)
    return dict(
        runs=len(records),
        wall_ms=distribution("wall_ms"),
        process_cpu_ms=distribution("cpu_ms"),
        review_ms=distribution("assist_ms"),
        active_cores=round(cores, 3),
        percent_of_available=round(100 * cores / logical, 2),
    )


def summarize(data, results):
    cfg = json.loads((results / "freeze.json").read_bytes())
    for key in ("inventory", "truth"):
        if (
            cfg["dataset"][key]
            != sha256((data / (key + ".json")).read_bytes()).hexdigest()
        ):
            raise ValueError("Fixture manifest changed")
    inventory = json.loads((data / "inventory.json").read_bytes())["documents"]
    answers = {
        o["file"]: o
        for o in json.loads((data / "truth.json").read_bytes())["documents"]
    }
    exports = {(o["file"], o["arm"]): o for o in read_lines(results / "exports.jsonl")}
    records = list(read_lines(results / "results.jsonl"))
    first = {(r["file"], r["arm"]): r for r in records if r["cycle"] == 0}
    assert (
        len(records)
        == len(inventory) * len(ARMS) * cfg["rounds"]
        == len({(o["file"], o["cycle"], o["arm"]) for o in records})
    )
    assert len(first) == len(exports) == len(inventory) * len(ARMS)
    assert set(answers) == {o["file"] for o in inventory}
    out = []
    aux = {a: Counter() for a in ARMS}
    checks = Counter()
    for doc in inventory:
        name = doc["file"]
        page = doc["pages"][0]
        answer = answers[name]
        for arm in ARMS:
            all_runs = [o for o in records if o["file"] == name and o["arm"] == arm]
            f = first[name, arm]
            assert all(o["sha256"] == doc["sha256"] for o in all_runs)
            checks["base_differences"] += int(first[name, "off"]["base"] != f["base"])
            checks["output_differences"] += int(
                exports[name, "off"]["hash"] != exports[name, arm]["hash"]
            )
            checks["repeat_base_differences"] += sum(
                o["base"] != f["base"] for o in all_runs
            )
            checks["repeat_assist_differences"] += sum(
                o["review"] != f["review"] for o in all_runs
            )
            rows, extra = field_rows(page, answer, f["result"], exports[name, arm])
            aux[arm].update(extra)
            if arm == "off":
                baseline = rows
            else:
                checks["rotation_errors"] += int(
                    f["result"]["assist"]["rotation"] != page["rotation"]
                )
            for fid, row in rows.items():
                out.append(
                    dict(
                        arm=arm,
                        file=name,
                        field=fid,
                        quality=answer["quality"],
                        layout=answer["layout"],
                        grid=answer["grid"],
                        rotation=page["rotation"],
                        off_exact=baseline[fid]["exact"],
                        **row,
                    )
                )
    with (results / "fields.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    report = dict(
        pages=len(inventory),
        checks=dict(checks),
        logical=cfg["available_logic"],
        arms={},
    )
    for arm in ARMS:
        sample = [o for o in out if o["arm"] == arm]
        critical = [o for o in sample if o["critical"]]
        splits = {
            k: {
                v: stats(row for row in critical if row[k] == v)
                for v in sorted({o[k] for o in critical})
            }
            for k in ["quality", "kind", "role"]
        }
        report["arms"][arm] = dict(
            time=latency(
                [o for o in records if o["arm"] == arm], cfg["available_logic"]
            ),
            critical=stats(critical),
            japanese=stats(o for o in sample if not o["critical"]),
            aux=dict(aux[arm]),
            **splits,
        )
    report["hashes"] = {
        name: sha256((results / name).read_bytes()).hexdigest()
        for name in ("freeze.json", "results.jsonl", "exports.jsonl", "fields.csv")
    }
    (results / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(report["checks"])
    for key, d in report["arms"].items():
        print(key, d["critical"], d["time"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    summarize(a.data, a.results)
