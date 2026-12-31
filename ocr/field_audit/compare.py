"""Compare two evidence runs by source digest and expected field ID, never by OCR row index."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .evaluate import edit, paired_intervals, report_candidate, score_candidate
from .evidence import norm


def historical(truth_file, first, second):
    """Directly compare an archived pre-change run with the final run, including changed grids."""
    truth = json.loads(truth_file.read_text(encoding="utf-8"))
    seen = set()
    counts, legacy, paired = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    with first.open(encoding="utf-8") as old, second.open(encoding="utf-8") as new:
        for old_line, new_line in zip(old, new, strict=True):
            a, b = json.loads(old_line), json.loads(new_line)
            key = b["id"]
            if key in seen or key != a["id"] or a["sha256"] != b["sha256"]:
                raise ValueError("Unmatched or duplicate source")
            seen.add(key)
            label = truth[key]
            if [f["id"] for f in b["fields"]] != list(label["fields"]):
                raise ValueError("Incomplete field comparison")
            for f in b["fields"]:
                value, checked = a["original"].get(f["id"], ("", False))
                g = label["fields"][f["id"]]["text"]
                was = norm(value) == norm(g)
                now = norm(f["candidate"]) == norm(g)
                accepted = f["auto_value"] is not None
                paired[label["pair"]].update(
                    fields=1, accepted=int(accepted), accurate=int(now and accepted), gain=int(now) - int(was)
                )
                for subset in ("all", label["version"], "kind_" + f["kind"]):
                    score_candidate(legacy[subset], g, value, checked, f["kind"])
                    counts[subset].update(
                        fields=1,
                        exact=int(now),
                        old_exact=int(was),
                        corrected=int(now and not was),
                        regressed=int(was and not now),
                        corrected_accepted=int(accepted and now and not was),
                        regressed_accepted=int(accepted and was and not now),
                        previously_unflagged_wrong_held=int(
                            not was and not checked and not accepted and bool(value)
                        ),
                    )
    if seen != set(truth):
        raise ValueError("Missing historical comparison rows")
    return dict(
        pair_intervals=paired_intervals(paired),
        **{k: dict(**v, legacy=report_candidate(legacy[k])) for k, v in counts.items()},
    )


def compare(truth_file, first, second, differences):
    truth = json.loads(truth_file.read_text(encoding="utf-8"))
    totals = Counter()
    seen = set()
    distances = []
    with (
        first.open(encoding="utf-8") as left,
        second.open(encoding="utf-8") as right,
        differences.open("w", encoding="utf-8") as detail,
    ):
        for line_a, line_b in zip(left, right, strict=True):
            a, b = json.loads(line_a), json.loads(line_b)
            doc = a["id"]
            if doc != b["id"] or doc in seen or a["sha256"] != b["sha256"]:
                raise ValueError("Page alignment or digest mismatch")
            seen.add(doc)
            others = {f["id"]: f for f in b["fields"]}
            ref = truth[doc]["fields"]
            if (
                len(others) != len(b["fields"])
                or set(others) != set(ref)
                or [f["id"] for f in a["fields"]] != list(ref)
            ):
                raise ValueError("Incomplete or duplicate field IDs")
            for field_a in a["fields"]:
                key = field_a["id"]
                r = others[key]
                g = ref[key]["text"]
                if field_a["box"] != r["box"]:
                    raise ValueError("Expected field geometry mismatch")
                lp, rp = field_a["candidate"], r["candidate"]
                la, ra = field_a["auto_value"], r["auto_value"]
                diff = dict(
                    source=field_a["source_text"] != r["source_text"],
                    candidate=lp != rp,
                    deletion=edit(g, lp)["delete"] != edit(g, rp)["delete"],
                    status=field_a["status"] != r["status"],
                    missing=(field_a["status"] == "未検出") != (r["status"] == "未検出"),
                    unknown=(field_a["status"] in ("読取不能", "部分不明"))
                    != (r["status"] in ("読取不能", "部分不明")),
                    interval=field_a["count_range"] != r["count_range"],
                    adopted=(la is None) != (ra is None),
                    newly_accepted=la is None and ra is not None,
                    newly_accepted_wrong=la is None and ra is not None and norm(ra) != norm(g),
                    now_held=la is not None and ra is None,
                    wrong_now_held=la is not None and ra is None and norm(la) != norm(g),
                    values=la != ra,
                    both_adopted_disagree=bool(la and ra and la != ra),
                    candidate_improved=norm(lp) != norm(g) == norm(rp),
                    candidate_regressed=norm(lp) == norm(g) != norm(rp),
                )
                boxes_a = [v["box"] for v in field_a["candidates"]]
                boxes_b = [v["box"] for v in r["candidates"]]
                if len(boxes_a) != len(boxes_b):
                    diff["line_count"] = True
                elif boxes_a:
                    d = float(np.max(abs(np.asarray(boxes_a) - np.asarray(boxes_b))))
                    distances.append(d)
                    diff["box_over_one_pixel"] = d > 1.0
                if any(diff.values()):
                    detail.write(
                        json.dumps(
                            dict(
                                id=doc,
                                field=key,
                                diffs=[k for k, v in diff.items() if v],
                                original=lp,
                                compared=rp,
                                status_a=field_a["status"],
                                status_b=r["status"],
                                accepted_a=la,
                                accepted_b=ra,
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                totals.update(fields=1, **{k: int(v) for k, v in diff.items()})
    if seen != set(truth):
        raise ValueError("Unmatched population")
    return dict(
        totals,
        pages=len(seen),
        comparable_boxes=len(distances),
        max_corner_delta_p95=round(float(np.quantile(distances, 0.95)), 3) if distances else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("truth", type=Path)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--historical", action="store_true")
    args = p.parse_args()
    result = (
        historical(args.truth, args.a, args.b)
        if args.historical
        else compare(args.truth, args.a, args.b, args.out.with_suffix(".diff.jsonl"))
    )
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in result["all"].items() if k != "legacy"} if args.historical else result)
