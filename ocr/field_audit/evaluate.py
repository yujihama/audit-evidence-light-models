"""Offline metrics. Truth never participates in inference, ranking or filtering."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import regex
from rapidfuzz.distance import Levenshtein

from .decision import decide
from .evidence import bounds, norm
from .image import MODEL
from .observe import UNKNOWN
from .pair_check import LABELS, groups as glyph_groups
from .provenance import digest
from .risk import Risk, image_count


def ratio(n, d):
    return round(n / d, 7) if d else None


def wilson(n, d):
    if not d:
        return None
    z = 1.959964
    mean = n / d
    center = (mean + z * z / (2 * d)) / (1 + z * z / d)
    delta = z * math.sqrt(mean * (1 - mean) / d + z * z / (4 * d * d)) / (1 + z * z / d)
    return [round(max(0.0, center - delta), 7), round(min(1.0, center + delta), 7)]


def amount_digits(s):
    return "".join(c for c in norm(s) if c.isdigit() or c in "-+")


def known(s):
    return "".join(c for c in s if c not in UNKNOWN)


def raw_len(s):
    return len(regex.findall(r"\X", "".join(s.split())))


def edit(truth, predicted):
    return Counter(op.tag for op in Levenshtein.editops(norm(truth), norm(predicted)))


def score_candidate(tot, truth, value, check, kind):
    g, p = norm(truth), norm(value)
    ops = edit(g, p)
    short = bool(ops["delete"])
    n = len(known(p))
    tot.update(
        fields=1,
        nonempty=int(bool(g)),
        exact=int(p == g),
        raw_exact=int(value == truth),
        length_exact=int(len(g) == n),
        same_length_wrong=int(len(g) == n and g != p),
        graphemes_ref=raw_len(truth),
        graphemes_pred=raw_len(known(value)),
        n_ref=len(g),
        n_pred=n,
        D=ops["delete"],
        I=ops["insert"],
        S=ops["replace"],
        D_fields=int(short),
        silent_D=int(short and not check),
        missed_nonempty=int(bool(g) and not p),
        blank_output=int(not g and bool(p)),
        nonempty_unflagged=int(bool(p) and not check),
        nonempty_unflagged_wrong=int(bool(p) and not check and p != g),
        nonempty_silent_D=int(bool(p) and short and not check),
        wrong_accepted=int(not check and p != g),
        reviewed=int(check),
    )
    if kind == "amount":
        wrong = amount_digits(g) != amount_digits(p)
        tot.update(amounts=1, amount_digits_wrong=int(wrong), silent_amount=int(wrong and not check))
        tot.update(
            amount_exact_wrong=int(g != p),
            silent_amount_full=int(g != p and not check),
            silent_amount_punctuation_only=int(not wrong and g != p and not check),
        )
        tot["nonempty_silent_amount"] += int(bool(p) and wrong and not check)


def report_candidate(row):
    n = row["fields"]
    return dict(
        row,
        exact_rate=ratio(row["exact"], n),
        length_rate=ratio(row["length_exact"], n),
        edit_rates={op: ratio(row[op], row["n_ref"]) for op in ("D", "I", "S")},
        D_field_rate=ratio(row["D_fields"], n),
        silent_D_rate=ratio(row["silent_D"], n),
    )


def glyph_metrics(obs, truth, tot):
    """Compare box coverage with glyph rectangles separately from edit distance."""
    rects = [bounds(line["box"]) for line in obs["candidates"]]
    for x0, y0, x1, y1 in truth["glyphs"]:
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        tot["glyphs"] += 1
        tot["glyph_centers_uncovered"] += int(not any(left <= x < r and t <= y < b for left, t, r, b in rects))


def summarize(items):
    metrics, stages, statuses, reasons = Counter(), defaultdict(Counter), Counter(), Counter()
    for f, target in items:
        true, control = target["text"], target["control"]
        g, final = norm(true), norm(f["candidate"])
        raw, base = norm(f["raw_text"]), norm(f["source_text"])
        accepted = f["auto_value"] is not None
        for name, v, check in (
            ("before", f["raw_text"], f["before_check"]),
            ("merged", f["source_text"], f["original_check"] or f["source_conflict"]),
            ("first_view", f["readings"][0]["text"] if f["readings"] else f["source_text"], True),
            ("proposed", f["candidate"], not accepted),
        ):
            score_candidate(stages[name], true, v, check, f["kind"])
        glyph_metrics(f, target, metrics)
        statuses[f["status"]] += 1
        reasons.update(f["reasons"])
        n = image_count(f)
        metrics.update(
            fields=1,
            shape_screened=int(bool(f.get("shape_check"))),
            shape_alarms=int("unfamiliar_glyph" in f["reasons"]),
            shape_disagreements=int("shape_disagreement" in f["reasons"]),
            control_accepted=int(control in ("known", "repeat") and accepted),
            control_accepted_wrong=int(control in ("known", "repeat") and accepted and g != final),
            independently_rechecked=int(bool(f.get("verification"))),
            confirmed_by_recheck=int(bool(f.get("verified_by_second"))),
            recheck_wrong=int(bool(f.get("verified_by_second")) and final != g),
            reassigned=int(any(c.get("reassigned") for c in f["candidates"])),
            corrected=int(g != raw and g == final),
            regressed=int(g == raw and g != final),
            regressed_accepted=int(g == raw and g != final and accepted),
            duplicates_fixed=int(raw != g and g == base),
            merged_regressions=int(raw == g and g != base),
            accepted=int(accepted),
            accepted_correct=int(accepted and final == g),
            accepted_amount=int(accepted and f["kind"] == "amount"),
            accepted_amount_wrong=int(accepted and f["kind"] == "amount" and g != final),
            accepted_amount_signed_wrong=int(
                accepted and f["kind"] == "amount" and g.startswith("-") != final.startswith("-")
            ),
            accepted_D_or_amount=int(
                accepted
                and (
                    edit(g, final)["delete"] > 0
                    or (f["kind"] == "amount" and amount_digits(g) != amount_digits(final))
                )
            ),
            missed_reviewed=int(bool(g) and not raw and not accepted),
            rereads=int(f["reread"]),
            overlap_fields=int(f["source_conflict"]),
            count_predicted=int(n is not None),
            count_exact=int(n is not None and round(n) == len(g)),
            count_contains=int(n is not None and f["count_range"][0] <= len(g) <= f["count_range"][1]),
            missing_before=int(bool(g) and not raw),
            blanks=int(not g),
            blank_false_accepted=int(not g and accepted),
            nonempty_confirmed_blank=int(bool(g) and f["status"] == "確認済み空欄"),
            verified_blank=int(not g and f["status"] == "確認済み空欄"),
            known_false_unknown=int(bool(g) and not control and f["status"] in ("部分不明", "読取不能")),
            known=int(bool(g) and not control),
            unknown=int(control == "unknown"),
            unknown_flagged=int(control == "unknown" and f["status"] in ("部分不明", "読取不能")),
            unknown_held=int(control == "unknown" and not accepted),
            controls=int(control in ("known", "repeat")),
            control_exact=int(control in ("known", "repeat") and final == g),
            control_false_unknown=int(
                control in ("known", "repeat") and f["status"] in ("部分不明", "読取不能")
            ),
            obscured=int(control == "obscured"),
            obscured_held=int(control == "obscured" and not accepted),
        )
    m = metrics
    final = stages["proposed"]
    return dict(
        m,
        status=dict(statuses),
        reasons=dict(reasons),
        automatic_rate=ratio(m["accepted"], m["fields"]),
        accepted_accuracy=ratio(m["accepted_correct"], m["accepted"]),
        accepted_accuracy_ci95=wilson(m["accepted_correct"], m["accepted"]),
        silent_D_ci95=wilson(final["silent_D"], m["fields"]),
        silent_amount_ci95=wilson(final["silent_amount"], final["amounts"]),
        accepted_D_or_amount_ci95=wilson(m["accepted_D_or_amount"], m["accepted"]),
        accepted_amount_digit_error_ci95=wilson(final["silent_amount"], m["accepted_amount"]),
        known_false_unknown_rate=ratio(m["known_false_unknown"], m["known"]),
        count_exact_rate=ratio(m["count_exact"], m["count_predicted"]),
        reread_rate=ratio(m["rereads"], m["fields"]),
        stages={name: report_candidate(row) for name, row in stages.items()},
    )


def paired_intervals(pairs, trials=4000, seed=639877):
    """Resample source forms, retaining all rows and both scans of the same form."""
    if not pairs:
        return None
    names = ("fields", "accepted", "accurate", "gain")
    values = np.array([[counts[name] for name in names] for counts in pairs.values()], dtype=np.int64)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(values), size=(trials, len(values)))
    total, auto, accurate, gain = values[sample].sum(1).T

    def limits(nums, denom):
        ok = denom > 0
        return np.quantile(nums[ok] / denom[ok], [0.025, 0.975]).round(7).tolist() if ok.any() else None

    return dict(
        n_pairs=len(pairs),
        trials=trials,
        seed=seed,
        automatic_rate=limits(auto, total),
        accepted_accuracy=limits(accurate, auto),
        proposed_minus_before=limits(gain, total),
    )


def evaluate(data, observations, risk, save=None):
    gt = json.loads((data / "truth.json").read_text(encoding="utf-8"))
    docs = {d["id"]: d for d in json.loads((data / "manifest.json").read_text(encoding="utf-8"))["documents"]}
    seen, groups = set(), defaultdict(list)
    pages = Counter()
    pairs = defaultdict(Counter)
    exported = []
    verification_hash = shape_hash = rule = None
    expected_shapes = risk.config.get("shapes")
    expected_pairs = risk.config.get("pairs", {}).get("model")
    alphabet = risk.config.get("pairs", {}).get("alphabet", LABELS)
    with observations.open(encoding="utf-8") as stream:
        for line in stream:
            p = json.loads(line)
            key = p["id"]
            if not seen and p.get("recheck"):
                verification_hash = digest(MODEL / "verify.onnx")
                if expected_shapes:
                    shape_hash = expected_shapes["model"]
                    rule = expected_shapes["thresholds"]
                else:
                    shape_hash = digest(MODEL / "marks.onnx")
                    rule = json.loads((MODEL / "marks.json").read_text(encoding="utf8"))["calibration"][
                        "thresholds"
                    ]
            if (
                p.get("recheck") != verification_hash
                or p.get("shape") != shape_hash
                or p.get("pairs") != expected_pairs
                or (expected_shapes and not verification_hash)
                or p["model"] != risk.config["visual_sha256"]
                or p.get("preprocessing") != risk.config.get("preprocessing")
                or p["stroke"] != risk.config["stroke_sha256"]
                or p["phase"] != risk.config["phase_sha256"]
                or p["source"] != risk.config["source"]
                or key in seen
                or p["optional_heads"] != risk.config["optional_heads"]
                or p["sha256"] != docs[key]["sha256"]
            ):
                raise ValueError("Incorrect model, page or repeated ID")
            seen.add(key)
            truth = gt[key]
            if [o["id"] for o in p["fields"]] != list(truth["fields"]):
                raise ValueError("Evaluation must include all fields in template order")
            rows = defaultdict(list)
            pages.update(pages=1, outside=len(p["outside"]))
            values, certified, wrong = [], True, False
            for obs in p["fields"]:
                if obs.get("verification") and (
                    not verification_hash or obs["verification"]["model"] != verification_hash
                ):
                    raise ValueError("Unregistered verification evidence")
                info = obs.get("shape_check")
                if info and (
                    not shape_hash or info["model"] != shape_hash or info["threshold"] != rule[info["group"]]
                ):
                    raise ValueError("Incorrect glyph detector or threshold")
                if shape_hash and obs.get("readings") and not info:
                    raise ValueError("Missing identity check for a field crop")
                if obs.get("pair_check", {}).get("model") != (
                    expected_pairs if obs.get("readings") and glyph_groups(obs["kind"], alphabet) else None
                ):
                    raise ValueError("Missing or unexpected glyph-pair evidence")
                f = decide(obs, risk)
                t = truth["fields"][f["id"]]
                if "auto_value" in obs and any(
                    f[k] != obs[k]
                    for k in (
                        "status",
                        "candidate",
                        "auto_value",
                        "reasons",
                        "count_range",
                        "coverage_verified",
                    )
                ):
                    raise ValueError("Scoring drift from deployed decisions")
                target = norm(t["text"])
                correct = norm(f["candidate"]) == target
                pairs[truth["pair"]].update(
                    fields=1,
                    accepted=int(f["auto_value"] is not None),
                    accurate=int(f["auto_value"] is not None and correct),
                    gain=int(correct) - int(norm(f["raw_text"]) == target),
                )
                if f["status"] != "確定" and (f["required"] or f["status"] != "確認済み空欄"):
                    certified = False
                wrong |= bool(
                    (f["auto_value"] and norm(f["auto_value"]) != norm(t["text"]))
                    or (f["status"] == "確認済み空欄" and target)
                )
                if t["text"]:
                    rows[f["row"]].append(bool(f["source_text"]))
                for subset in ("all", truth["version"], "kind_" + f["kind"]):
                    groups[subset].append((f, t))
                if f["required"]:
                    groups["required"].append((f, t))
                if f["rotation"]:
                    groups["rotated"].append((f, t))
                if t["control"]:
                    groups["control_" + t["control"]].append((f, t))
                if save:
                    values.append(
                        {
                            k: f[k]
                            for k in (
                                "id",
                                "candidate",
                                "auto_value",
                                "status",
                                "reasons",
                                "source_text",
                                "box",
                                "recognized",
                                "count_range",
                                "reread",
                            )
                        }
                    )
            pages.update(
                rows=len(rows),
                missed_rows=sum(not any(v) for v in rows.values()),
                complete=int(certified),
                complete_wrong=int(certified and wrong),
                missed_pages=int(not any(any(v) for v in rows.values())),
            )
            if save:
                exported.append(dict(id=key, fields=values))
    if seen != set(gt) or seen != set(docs):
        raise ValueError("Incomplete evaluation population")
    if save:
        save.write_text(json.dumps(exported, ensure_ascii=False) + "\n", encoding="utf-8")
    if any(counts["fields"] <= 0 for counts in pairs.values()):
        raise ValueError("Empty pair")
    return dict(
        pages=pages, paired_ci95=paired_intervals(pairs), **{k: summarize(v) for k, v in groups.items()}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--risk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--save-fields", type=Path)
    args = parser.parse_args()
    report = evaluate(args.data, args.observations, Risk.load(args.risk), args.save_fields)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for group in ("all", "clean", "fax", "required"):
        if group not in report:
            continue
        m = report[group]
        print(
            group,
            {
                k: m[k]
                for k in (
                    "fields",
                    "corrected",
                    "regressed",
                    "regressed_accepted",
                    "accepted",
                    "accepted_correct",
                    "automatic_rate",
                    "accepted_accuracy",
                )
            },
        )
