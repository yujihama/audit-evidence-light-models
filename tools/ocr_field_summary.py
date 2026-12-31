"""Reduce an experiment directory to portable metrics, excluding images and transcripts."""

import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def subset(m, keys):
    return {k: m[k] for k in keys if k in m}


def compact(m, full=False):
    keys = (
        "fields",
        "accepted",
        "accepted_correct",
        "automatic_rate",
        "accepted_accuracy",
        "accepted_amount",
        "accepted_amount_wrong",
        "accepted_amount_signed_wrong",
        "independently_rechecked",
        "confirmed_by_recheck",
        "recheck_wrong",
        "reassigned",
        "accepted_D_or_amount",
        "accepted_D_or_amount_ci95",
        "accepted_accuracy_ci95",
        "accepted_amount_digit_error_ci95",
        "regressed",
        "corrected",
        "regressed_accepted",
        "known",
        "known_false_unknown",
        "unknown",
        "unknown_flagged",
        "unknown_held",
        "controls",
        "control_accepted",
        "control_accepted_wrong",
        "control_exact",
        "control_false_unknown",
        "obscured",
        "obscured_held",
        "missing_before",
        "missed_reviewed",
        "blanks",
        "blank_false_accepted",
        "nonempty_confirmed_blank",
        "verified_blank",
        "shape_screened",
        "shape_alarms",
        "shape_disagreements",
        "status",
    )
    if full:
        return m
    return dict(
        **subset(m, keys),
        proposed=subset(
            m["stages"]["proposed"],
            ("exact", "D", "I", "S", "silent_D", "silent_amount", "amounts", "amount_digits_wrong"),
        ),
    )


def summary(folder):
    lock = folder / "frozen.json"
    stamp = load(lock)
    state = stamp["state"]
    primary = state.get("primary", "test")
    recheck = state.get("recheck", False)
    if primary not in ("test", "confirm") or (primary == "confirm") != recheck:
        raise ValueError("Unexpected evaluation plan")
    end = load(folder / "finished.json")
    if hashlib.sha256(lock.read_bytes()).hexdigest() != end["frozen"]:
        raise ValueError("Results and evaluation lock do not match")
    execution = {}
    comparisons = {}
    for path in sorted(folder.glob("*/metrics.json")):
        tag = path.parent.name
        timing = load(path.parent / "timing.json")
        split, profile, engine = tag.split("-")
        manifest = state["corpus"][split]
        if (
            timing["profile"] != {"std": "commercial", "int8": "commercial_int8"}[profile]
            or timing["engine"]
            != {"old": "legacy_rust", "plain": "rust", "rust": "rust", "python": "python"}[engine[:-1]]
            or timing["workers"] != int(engine[-1])
            or timing["split"] != split
            or timing.get("seal") is not False
            or manifest["manifest_sha256"] != timing["manifest"]
            or manifest["truth_sha256"] != timing["truth"]
            or manifest["pages"] != timing["pages"]
            or state["affinity"] != timing["affinity"]
        ):
            raise ValueError(f"Input mismatch: {tag}")
        metrics = load(path)
        details = dict(timing={k: v for k, v in timing.items() if k not in ("source", "optional_heads")})
        if "all" in metrics:
            verifier = state["files"]["verify.onnx"] if recheck and engine != "plain1" else None
            if (
                timing.get("recheck") != verifier
                or timing.get("shape") != (state["files"]["marks.onnx"] if verifier else None)
                or timing.get("shape_config") != (state["files"]["marks.json"] if verifier else None)
                or timing["policy"] != state["files"]["risk_" + timing["profile"] + ".json"]
                or timing["model"] != state["files"]["field.onnx"]
                or timing["phase"] != state["files"]["phase.onnx"]
                or timing["stroke"] != state["files"]["stroke.onnx"]
                or metrics["all"]["fields"] != manifest["fields"]
                or sum(metrics["all"]["status"].values()) != manifest["fields"]
                or metrics["all"]["accepted"] != metrics["all"]["status"].get("確定", 0)
                or metrics["all"]["accepted_D_or_amount"]
                > metrics["all"]["accepted"] - metrics["all"]["accepted_correct"]
                or metrics["all"].get("recheck_wrong", 0) > metrics["all"].get("confirmed_by_recheck", 0)
                or metrics["all"].get("confirmed_by_recheck", 0)
                > metrics["all"].get("independently_rechecked", 0)
                or (not verifier and metrics["all"].get("independently_rechecked", 0))
            ):
                raise ValueError(f"Incomplete population or stale model: {tag}")
            details.update(pages=metrics["pages"], paired_ci95=metrics["paired_ci95"])
            for group, m in metrics.items():
                if group == "all":
                    details[group] = compact(
                        m, full=engine in ("rust1", "python1", "plain1") and split == primary
                    )
                elif (
                    split == primary
                    and group in ("fax", "clean", "rotated", "required")
                    and not tag.endswith("rust4")
                ):
                    details[group] = compact(m)
                elif group.startswith("control_") or (tag.endswith("rust1") and group.startswith("kind_")):
                    details[group] = compact(m)
        else:
            if (
                timing["source"]["binary"] != state.get("legacy")
                or metrics["before"]["fields"] != manifest["fields"]
            ):
                raise ValueError(f"Unexpected baseline: {tag}")
            details.update(metrics)
        execution[tag] = details
    for name in ("int8", "std"):
        splits = (primary, "stress", "novel", "unseen") if recheck else (primary, "stress", "novel")
        for split in splits:
            for engine in ("rust1", "python1"):
                if f"{split}-{name}-{engine}" not in execution:
                    raise ValueError("Incomplete benchmark matrix")
            tag = f"{split}-{name}-parity"
            comparisons[tag] = load(folder / f"{tag}.json")
        base = f"{primary}-{name}"
        comparisons[f"{base}-workers"] = load(folder / f"{base}-workers.json")
        if recheck:
            diff = load(folder / f"{base}-recheck.json")
            on = execution[f"{base}-rust1"]["all"]
            off = execution[f"{base}-plain1"]["all"]
            if (
                diff["newly_accepted"] - diff["now_held"] != on["accepted"] - off["accepted"]
                or diff["candidate_improved"] - diff["candidate_regressed"]
                != on["stages"]["proposed"]["exact"] - off["stages"]["proposed"]["exact"]
            ):
                raise ValueError("Confirmation counts do not reconcile")
            comparisons[f"{base}-recheck"] = diff
            symbol_check = load(folder / f"unseen-{name}-recheck.json")
            original = execution[f"unseen-{name}-plain1"]["all"]
            checked = execution[f"unseen-{name}-rust1"]["all"]
            if (
                symbol_check["newly_accepted"] - symbol_check["now_held"]
                != checked["accepted"] - original["accepted"]
                or not original["unknown"]
                == original["controls"]
                == checked["unknown"]
                == checked["controls"]
                == 1024
            ):
                raise ValueError("Unmatched unseen-symbol comparison")
            comparisons[f"unseen-{name}-recheck"] = symbol_check
        if "legacy" in state:
            hist = load(folder / f"{base}-history.json")
            actual = execution[f"{base}-rust1"]["all"]["stages"]["proposed"]["exact"]
            before = execution[f"{base}-old1"]["before"]["exact"]
            row = hist["all"]
            if (
                row["exact"] != actual
                or row["old_exact"] != before
                or row["corrected"] - row["regressed"] != actual - before
            ):
                raise ValueError("Direct comparison mismatch")
            comparisons[f"{base}-history"] = dict(
                intervals=hist["pair_intervals"],
                **{
                    k: {i: v for i, v in group.items() if i != "legacy"}
                    for k, group in hist.items()
                    if k != "pair_intervals"
                },
            )
    comparisons[primary + "-profiles"] = load(folder / (primary + "-profiles.json"))
    for tag, difference in comparisons.items():
        population = state["corpus"][tag.split("-")[0]]
        if tag.endswith("-history"):
            continue
        if difference["pages"] != population["pages"] or difference["fields"] != population["fields"]:
            raise ValueError(f"Unaligned comparison: {tag}")
    missing = {k: load(folder / ("drop-" + k + ".json"))["totals"] for k in ("python", "rust")}
    for row in missing.values():
        for test in (
            "field",
            "row",
            "all_lines",
            "missing_page",
            "duplicate_page",
            "missing_document",
            "duplicate_document",
        ):
            if row["documents"] != 16 or row[test + "_held"] != row["documents"]:
                raise ValueError("Fault injection did not hold all documents")
    return dict(frozen=stamp, finished=end, runs=execution, comparisons=comparisons, dropped_outputs=missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = summary(args.folder)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8"
    )
    print(len(report["runs"]), "measurements. Verified", report["finished"]["frozen"])
