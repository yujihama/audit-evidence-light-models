"""Summarise the recorded trials and check accounting across the independent scorers.

Use only after all the trials have finished. Keep the unabridged records and result hashes.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SELECTED = "print_marks6"
LINE = SELECTED + "_retry"
PARENT = "h1_clean"
ADAPT = "line_paper_clean"
NAMES = ("current", "student")
FIELD_KEYS = (
    "n exact raw_exact chars edits D I S with_D silent_D offset same_length_wrong "
    "accepted wrong_auto correct_auto amount_wrong_auto amount_digits_wrong_auto "
    "lost_minus_auto blank_output empty_output false_blank failed undetected partial"
).split()
INDEPENDENT = (
    "n primary exact fix damage chars edits blank spurious lost equal_length_wrong reviewed"
).split()
RAW = "n exact chars count reject wrong_kept amount_errors wrong_digits_or_sign sign_loss".split()
PAGES = {"exam": 1000, "formatcheck": 160, "symbols": 320, "punct": 160}
LINE_COUNTS = {
    "exam": 15360,
    "widths_exam": 6144,
    "isolated_exam": 2176,
    "type_exam": 2048,
    "slots_exam": 2048,
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def take(row, keys):
    return {k: row[k] for k in keys}


def matched(a, b, change, delta):
    if a["n"] != b["n"] or b["exact"] - a["exact"] != delta or change["exact"]["total"] != delta:
        raise ValueError("Sum of paired changes does not match the two totals")


def fields(test, pages):
    rows = {}
    for key in NAMES:
        run = test[key]["run"]
        if run["pages"] != pages or run["workers"] != 4 or run["affinity"] != [0, 2, 4, 6]:
            raise ValueError("Different processing conditions")
        full = test[key]["groups"]["all"]
        record = take(full, FIELD_KEYS)
        if (
            record["edits"] != record["D"] + record["I"] + record["S"]
            or record["correct_auto"] + record["wrong_auto"] != record["accepted"]
            or record["failed"]
        ):
            raise ValueError("Unexplained field results")
        rows[key] = dict(
            **record,
            **take(run, ["wall_ms_page", "cpu_ms_page"]),
            count=test[key]["count"],
            conditions={
                k: take(v, ("n", "exact", "accepted", "wrong_auto", "silent_D", "same_length_wrong"))
                for k, v in test[key]["groups"].items()
                if k in ("clean", "fax", "reprint", "phone", "carbon")
            },
            kinds={
                k.removeprefix("kind_"): take(v, ("n", "exact", "accepted", "wrong_auto"))
                for k, v in test[key]["groups"].items()
                if k.startswith("kind_") or k.startswith("control_")
            },
        )
    shifts = test["changes"]["all"]
    matched(rows["current"], rows["student"], test["paired"], shifts["fixed"] - shifts["regressed"])
    return dict(
        pages=pages,
        **rows,
        changes=shifts,
        paired=take(test["paired"], ("sources", "exact", "wrong_auto_per_field", "correct_auto")),
    )


def standalone(row):
    groups = {}
    for name, part in row["groups"].items():
        if name not in ("numeric", "jp", "jp/nonempty", "jp/blank", "numeric/ordinary"):
            continue
        if part["reviewed"] != part["n"] or part["exact"] - part["primary"] != part["fix"] - part["damage"]:
            raise ValueError("Independent reader should always require review")
        record = take(part, INDEPENDENT)
        if name.startswith("jp"):
            record["literal_layout"] = part["literal_layout"]
        if name in ("jp", "numeric"):
            interval = row["paired"][name]
            if interval["gain"]["total"] != part["exact"] - part["primary"]:
                raise ValueError("Inconsistent paired difference for all fields")
            record.update(gain=interval["gain"], accuracy=interval["accuracy"])
        # The recorded paired counts are by reader, not by subgroup.
        groups[name] = record
    return dict(
        groups=groups,
        pages=row["pages"],
        wall_ms_page=round(1000 * row["wall"] / row["pages"], 4),
        cpu_ms_page=round(1000 * row["cpu"] / row["pages"], 4),
    )


def diagnostics(folder, results, threshold):
    """Count high-score errors without recalibrating either the reader or the review policy."""
    manifest = read(folder / "manifest.json")
    refs = {
        (row["index"], style): row["text"]
        for row in manifest["rows"]
        for style in (manifest.get("modes") or [row["mode"]])
    }
    totals = {}
    for key in (PARENT, SELECTED, LINE):
        rows = read(folder / (key + ".json"))
        groups = results["models"][key]["groups"]
        c = Counter()
        confusions = Counter()
        for i, mode, value, score, edits in rows["rows"]:
            truth = refs[i, mode]
            if not truth:
                continue
            wrong = value != truth
            if wrong != bool(edits):
                raise ValueError("Decision and reported edits differ")
            c.update(
                n=1,
                wrong=int(wrong),
                empty=int(not value),
                same_length_wrong=int(wrong and len(truth) == len(value)),
                high=int(score >= threshold),
                high_wrong=int(wrong and score >= threshold),
            )
            if wrong and len(truth) == len(value) == 1:
                confusions[truth, value] += 1
        if c["n"] != groups["all"]["n"] or c["n"] - c["wrong"] != groups["all"]["exact"]:
            raise ValueError("Different population in score diagnostics")
        totals[key] = dict(c)
        if confusions:
            totals[key]["most_common"] = [[a, b, n] for (a, b), n in confusions.most_common(10)]
    return dict(threshold=threshold, nonempty=totals)


def lines(trial, name):
    models, changes = {}, {}
    for k, data in trial["models"].items():
        groups = data["groups"]
        arm = groups["all"]
        blank = groups["blank"]
        if arm["n"] != LINE_COUNTS[name] or arm["n"] + blank["n"] != data["count"]:
            raise ValueError(f"Inconsistent lines for {name} {k}")
        if name == "exam" or k in (PARENT, ADAPT, ADAPT + "_retry", SELECTED, LINE):
            models[k] = dict(
                **take(arm, ("n", "exact", "edits", "chars", "cer")),
                blanks=blank["n"],
                spurious=blank["n"] - blank["exact"],
                wall_ms=data["wall_ms"],
                cpu_ms=data["cpu_ms"],
            )
        if k in (PARENT, ADAPT + "_retry", SELECTED, LINE):
            models[k]["conditions"] = {
                mode: dict(n=r["n"], exact=r["exact"])
                for mode, r in groups.items()
                if mode not in ("all", "blank")
            }
            if "slots" in data:
                models[k]["slots"] = data["slots"]
    for pair, comp in trial["changes"].items():
        a, b = pair.split("_to_")
        matched(
            trial["models"][a]["groups"]["all"],
            trial["models"][b]["groups"]["all"],
            comp,
            comp["fixed"] - comp["regressed"],
        )
        if (
            a in (PARENT, ADAPT, ADAPT + "_retry", SELECTED)
            and b in (ADAPT, ADAPT + "_retry", SELECTED, LINE)
        ) or (
            name == "exam"
            and pair
            in (
                "augflat_to_augpaper",
                "augpaper_to_augpaper_kd",
                "print_plain_to_print_kd",
                "print_plain_retry_to_print_kd_retry",
                "print_flat_to_print_paper",
                "print_flat_retry_to_print_paper_retry",
                "print_style_retry_to_print_marks6_retry",
                "print_kd_retry_to_print_keep_retry",
                "print_paper_retry_to_print_style_retry",
            )
        ):
            changes[pair] = take(comp, ("fixed", "regressed", "sources", "exact"))
    return dict(models=models, changes=changes)


def forms(t):
    normal = t["groups"]["all"]
    blank = t["groups"]["blank"]
    if normal["n"] != 1600 or blank["n"] != 200:
        raise ValueError("Form count changed")
    if normal["exact_retry"] - normal["exact_first"] != normal["retry_fixes"] - normal["retry_damage"]:
        raise ValueError("Unbalanced reread outcome")
    if t["numeric"]["n"] != 3600:
        raise ValueError("Wrong mixed-form count")
    return dict(
        **normal,
        blank=blank["n"],
        spurious=blank["n"] - blank["exact_retry"],
        numeric=t["numeric"],
        paired=t["paired"],
    )


def proof(data, chosen):
    winner = chosen["chosen"]
    if winner != data["winner"] or (winner == SELECTED and data["eligible"]):
        raise ValueError("Selection mismatch")
    models, changes = {}, {}
    for key, trial in data["counts"].items():
        g = trial["groups"]
        if g["all"]["n"] != 12288 or g["blank"]["n"] != 1536:
            raise ValueError("Unexpected second test size")
        models[key] = dict(
            groups={k: v for k, v in g.items() if not k.startswith("blank_")},
            wall_ms=trial["wall_ms"],
            cpu_ms=trial["cpu_ms"],
            dev=chosen["results"][key]["score"],
        )
    for key, trial in data["paired"].items():
        a, b = key.split("_to_")
        c = trial["all"]
        matched(models[a]["groups"]["all"], models[b]["groups"]["all"], c, c["fixed"] - c["damaged"])
        changes[key] = take(c, ("sources", "exact", "fixed", "damaged"))
    return dict(
        winner=winner, eligible=data["eligible"], ties=len(data["ties"]), models=models, changes=changes
    )


def audit_amounts(data, outcomes):
    if (
        data["case"] != ["exam-017-reprint", "r5-amount"]
        or data["records"]["commercial"]["truth"] != "121,187"
    ):
        raise ValueError("Different amount reproduction")
    for profile, splits in outcomes.items():
        for name, row in splits.items():
            result = data["policy_replay"][profile][name]
            student = row["student"]
            money = student["kinds"]["amount"]
            if (
                result["total"] != student["n"]
                or result["amounts"] != money["n"]
                or money["accepted"] != result["held"]
                or money["wrong_auto"] != result["wrong_held"]
                or result["still_wrong_amount"] != 0
            ):
                raise ValueError("Veto replay disagrees with the original measurement")
            student["after_amount_review"] = dict(
                accepted=student["accepted"] - result["held"],
                wrong_auto=student["wrong_auto"] - result["wrong_held"],
            )
    return take(data, ("case", "records", "policy_replay"))


def lens_trial(root):
    here = root / "lens"
    folder = here / "proof"
    data = read(folder / "results.json")
    seal = read(folder / "sealed.json")
    choice = read(here / "choice.json")
    out = read(folder / "outputs.json")
    if (
        data["sealed"] != digest(folder / "sealed.json")
        or data["outputs"] != digest(folder / "outputs.json")
        or seal["choice"] != digest(here / "choice.json")
        or seal["manifest"] != digest(folder / "manifest.json")
        or seal["truth"] != digest(folder / "truth.json")
        or out["manifest"] != seal["manifest"]
        or choice["selected"] != data["selected"]
        or data["passed"] != all(data["checks"].values())
    ):
        raise ValueError("Wrong one-glyph trial")
    models = {}
    for k, s in data["models"].items():
        v = s["all"]
        before = choice["candidates"][k]
        if (
            v["n"] != 26624
            or v["pairs"] != 4096
            or v["base"] + v["fixes"] - v["harm"] != v["proposed"]
            or v["fixes"] + v["harm"] + v["changed_error"] != v["changed"]
            or len(s["examples"]) != v["changed"]
            or s["bootstrap"]["fields"]["delta"] != v["proposed"] - v["base"]
        ):
            raise ValueError("Inconsistent visual counterfactual")
        models[k] = dict(
            development=before["all"],
            cutoffs=before["cutoffs"],
            eligible=before["eligible"],
            **take(s, ("all", "by", "bootstrap", "common")),
            distillation=choice["models"][k]["distillation"],
        )
    return dict(
        selected=data["selected"],
        passed=data["passed"],
        checks=data["checks"],
        models=models,
        wall=out["wall"],
        cpu=out["cpu"],
        pages=out["pages"],
        choice=seal["choice"],
    )


def build(root, scores):
    reports = dict(
        main=scores,
        replay=root / "bench/replay/results.json",
        typeset=root / "bench/typeset/results.json",
        rescan=root / "separate/proof/comparison.json",
        choice=root / "separate/choice.json",
    )
    pins = {k: digest(p) for k, p in reports.items()}
    data, runtime, typeset, final, chosen = [read(p) for p in reports.values()]
    frozen = digest(root / "bench/frozen.json")
    if (
        data["frozen_sha256"] != frozen
        or runtime["frozen"] != frozen
        or typeset["frozen"] != frozen
        or data["inventory"] != digest(root / "bench/inventory.json")
        or final["choice"] != pins["choice"]
        or final["manifest"] != digest(root / "separate/proof/manifest.json")
    ):
        raise ValueError("Reports refer to different trials")
    pins.update(
        lens=digest(root / "lens/proof/results.json"), review=digest(root / "review-money/evidence.json")
    )
    threshold = read(root / "bench/frozen.json")["retry"]
    outcomes = {}
    replay = {}
    for profile, results in data["fields"].items():
        outcomes[profile] = {k: fields(results[k], n) for k, n in PAGES.items()}
        for k in PAGES:
            for arm in NAMES:
                timers = read(root / "bench" / arm / profile / k / "timing.json")
                row = outcomes[profile][k][arm]
                if (
                    timers["model"] != results[k][arm]["run"]["model"]
                    or timers["wall_ms_page"] != row["wall_ms_page"]
                    or timers["pages"] != PAGES[k]
                    or timers["seal"]
                    or timers["profile"] != profile
                ):
                    raise ValueError("Runtime reference mismatch")
                row["stages"] = take(
                    timers,
                    ("field_ms", "page_stages_ms", "pages_per_second", "parent_peak_mib", "child_peak_mib"),
                )
                if any(
                    sum(r[m] for r in row["conditions"].values()) != row[m]
                    for m in ("n", "exact", "accepted", "wrong_auto")
                ):
                    raise ValueError("Incomplete condition breakdown")
            if data["independent"][k]["groups"]["numeric"]["n"] != outcomes[profile][k]["current"]["n"]:
                raise ValueError("Unmatched independent reader population")
        replay[profile] = {
            k: {
                e: take(
                    s, ("pages", "fields", "exact", "accepted", "wrong_auto", "wall_ms_page", "cpu_ms_page")
                )
                for e, s in engines.items()
            }
            for k, engines in runtime["runs"][profile].items()
        }
    return dict(
        fixed_utc=data["fixed_utc"],
        frozen=frozen,
        sha256=pins,
        bootstrap=data["bootstrap"],
        lines={k: lines(t, k) for k, t in data["lines"].items()},
        diagnostics={k: diagnostics(root / "jp" / k, t, threshold) for k, t in data["lines"].items()},
        review=audit_amounts(read(root / "review-money/evidence.json"), outcomes),
        lens=lens_trial(root),
        fields=outcomes,
        independent={k: standalone(v) for k, v in data["independent"].items()},
        forms={p: forms(t) for p, t in data["forms"].items()},
        print_forms={p: forms(t) for p, t in data["print_forms"].items()},
        raw={
            s: {k: take(t["readable"], RAW) for k, t in tbl["models"].items()}
            for s, tbl in data["raw"].items()
        },
        raw_changes={
            name: {key: take(value, ("sources", "exact", "count")) for key, value in t["changes"].items()}
            for name, t in data["raw"].items()
        },
        replay=replay,
        parity=runtime["parity"],
        typeset={
            p: {
                k: take(t["groups"], ("fields", "lines", "digits", "twins", "amount")) for k, t in tbl.items()
            }
            for p, tbl in typeset["runs"].items()
        },
        rescan=proof(final, chosen),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reduced = build(args.root, args.results)
    with args.out.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(reduced, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print("Checked", args.out, digest(args.out))
