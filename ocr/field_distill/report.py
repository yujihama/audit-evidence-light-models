"""Paired outcomes for the frozen OCR trial. Purely retrospective, never called by training or inference."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from field_audit.evaluate import amount_digits, edit, known, ratio
from field_audit.evidence import norm
from field_audit.provenance import PROFILES
from .benchmark import EVAL, FIELD_SOURCE, FINE_SOURCE, JP_SOURCE, LINE_TESTS
from .jp_eval import MAIN_READERS
from .print_release import PRINT_READERS
from .sources import checked, digest, read_json, dump

B = 5000
SEED = 96171821
PARENT, ADAPTED = "h1_clean", "line_paper_clean"
RETRY = ADAPTED + "_retry"
NAMES = ("current", "student")


def paired(rows, measures):
    """Resample independent source IDs. Preserve all their views and both predictions per draw."""
    if not rows:
        raise ValueError("Empty set of paired outcomes")
    labels = list(dict.fromkeys(k for k, n in measures.values())) + list(
        dict.fromkeys(n for k, n in measures.values())
    )
    labels = list(dict.fromkeys(labels))
    arr = np.asarray([[r.get(k, 0) for k in labels] for _, r in sorted(rows.items())], np.int64)
    rng = np.random.default_rng(SEED)
    # A multinomial vector counts how often each original was sampled.
    draws = []
    for off in range(0, B, 100):
        weights = rng.multinomial(len(arr), np.full(len(arr), 1 / len(arr)), size=min(100, B - off))
        draws.append(weights @ arr)
    trials = np.vstack(draws)
    result = dict(sources=len(arr))
    for name, (key, den) in measures.items():
        i, j = labels.index(key), labels.index(den)
        if arr[:, j].sum() == 0:
            continue
        keep = trials[:, j] > 0
        delta = trials[keep, i] / trials[keep, j]
        result[name] = dict(
            total=int(arr[:, i].sum()),
            rate=ratio(int(arr[:, i].sum()), int(arr[:, j].sum())),
            ci95=np.quantile(delta, [0.025, 0.975]).round(7).tolist(),
        )
    return result


def field_item(target, out, kind):
    """Column-level correctness including signed strings, omitted symbols and separately confirmed blanks."""
    text, pred = norm(target["text"]), norm(out["candidate"])
    auto = out["auto_value"] is not None
    if auto and (out["status"] != "確定" or out["auto_value"] != out["candidate"]):
        raise ValueError("Auto value disagrees with displayed candidate")
    wrong = text != pred
    ops = edit(text, pred)
    miss = ops["delete"] > 0
    same = len(text) == len(known(pred))
    signed_wrong = kind == "amount" and amount_digits(text) != amount_digits(pred)
    return Counter(
        n=1,
        exact=int(not wrong),
        raw_exact=int(out["candidate"] == target["text"]),
        chars=len(text),
        D=ops["delete"],
        I=ops["insert"],
        S=ops["replace"],
        edits=sum(ops.values()),
        with_D=int(miss),
        silent_D=int(auto and miss),
        offset=int(bool(miss and ops["insert"] and same)),
        same_length=int(same),
        same_length_wrong=int(same and wrong),
        accepted=int(auto),
        correct_auto=int(auto and not wrong),
        wrong_auto=int(auto and wrong),
        amount_wrong=int(kind == "amount" and wrong),
        amount_digits_wrong=int(signed_wrong),
        amount_wrong_auto=int(kind == "amount" and wrong and auto),
        amount_digits_wrong_auto=int(signed_wrong and auto),
        lost_minus_auto=int(auto and kind == "amount" and text.startswith("-") and not pred.startswith("-")),
        empty_output=int(bool(text) and not pred),
        blank_output=int(not text and bool(pred)),
        confirmed_blank=int(out["status"] == "確認済み空欄"),
        false_blank=int(out["status"] == "確認済み空欄" and bool(text)),
        partial=int(out["status"] == "部分不明"),
        undetected=int(out["status"] == "未検出"),
        unreadable=int(out["status"] == "読取不能"),
        failed=int(out["status"] == "処理失敗"),
    )


def grade(c):
    n = c["n"]
    return dict(
        c,
        accuracy=ratio(c["exact"], n),
        cer=ratio(c["edits"], c["chars"]),
        auto_rate=ratio(c["accepted"], n),
        auto_accuracy=ratio(c["correct_auto"], c["accepted"]),
    )


def field_pair(base, trial):
    d = Counter(n=1, chars=trial["chars"])
    for k in ("exact", "accepted", "edits", "wrong_auto", "silent_D", "amount_wrong_auto", "correct_auto"):
        d[k] = trial[k] - base[k]
    d["fixed"] = max(0, d["exact"])
    d["regressed"] = max(0, -d["exact"])
    d["new_wrong_auto"] = max(0, d["wrong_auto"])
    d["prevented_wrong_auto"] = max(0, -d["wrong_auto"])
    d["withheld_correct"] = int(base["correct_auto"] and not trial["accepted"])
    return d


def compare_fields(fit, runs):
    docs = read_json(fit / "manifest.json")["documents"]
    answers = read_json(fit / "truth.json")
    if len(docs) != len(answers) or {d["id"] for d in docs} != set(answers):
        raise ValueError("Missing or duplicate reference")
    tables = [read_json(r / "fields.json") for r in runs]
    if len(tables) != 2:
        raise ValueError("Exactly two readers required")
    changes, stats, cluster = (
        defaultdict(Counter),
        [defaultdict(Counter), defaultdict(Counter)],
        defaultdict(Counter),
    )
    for spec, a, b in zip(docs, *tables, strict=True):
        did = spec["id"]
        if did != a["id"] or did != b["id"] or len(spec["pages"]) != 1:
            raise ValueError("Out-of-order page or missing page result")
        doc = answers[did]
        fields = spec["pages"][0]["fields"]
        if len(fields) != len(doc["fields"]) or {f["id"] for f in fields} != set(doc["fields"]):
            raise ValueError("Incomplete field reference")
        for expected, first, second in zip(fields, a["fields"], b["fields"], strict=True):
            fid, kind = expected["id"], expected["kind"]
            if fid != first["id"] or fid != second["id"]:
                raise ValueError("Out-of-order field result")
            target = doc["fields"][fid]
            groups = ["all", doc["version"], "kind_" + kind, "nonempty" if target["text"] else "blank"]
            if target.get("control"):
                groups.append("control_" + target["control"])
            if target["text"] and target.get("control") not in ("unknown", "obscured"):
                groups.append("readable")
            items = [field_item(target, f, kind) for f in (first, second)]
            change = field_pair(*items)
            cluster[doc["pair"]].update(change)
            for g in groups:
                changes[g].update(change)
                for i, c in enumerate(items):
                    stats[i][g].update(c)
    out = {}
    for i, path in enumerate(runs):
        c = stats[i]["all"]
        metrics = read_json(path / "metrics.json")["all"]
        proposed = metrics["stages"]["proposed"]
        verify = {
            "n": "fields",
            "wrong_auto": "wrong_accepted",
            "amount_wrong_auto": "silent_amount_full",
            "same_length_wrong": "same_length_wrong",
            "exact": "exact",
            "raw_exact": "raw_exact",
            "D": "D",
            "I": "I",
            "S": "S",
            "silent_D": "silent_D",
            "amount_digits_wrong_auto": "silent_amount",
        }
        if any(proposed[k] != c[v] for v, k in verify.items()) or c["accepted"] != metrics["accepted"]:
            raise ValueError(f"Aggregate mismatch in {path.name}")
        t = read_json(path / "timing.json")
        if (
            t["pages"] != len(docs)
            or t["truth"] != digest(fit / "truth.json")
            or t["manifest"] != digest(fit / "manifest.json")
        ):
            raise ValueError("Timing report for the wrong corpus")
        run = {
            k: t[k]
            for k in (
                "pages",
                "workers",
                "affinity",
                "cpu_ms_page",
                "wall_ms_page",
                "field_ms",
                "total_wall_s",
                "total_cpu_s",
                "model",
                "policy",
            )
        }
        out[NAMES[i]] = {
            "run": run,
            "groups": {k: grade(v) for k, v in stats[i].items()},
            "count": {
                k: metrics[k]
                for k in (
                    "count_predicted",
                    "count_exact",
                    "count_contains",
                    "glyphs",
                    "glyph_centers_uncovered",
                )
            },
        }
    out["paired"] = paired(
        cluster,
        dict(
            exact=("exact", "n"),
            cer=("edits", "chars"),
            accepted=("accepted", "n"),
            wrong_auto_per_field=("wrong_auto", "n"),
            correct_auto=("correct_auto", "n"),
            silent_D=("silent_D", "n"),
        ),
    )
    out["changes"] = {
        k: {
            v: row[v]
            for v in ("fixed", "regressed", "prevented_wrong_auto", "new_wrong_auto", "withheld_correct")
        }
        for k, row in changes.items()
    }
    return out


def line_pairs(a, b):
    records = defaultdict(Counter)
    if a.keys() != b.keys():
        raise ValueError("Reader result sets differ")
    for key, (first, errors, text) in a.items():
        second, updated, ref = b[key]
        if text != ref:
            raise ValueError("Different line references")
        if not text:
            continue
        records[key[0]].update(
            n=1,
            chars=len(text),
            edits=updated - errors,
            exact=int(updated == 0) - int(errors == 0),
            fixed=int(errors != 0 and updated == 0),
            regressed=int(errors == 0 and updated != 0),
            changed=int(first != second),
        )
    total = Counter()
    for rec in records.values():
        total.update(rec)
    return dict(
        **paired(records, dict(exact=("exact", "n"), cer=("edits", "chars"))),
        fixed=total["fixed"],
        regressed=total["regressed"],
        changed=total["changed"],
    )


def read_lines(folder, models):
    manifest = read_json(folder / "manifest.json")
    variants = manifest.get("modes")
    refs = {}
    for row in manifest["rows"]:
        for style in variants or [row["mode"]]:
            key = (row["index"], style)
            if key in refs:
                raise ValueError("Duplicated line reference")
            refs[key] = row["text"]
    series = {}
    out = {}
    for name in models:
        obj = read_json(folder / (name + ".json"))
        if (
            obj["labels"] != digest(folder / "manifest.json")
            or obj["count"] != len(refs)
            or len(obj["rows"]) != len(refs)
        ):
            raise ValueError("Unmatched Japanese run")
        results = {}
        correct, edits, blank = 0, 0, 0
        for idx, mode, value, p, n in obj["rows"]:
            k = (idx, mode)
            if k in results or not 0 <= p <= 1:
                raise ValueError("Duplicate prediction or invalid confidence")
            truth = refs[k]
            if Levenshtein.distance(truth, value) != n:
                raise ValueError("Wrong edit count")
            results[k] = (value, n, truth)
            if truth:
                correct += int(n == 0)
                edits += n
            else:
                blank += int(n == 0)
        scores = obj["metrics"]
        if (
            correct != scores["all"]["exact"]
            or edits != scores["all"]["edits"]
            or blank != scores["blank"]["exact"]
        ):
            raise ValueError("Line counts changed")
        series[name] = results
        out[name] = dict(
            body=obj["body"],
            groups={g: v for g, v in scores.items() if "_" not in g},
            wall_ms=round(1000 * obj["seconds"] / len(refs), 5),
            cpu_ms=round(1000 * obj["cpu"] / len(refs), 5),
            count=len(refs),
            retried=obj.get("retried"),
        )
    return out, series


def slot_outcomes(rows):
    """Name a sign confusion only when the full string matches a printed sibling."""
    from .jp_slots import TOKENS

    sources = defaultdict(dict)
    for (index, mode), (value, _, text) in rows.items():
        if text:
            sources[index][mode] = text, value
    all_groups = Counter()
    for group in sources.values():
        siblings = {text: mode for mode, (text, value) in group.items()}
        if set(group) != set(TOKENS) or len(siblings) != len(group):
            raise ValueError("Missing or repeated control strings")
        correct = 0
        for mode, (truth, prediction) in group.items():
            if truth == prediction:
                correct += 1
                continue
            other = siblings.get(prediction)
            all_groups["wrong"] += 1
            if other is None:
                all_groups["not_a_sibling"] += 1
            elif other == "gap":
                all_groups["dropped"] += 1
            elif mode == "gap":
                all_groups["added"] += 1
            else:
                all_groups["confused"] += 1
            if other is not None:
                all_groups[mode + "_as_" + other] += 1
        all_groups["complete"] += int(correct == len(group))
        all_groups["groups"] += 1
    if all_groups["wrong"] != sum(all_groups[k] for k in ("not_a_sibling", "dropped", "added", "confused")):
        raise ValueError("Unbalanced sign controls")
    return all_groups


def line_report(folder, arms=True):
    names = [PARENT, ADAPTED, RETRY, *[p.name for p in MAIN_READERS]]
    contrast = [(PARENT, ADAPTED), (PARENT, RETRY), (ADAPTED, RETRY)]
    contrast.extend((p.name, k) for p in MAIN_READERS for k in (ADAPTED, RETRY))
    if arms:
        names.extend(JP_SOURCE)
        for m in PRINT_READERS:
            names.extend((m, m + "_retry"))
            contrast.extend(
                ((PARENT, m), (PARENT, m + "_retry"), (m, m + "_retry"), (RETRY, m + "_retry"))
            )
        for a, b in (
            ("plain", "kd"),
            ("kd", "keep"),
            ("keep", "flat"),
            ("keep", "paper"),
            ("flat", "paper"),
            ("paper", "style"),
            ("paper", "varied"),
            ("keep", "style"),
            ("keep", "varied"),
            ("kd", "mean"),
            ("kd", "anchor"),
            ("mean", "anchor"),
            ("varied", "mean"),
            ("style", "marks6"),
            ("style", "marks12"),
            ("marks6", "marks12"),
        ):
            contrast.extend(("print_" + a + s, "print_" + b + s) for s in ("", "_retry"))
        contrast += [(PARENT, "augreference"), ("augreference", "augflat"), ("augreference", "augpaper")]
        contrast += [(arm, arm + "_kd") for arm in ("augflat", "augpaper", "augmix", "ctxflat", "ctxmix")]
        contrast += [("ctxreference", "ctxflat"), ("ctxreference", "ctxmix"), (PARENT, "ctxreference")]
        contrast += [("aug" + a, "ctx" + a) for a in ("reference", "flat", "mix", "flat_kd", "mix_kd")]
        contrast += [("ctxflat" + s, "ctxmix" + s) for s in ("", "_kd")]
        contrast += [
            ("ctxmix_kd", "sustained"),
            ("sustained", "recaptured"),
            ("recaptured", "ruled"),
            ("ruled", "reinforced"),
        ]
        contrast += [("augflat" + s, a + s) for s, a in product(("", "_kd"), ("augmix", "augpaper"))]
    out, series = read_lines(folder, names)
    if folder.name == "slots_exam":
        for k, s in series.items():
            out[k]["slots"] = slot_outcomes(s)
    return dict(models=out, changes={a + "_to_" + b: line_pairs(series[a], series[b]) for a, b in contrast})


def raw_pair(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unequal field controls")
    delta = {}
    for k, x in a.items():
        y = b[k]
        if x["n"] != y["n"] or x["chars"] != y["chars"]:
            raise ValueError("Unequal control denominator")
        c = Counter(n=x["n"], chars=x["chars"])
        for metric in (
            "exact",
            "count",
            "delete",
            "insert",
            "replace",
            "amount_errors",
            "wrong_digits_or_sign",
        ):
            c[metric] = y.get(metric, 0) - x.get(metric, 0)
        c["edits"] = sum(c[k] for k in ("delete", "insert", "replace"))
        delta[k] = c
    return paired(delta, dict(exact=("exact", "n"), count=("count", "n"), cer=("edits", "chars")))


def raw_report(folder, manifest, controls):
    names = list(NAMES) + [n + "_light" for n in NAMES]
    contrast = [
        ("current", "student"),
        ("current_light", "student_light"),
        ("current", "current_light"),
        ("student", "student_light"),
        ("current", "student_light"),
    ]
    for q in ("_fp32_light", "_q_light"):
        names.extend([s + q for s in (*FIELD_SOURCE, *FINE_SOURCE)])
        contrast.extend(
            [
                (a + q, b + q)
                for a, b in (
                    ("extended_read", "screen"),
                    ("extended_read", "screen_more"),
                    ("screen", "screen_more"),
                    ("extended_read", "contrast_twin"),
                    ("screen_more", "contrast_twin"),
                    ("contrast_twin", "contrast_margin"),
                    ("extended_read", "contrast_margin"),
                )
            ]
        )
        contrast.extend(
            [
                (FIELD_SOURCE[i] + q, FIELD_SOURCE[j] + q)
                for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (4, 0), (4, 2))
            ]
        )
    series = {}
    stats = {}
    for k in names:
        v = read_json(folder / (k + ".json"))
        if v["manifest"] != manifest or v["sha256"] != controls[k.removesuffix("_light")]["model"]:
            raise ValueError("Raw result source changed")
        series[k] = v["pairs"]
        totals = Counter()
        for c in v["pairs"].values():
            totals.update(c)
        if dict(totals) != v["scores"]["readable"]:
            raise ValueError("Wrong raw comparison totals")
        stats[k] = v["scores"]
    return dict(models=stats, changes={a + "_to_" + b: raw_pair(series[a], series[b]) for a, b in contrast})


def form_report(root, profile, inv, frozen, printed=False):
    from .jp_forms import score

    folder = root / "jp" / "forms_exam"
    for name in ("manifest", "truth"):
        checked(folder / (name + ".json"), inv["forms"]["exam"][name])
    name = profile + ("_print" if printed else "")
    out = score(folder, read_json(root / "bench" / "forms" / (name + ".json")))
    readers = (
        {"print_only": frozen["printed"]["files"]["line_body.onnx"]}
        if printed
        else {k: frozen["line"][k]["line_body.onnx"] for k in ("student", "parent")}
    )
    timing = out["run"]
    if (
        timing["profile"] != profile
        or timing["binary"] != frozen["deploy"]["rust_binary"]
        or timing["pages"] != inv["forms"]["exam"]["pages"]
        or timing["workers"] != 4
        or timing["policy"] != frozen["deploy"]["distilled"]["student"]["risk_" + profile + ".json"]
        or timing["reader"] != readers
    ):
        raise ValueError("Non-frozen form run")
    data = out.pop("cluster")
    comparators = ("page", "first") if printed else ("page", "parent", "first")
    for row in data.values():
        for key in comparators:
            row[key] = row["exact_retry"] - row["exact_" + key]
        row["literal_gain"] = row["literal_layout"] - row["literal_retry"]
        row["literal_vs_page"] = row["literal_layout"] - row["literal_page"]
    out["paired"] = paired(data, {k: (k, "n") for k in (*comparators, "literal_gain", "literal_vs_page")})
    return out


def crop_report(base, frozen, inv):
    from . import crop_eval

    output = base / "bench" / "crops"
    records = {}
    for name in (*EVAL, "forms_exam", "inputs"):
        if name == "inputs":
            folder = base / "bench" / "typeset" / name
            source = read_json(folder / "inputs.json")
        elif name == "forms_exam":
            folder = base / "jp" / name
            source = inv["forms"]["exam"]
        else:
            folder = base / "fit" / name
            source = inv["fields"][name]
        receipt = read_json(output / (name + ".json"))
        clusters = defaultdict(lambda: defaultdict(Counter))
        if (
            receipt["arm"] != [frozen["crop_lock"], frozen["printed_lock"]]
            or any(
                receipt[k] != source[k] or receipt[k] != digest(folder / (k + ".json"))
                for k in ("manifest", "truth")
            )
            or receipt["observations"] != digest(output / (name + ".jsonl"))
            or receipt["groups"] != crop_eval.score(folder, output, clusters=clusters)
        ):
            raise ValueError("Mismatched independent reader")
        ci = {}
        for group, source_counts in clusters.items():
            for c in source_counts.values():
                c["gain"] = c["exact"] - c["primary"]
                if c["gain"] != c["fix"] - c["damage"] or c["reviewed"] != c["n"]:
                    raise ValueError("Unbalanced crop outcomes")
            ci[group] = paired(source_counts, dict(gain=("gain", "n"), accuracy=("exact", "n")))
        records[name] = {k: v for k, v in receipt.items() if not k.endswith("_batches")}
        records[name]["paired"] = ci
    return records


def build(root):
    folder = root / "bench"
    inv = read_json(folder / "inventory.json")
    frozen = read_json(checked(folder / "frozen.json", inv["frozen"]))
    controls = dict(
        frozen["controls"],
        current=dict(model=frozen["deploy"]["files"]["field.onnx"]),
        student=dict(model=frozen["deploy"]["distilled"]["student"]["field.onnx"]),
    )
    for k in EVAL:
        for part in ("manifest", "truth"):
            checked(root / "fit" / k / (part + ".json"), inv["fields"][k][part])
    for k in LINE_TESTS:
        checked(root / "jp" / k / "manifest.json", inv["lines"][k]["manifest"])
    lines = {k: line_report(root / "jp" / k) for k in LINE_TESTS}
    for table in lines.values():
        for k, m in table["models"].items():
            if k.removesuffix("_retry") in PRINT_READERS:
                expected = controls[k.removesuffix("_retry")]["model"]
            elif k in JP_SOURCE:
                expected = controls[k]["model"]
            elif k in frozen["mains"]:
                expected = frozen["mains"][k]
            else:
                expected = frozen["line"]["parent" if k == PARENT else "student"]["line_body.onnx"]
            if m["body"] != expected:
                raise ValueError("Japanese reader is not the frozen one")
    profiles = {}
    for profile in PROFILES:
        profiles[profile] = {}
        for s in EVAL:
            runs = [folder / n / profile / s for n in NAMES]
            result = compare_fields(root / "fit" / s, runs)
            for i, k in enumerate(NAMES):
                run = result[k]["run"]
                bundle = frozen["deploy"]["distilled"]["student"] if i else frozen["deploy"]["files"]
                if (
                    run["model"] != controls[k]["model"]
                    or run["policy"] != bundle["risk_" + profile + ".json"]
                ):
                    raise ValueError("Reader changed")
            profiles[profile][s] = result
    raw = {
        k: raw_report(folder / "raw" / k, inv["fields"][k]["manifest"], controls)
        for k in ("exam", "formatcheck")
    }
    return dict(
        frozen_sha256=inv["frozen"],
        fixed_utc=frozen["fixed_utc"],
        inventory=digest(folder / "inventory.json"),
        bootstrap=dict(
            n=B,
            seed=SEED,
            unit="source page or line with all paired variants",
            interval="percentile 95%, descriptive, unadjusted",
        ),
        fields=profiles,
        independent=crop_report(root, frozen, inv),
        forms={p: form_report(root, p, inv, frozen) for p in PROFILES},
        print_forms={p: form_report(root, p, inv, frozen, True) for p in PROFILES},
        lines=lines,
        raw=raw,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = build(args.root)
    dump(args.out, results)
    print("Wrote", args.out, digest(args.out))
