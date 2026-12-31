"""Freeze dev-selected readers, render fresh cases and measure each CPU run in a separate process (Linux).

Run the phases sequentially. The frozen receipts are also useful for resuming an interrupted comparison.
"""

import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys

from field_audit import bundle, line_review, print_only, printed as crop_only
from .print_release import PRINT_READERS, check_run
from field_audit.image import MODEL, ROOT
from field_audit.evidence import norm
from field_audit.provenance import PROFILES
from field_audit.verify import inventory as deployed
from . import fixtures, jp_eval, jp_widths, jp_forms, jp_short, jp_styles, jp_slots, styles
from .sources import TEACHER_SHA, checked, digest, dump, read_json, risk_sources

DEV = ("drill", "formatdev", "shapedev", "punctdev")
EVAL = ("exam", "formatcheck", "symbols", "punct")
LONG_RUNS = ("sustained", "recaptured", "ruled", "reinforced")
LINE_TESTS = {
    "exam": "jp_eval",
    "widths_exam": "jp_widths",
    "isolated_exam": "jp_short",
    "type_exam": "jp_styles",
    "slots_exam": "jp_slots",
}
JP_SOURCE = (
    "augflat",
    "augflat_kd",
    "augmix",
    "augmix_kd",
    "augpaper",
    "augpaper_kd",
    "augreference",
    "ctxflat",
    "ctxflat_kd",
    "ctxmix",
    "ctxmix_kd",
    "ctxreference",
    *LONG_RUNS,
)
# Four factorial arms plus the paired reference control. The local context, IDs and budget are fixed.
FIELD_SOURCE = ("balanced_uniform", "balanced_uniform_kd", "balanced_paper", "balanced", "balanced_reference")


# Additional, longer series with the same 24 original scans plus zero, 8 or 16 small prints per batch.
MARGINS = {"contrast_twin": 0.0, "contrast_margin": 0.035}
FINE_SOURCE = {"extended_read": 0, "screen": 8, "screen_more": 16, **dict.fromkeys(MARGINS, 0)}


def check_counterprint(path, slot, weight):
    from .contrast import N, SEED

    pin = read_json(Path(__file__).with_name("contrast.lock.json"))["sha256"]
    record = read_json(checked(path / "input.json", pin))
    if (
        record["pairs"] != N
        or record["seed"] != SEED
        or slot["input"] != pin
        or slot["margin_weight"] != weight
        or slot["dose"] != 16
        or slot["draws"] != 16 * 16000
        or slot["distinct"] != 2 * N
        or slot["eligible"] != record["eligible"]
        or slot["margin"] != (2.0 if weight else None)
        or not 0 < slot["paired_teacher"] <= slot["pairs"] <= slot["draws"] // 2
    ):
        raise ValueError("Unmatched contrastive prints")


def fine_readers(root):
    data_pin = read_json(Path(__file__).with_name("microprint.lock.json"))["sha256"]
    extra = read_json(checked(root / "smallprint" / "input.json", data_pin))
    cache = read_json(Path(__file__).with_name("cache.lock.json"))["paper"]
    if extra["pairs"] != 65536 or extra["totals"]["masked"] >= 2 * extra["pairs"]:
        raise ValueError("Missing small-print contrasts")
    results = {}
    for name, dose in FINE_SOURCE.items():
        for tag, folder in (("_fp32", name), ("_q", name + "_q")):
            path = root / "run" / folder
            info = read_json(path / "train.json")
            checked(path / "field.onnx", info["sha256"])
            expected = (
                dict(input=data_pin, dose=dose, draws=dose * 16000, distinct=min(131072, dose * 16000))
                if dose
                else None
            )
            if name in MARGINS:
                check_counterprint(root / "contrast", info["contrast"], MARGINS[name])
            if (
                bool(info.get("contrast")) != (name in MARGINS)
                or info["data"]["arm"] != "paper"
                or info["data"]["cache"] != cache
                or info["data"]["paper"] != extra["paper"]
                or info.get("microprint") != expected
                or not info["distillation"]
                or info["distillation"]["weight"] != 0.04
                or info["distillation"]["aligned"] <= 0
                or info["distillation"]["teacher_checkpoint_sha256"] != TEACHER_SHA
                or info["init_checkpoint_sha256"] != TEACHER_SHA
                or info["lr"] != 0.00036
                or info["workers"] != 3
                or info["seed"] != 8694011
                or info["steps"] != 16000
                or info["hard"] != 24
                or info["batch"] != 64
                or info["variety"] != 0.50
                or info["twins"] != 0.40
                or not info["context"]
                or info["compact"]
                or tag == "_q"
                and info["quantized_from"] != results[name + "_fp32"]["model"]
            ):
                raise ValueError("Unmatched small-print control")
            results[name + tag] = dict(recipe=digest(path / "train.json"), model=info["sha256"])
    return results


def models(root):
    result = fine_readers(root)
    for name in FIELD_SOURCE:
        expected_data = (
            "reference" if name.endswith("_reference") else "uniform" if "uniform" in name else "paper"
        )
        for tag, folder in (("_fp32", name), ("_q", name + "_countfit_q")):
            path = root / "run" / folder
            info = read_json(path / "train.json")
            checked(path / "field.onnx", info["sha256"])
            if (
                info["data"]["arm"] != expected_data
                or bool(info["distillation"]) != (name == "balanced" or name.endswith("_kd"))
                or info["lr"] != 0.00055
                or info["workers"] != 3
                or info["seed"] != 8694011
                or info["steps"] != 8000
                or info["hard"] != 24
                or info["batch"] != 64
                or info["variety"] != 0.42
                or info["twins"] != 0.38
                or not info["context"]
                or info["compact"]
            ):
                raise ValueError("Unmatched field ablation")
            result[name + tag] = dict(recipe=digest(path / "train.json"), model=info["sha256"])
    for name in JP_SOURCE:
        folder = root / "jp" / name
        info = read_json(folder / "transfer.json")
        checked(folder / "line_body.onnx", info["body"])
        extended = name in LONG_RUNS
        context = name.startswith("ctx") or extended
        kd = extended or name.endswith("_kd")
        expected_source = (
            "mixed"
            if extended
            else {"flat": "uniform", "mix": "mixed", "paper": "paper", "reference": "reference"}[
                name.split("_")[0][3:]
            ]
        )
        has_single = name in ("ruled", "reinforced")
        for key, used in (("press", name == "recaptured" or has_single), ("singles", has_single)):
            evidence = info.get(key)
            pin = read_json(Path(__file__).with_name(key + ".lock.json"))["sha256"] if used else None
            if (evidence or {}).get("input") != pin or (
                used and not 0 < evidence["distinct"] <= evidence["draws"]
            ):
                raise ValueError("Unverified second exposure or character sample")
        if has_single and (
            info["press"] != read_json(root / "jp" / "recaptured" / "transfer.json")["press"]
            or info["singles"]["distinct"] != 16384
            or info["singles"]["draws"] != 32000
        ):
            raise ValueError("Character experiment differs in its hard sample stream")
        if name == "reinforced":
            weaker = read_json(root / "jp" / "ruled" / "transfer.json")
            if (
                info["singles"] != weaker["singles"]
                or info["history"][-1]["aligned"] != weaker["history"][-1]["aligned"]
            ):
                raise ValueError("Mismatched distillation observations")
        jp_eval.check_reader(folder)
        expected = 251418 if context else 190002
        extra = read_json(Path(__file__).with_name("extra.lock.json"))["sha256"]
        context_pin = read_json(Path(__file__).with_name("context.lock.json"))["sha256"] if context else None
        scans = read_json(Path(__file__).with_name("scans.lock.json"))
        if (
            info["source"] != expected_source
            or bool(info["distillation"]) != kd
            or info["seed"] != 4599126
            or info["lr"] != 0.00014
            or (info["hard"], info["clean"], info["blank"]) != (24, 8, 2)
            or info["distinct"] != expected
            or info["extra"] != extra
            or info.get("context") != context_pin
            or info["scans"] != scans
            or info["weight"] != (0.36 if extended and name != "reinforced" else 1.4 if kd else 0)
            or info["steps"] != (32000 if extended else 16000)
            or info["candidates"] != expected
        ):
            raise ValueError("Unmatched line ablation")
        result[name] = dict(recipe=digest(folder / "transfer.json"), model=info["body"])
    draws = {False: set(), True: set()}
    for name in PRINT_READERS:
        folder = root / "jp" / name
        info = check_run(folder)
        ext = info.get("continuation", {})
        if "average" not in info:
            draws[bool(ext)].add((tuple(sorted(info["draws"].items())), tuple(ext.get("paired_slots", ()))))
        result[name] = dict(recipe=digest(folder / "training.json"), model=info["models"]["line_body.onnx"])
    selected = print_only.verify()
    if any(len(v) != 1 for v in draws.values()) or not any(
        result[name]["recipe"] == selected["recipe"] for name in PRINT_READERS
    ):
        raise ValueError("Print training runs are unpaired, or the chosen reader differs")
    return result


def freeze(root, risk, binary):
    target = root / "bench"
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Use a fresh benchmark directory")
    if any((root / "fit" / s).exists() for s in EVAL) or any(
        (root / "jp" / s).exists() for s in (*LINE_TESTS, "forms_exam")
    ):
        raise FileExistsError("Reserve the evaluation folders until after model selection")
    from .density_guard import selected

    risk_sources(risk)
    counts = selected(root)
    from .print_selection import select

    choice = select(root / "jp")
    if (
        choice != read_json(root / "jp" / "selection-frozen.json")
        or choice["readers"][choice["chosen"]]["recipe"] != print_only.verify()["recipe"]
    ):
        raise ValueError("Staged print model differs from development selection")
    audit = deployed(binary=binary, check_fonts=True, distilled=True)
    jp = line_review.verify()
    pin = dict(
        fixed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        deploy=audit,
        count_guard=counts,
        selection=digest(root / "jp" / "selection-frozen.json"),
        line=jp,
        printed=print_only.verify(),
        crop=crop_only.verify()[0],
        crop_lock=digest(crop_only.LOCK),
        printed_lock=digest(print_only.LOCK),
        mains={p.name: digest(p / "line_body.onnx") for p in jp_eval.MAIN_READERS},
        controls=models(root),
        field_lock=digest(bundle.LOCK),
        jp_lock=digest(line_review.LOCK),
        shared_reader=digest(ROOT / "ocr_pipe.py"),
        runner=digest(Path(__file__)),
        retry=line_review.RETRY_BELOW,
        documents={s: fixtures.DOCS[s] for s in EVAL},
        split_seeds={s: fixtures.SEEDS[s] for s in EVAL},
        source=digest(risk / "manifest.json"),
        code={
            str(f.relative_to(ROOT)): digest(f)
            for d in (ROOT / "field_audit", ROOT / "field_distill")
            for f in sorted(d.glob("*.py"))
            if f.name not in {"report.py", "benchmark.py"} or d.name == "field_audit"
        },
    )
    target.mkdir(parents=True, exist_ok=True)
    dump(target / "frozen.json", pin)
    print("Frozen receipt", digest(target / "frozen.json"), flush=True)


def verify(root, risk, binary):
    manifest = read_json(root / "bench" / "frozen.json")
    checked(binary, manifest["deploy"]["rust_binary"])
    checked(root / "jp" / "selection-frozen.json", manifest["selection"])
    checked(bundle.LOCK, manifest["field_lock"])
    checked(crop_only.LOCK, manifest["crop_lock"])
    checked(print_only.LOCK, manifest["printed_lock"])
    checked(line_review.LOCK, manifest["jp_lock"])
    checked(ROOT / "ocr_pipe.py", manifest["shared_reader"])
    checked(Path(__file__), manifest["runner"])
    checked(risk / "manifest.json", manifest["source"])
    for filename, h in manifest["code"].items():
        checked(ROOT / filename, h)
    if (
        models(root) != manifest["controls"]
        or line_review.verify() != manifest["line"]
        or print_only.verify() != manifest["printed"]
        or crop_only.verify()[0] != manifest["crop"]
        or line_review.RETRY_BELOW != manifest["retry"]
        or deployed(binary=binary, check_fonts=True, distilled=True) != manifest["deploy"]
    ):
        raise ValueError("Frozen reader changed")


def prepare(root, risk):
    data = root / "fit"
    jp = root / "jp"
    for s in EVAL:
        dest = data / s
        if not dest.exists():
            fixtures.generate_set(dest, s)
    splits = fixtures.inventory(
        [risk, *[data / s for s in ("risk", "cropvar", "calibrate", "tune", *DEV, *EVAL)]]
    )
    for s in EVAL:
        k = 2 if s == "formatcheck" else len(fixtures.MODES)
        if splits[s]["pages"] != fixtures.DOCS[s] * k:
            raise ValueError("Missing held-out page")
    if not (jp / "exam").exists():
        jp_eval.generate(jp, "exam")
    if not (jp / "widths_exam").exists():
        jp_widths.generate(jp, "exam")
    if not (jp / "isolated_exam").exists():
        jp_short.generate(jp, "exam")
    if not (jp / jp_styles.NAME).exists():
        jp_styles.generate(jp)
    if not (jp / "forms_exam").exists():
        jp_forms.generate(jp, "exam")
    forms = {s: jp_forms.inspect(jp, s) for s in ("dev", "exam")}
    refs = read_json(jp / "train" / "originals.json") + jp_eval.extra_training(jp / "extra")
    refs.extend(jp_eval.extra_training(jp / "context"))
    used = {norm(r["text"]) for r in refs}
    if len({r["clean_sha256"] for r in refs}) != len(refs):
        raise ValueError("Repeated training bitmap")
    # Alternate prints reuse only training row IDs. The paired comparison must never
    # see a training raster in either line benchmark, including reprints in another font.
    alternate = jp / "newprint"
    pin = read_json(Path(__file__).with_name("newprint.lock.json"))["sha256"]
    recipe = read_json(checked(alternate / "input.json", pin))
    views = read_json(checked(alternate / "views.json", recipe["views"]))
    if (
        len(views) != recipe["lines"]
        or len({r["original"] for r in views}) != len(views)
        or any(
            not 0 <= r["original"] < len(refs)
            or r["face"] == refs[r["original"]]["face"]
            or r["face"] not in recipe["faces"]
            for r in views
        )
    ):
        raise ValueError("Alternate prints have the wrong source or typeface")
    bitmap = {r["clean_sha256"] for r in refs + views}
    order = [r["original"] for r in views]
    del views
    more = jp / "newstyles"
    source = read_json(Path(__file__).with_name("newstyles.lock.json"))["sha256"]
    extra = read_json(checked(more / "input.json", source))
    variants = read_json(checked(more / "views.json", extra["views"]))
    if (
        extra["styles"] != styles.PIN
        or set(extra["faces"]) != set(styles.verify(root / "styles"))
        or [r["original"] for r in variants] != order
        or any(r["face"] not in extra["faces"] for r in variants)
    ):
        raise ValueError("Unaudited supplementary print styles")
    bitmap.update(r["clean_sha256"] for r in variants)
    del variants
    from . import jp_marks

    new_texts, clean, marks = jp_marks.audit(jp, refs)
    used.update(new_texts)
    bitmap.update(clean)
    for s in ("forms_dev", "forms_exam"):
        labels = read_json(jp / s / "truth.json")
        phrases = {
            norm(v)
            for row in labels.values()
            for key, v in row["fields"].items()
            if key.endswith("jp_line") and v
        }
        if used.intersection(phrases):
            raise ValueError("Japanese form repeats a source string")
        used.update(phrases)
    lines = {}
    for s in ("dev", "widths_dev", "exam", "widths_exam"):
        file = jp / s / "manifest.json"
        data = read_json(file)["rows"]
        texts = {norm(r["text"]) for r in data if r["text"]}
        base_split = s.removeprefix("widths_")
        specification = jp_widths if s.startswith("widths_") else jp_eval
        n = specification.SIZES[base_split]
        if len(texts) != n or len(data) != (n + n // 8) * (
            len(jp_widths.STYLES) if specification is jp_widths else 1
        ):
            raise ValueError("Incomplete or repeated Japanese line")
        if texts.intersection(used):
            raise ValueError("Repeated Japanese source string")
        if bitmap.intersection(r.get("clean_sha256") for r in data if r["text"]):
            raise ValueError("Japanese evaluation repeats a training image")
        used.update(texts)
        lines[s] = dict(unique=len(texts), manifest=digest(file))
    if not (jp / jp_slots.NAME).exists():
        jp_slots.generate(jp)
    lines[jp_slots.NAME] = jp_slots.inspect(jp)
    if any(
        norm(r["text"]) in used for r in read_json(jp / jp_slots.NAME / "manifest.json")["rows"] if r["text"]
    ):
        raise ValueError("Reused reference in sign diagnostics")
    # This is a second typesetting of width-test strings. Report separately.
    lines[jp_styles.NAME] = jp_styles.inspect(jp)
    # Isolated glyphs repeat character identities on purpose. Withhold the renderings and typefaces.
    for s in ("dev", "exam"):
        lines["isolated_" + s] = jp_short.inspect(jp, s)
    if set(lines["isolated_dev"]["faces"]).intersection(lines["isolated_exam"]["faces"]):
        raise ValueError("Test typeface already seen during development")
    target = root / "bench" / "inventory.json"
    item = dict(
        fields=splits, lines=lines, forms=forms, marks=marks, frozen=digest(target.with_name("frozen.json"))
    )
    if target.exists() and read_json(target) != item:
        raise ValueError("Benchmark inputs changed")
    dump(target, item)
    print("Disjoint page and line sets", lines, flush=True)


def invoke(log, module, *args):
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", module, *map(str, args)]
    print(datetime.datetime.now().isoformat(timespec="seconds"), log.name, flush=True)
    with log.open("w", encoding="utf-8") as stream:
        p = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(log.read_text(encoding="utf8", errors="replace")[-1400:])
    print(log.read_text(encoding="utf8", errors="replace")[:230], flush=True)


def lines(root):
    jp = root / "jp"
    logs = root / "bench" / "logs"
    arms = [line_review.ORIGINAL, line_review.ADAPTED, *jp_eval.MAIN_READERS]
    for name, entry in LINE_TESTS.items():
        width = name == "widths_exam"
        module = "field_distill." + entry
        jobs = [(m, False) for m in (arms[::-1] if width else arms)] + [(line_review.ADAPTED, True)]
        jobs.extend([(jp / m, False) for m in (reversed(JP_SOURCE) if width else JP_SOURCE)])
        jobs.extend(
            (jp / name, retry)
            for name in (reversed(PRINT_READERS) if width else PRINT_READERS)
            for retry in (False, True)
        )
        for reader, retry in jobs:
            tag = reader.name + ("_retry" if retry else "")
            out = jp / name / (tag + ".json")
            if not out.exists():
                invoke(
                    logs / f"jp-{name}-{tag}.log",
                    module,
                    jp,
                    "exam",
                    "--model",
                    reader,
                    "--threads",
                    4,
                    *(["--retry"] if retry else []),
                )
            info = read_json(out)
            if (
                info["threads"] != 4
                or info["body"] != digest(reader / "line_body.onnx")
                or info["labels"] != digest(jp / name / "manifest.json")
                or bool(info.get("retry", info.get("retry_below"))) != retry
                or info["count"] != len(info["rows"])
            ):
                raise ValueError("Mismatched Japanese run")


def fields(root, binary):
    logs = root / "bench" / "logs"
    for i, s in enumerate(EVAL):
        for j, profile in enumerate(reversed(PROFILES)):
            # Swap order between splits and profiles to distribute warming effects.
            for new in (False, True) if (i + j) % 2 == 0 else (True, False):
                tag = "student" if new else "current"
                out = root / "bench" / tag / profile / s
                if not (out / "metrics.json").exists():
                    invoke(
                        logs / f"{profile}-{s}-{tag}.log",
                        "field_audit.benchmark",
                        root / "fit",
                        s,
                        out,
                        "--profile",
                        profile,
                        "--workers",
                        4,
                        "--field-threads",
                        4,
                        "--rust-bin",
                        binary,
                        "--recheck",
                        *(["--distilled"] if new else []),
                    )
                time = read_json(out / "timing.json")
                expected = bundle.DISTILLED if new else MODEL
                if (
                    time["profile"] != profile
                    or time["split"] != s
                    or time["affinity"] != sorted(os.sched_getaffinity(0))
                    or time["manifest"] != digest(root / "fit" / s / "manifest.json")
                    or time["truth"] != digest(root / "fit" / s / "truth.json")
                    or time["model"] != digest(expected / "field.onnx")
                    or time["policy"] != digest(expected / f"risk_{profile}.json")
                    or time["workers"] != 4
                    or time["field_threads"] != 4
                    or time["engine"] != "rust"
                    or time["recheck"] != digest(MODEL / "verify.onnx")
                    or time["shape"] != digest(expected / "marks.onnx")
                    or time["pairs"] != (digest(expected / "pairs.onnx") if new else None)
                ):
                    raise ValueError("Incorrect reader or timing environment")


def forms(root, binary):
    dest = root / "bench" / "forms"
    dest.mkdir(parents=True, exist_ok=True)
    for profile, printed in ((p, b) for p in PROFILES for b in (False, True)):
        name = profile + ("_print" if printed else "")
        path = dest / (name + ".json")
        if not path.exists():
            invoke(
                root / "bench" / "logs" / f"forms-{name}.log",
                "field_distill.jp_forms",
                root / "jp",
                "exam",
                "--binary",
                binary,
                "--out",
                path,
                "--profile",
                profile,
                *(["--printed"] if printed else []),
            )
        stats = jp_forms.score(root / "jp" / "forms_exam", read_json(path))
        if stats["run"]["affinity"] != sorted(os.sched_getaffinity(0)) or stats["run"]["profile"] != profile:
            raise ValueError("Mismatched Japanese page comparison")


def ablate(root):
    out = root / "bench" / "raw"
    logs = root / "bench" / "logs"
    for s in ("exam", "formatcheck"):
        for corrected in (False, True):
            options = {"current": MODEL / "field.onnx", "student": bundle.DISTILLED / "field.onnx"}
            if corrected:
                for arm in FINE_SOURCE:
                    options[arm + "_fp32"] = root / "run" / arm / "field.onnx"
                    options[arm + "_q"] = root / "run" / (arm + "_q") / "field.onnx"
                for arm in FIELD_SOURCE:
                    options[arm + "_fp32"] = root / "run" / arm / "field.onnx"
                    options[arm + "_q"] = root / "run" / (arm + "_countfit_q") / "field.onnx"
            args = []
            for name, path in options.items():
                args.extend(["--model", f"{name}={path}"])
            invoke(
                logs / f"raw-{s}-{int(corrected)}.log",
                "field_distill.compare",
                root / "fit" / s,
                out / s,
                "--threads",
                4,
                *(["--corrected"] if corrected else []),
                *args,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("risk", type=Path, help="Directory with the original, pinned risk pages")
    p.add_argument("binary", type=Path)
    p.add_argument(
        "phases",
        nargs="+",
        choices=("freeze", "prepare", "lines", "fields", "forms", "ablate", "replay", "typeset", "crop"),
    )
    args = p.parse_args()
    base, risk, binary = [v.resolve() for v in (args.root, args.risk, args.binary)]
    for name in args.phases:
        if name == "freeze":
            freeze(base, risk, binary)
            continue
        verify(base, risk, binary)
        if name == "prepare":
            prepare(base, risk)
            continue
        receipt = read_json(base / "bench" / "inventory.json")
        checked(base / "bench" / "frozen.json", receipt["frozen"])
        for s in EVAL:
            for part in ("manifest", "truth"):
                checked(base / "fit" / s / (part + ".json"), receipt["fields"][s][part])
        for s in LINE_TESTS:
            checked(base / "jp" / s / "manifest.json", receipt["lines"][s]["manifest"])
        if len(os.sched_getaffinity(0)) != 4:
            raise ValueError("Run the CPU comparisons on a fixed four-processor affinity")
        if name == "lines":
            lines(base)
        elif name == "fields":
            fields(base, binary)
        elif name in ("forms", "crop"):
            for part in ("manifest", "truth"):
                checked(base / "jp" / "forms_exam" / (part + ".json"), receipt["forms"]["exam"][part])
            if name == "forms":
                forms(base, binary)
            else:
                from .crop_eval import run

                run(base)
        elif name == "typeset":
            from .typeset import measure

            measure(base, binary)
        elif name == "replay":
            from .runtime import replay

            replay(base, binary, invoke)
        else:
            ablate(base)


if __name__ == "__main__":
    main()
