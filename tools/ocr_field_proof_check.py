"""Replay the two supplementary release decisions using archived recognizer outputs only.

No training checkpoint, source bitmap, network access, or OCR inference is required.
The report verification is relative to the supplied trial receipts and archive index.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocr"))

from field_distill.sources import checked, digest, read_json  # noqa: E402
from field_lens import evaluate as glyph, study  # noqa: E402
from field_rescan import development, evaluate as jp, HERE  # noqa: E402


def verify_lines(home):
    folder = home / "proof"
    choice_path = home / "choice.json"
    answer = read_json(folder / "comparison.json")
    choice = read_json(checked(choice_path, answer["choice"]))
    manifest = read_json(checked(folder / "manifest.json", answer["manifest"]))
    arms = (jp.BASE, *jp.ARMS)
    rows = manifest["rows"]
    if (
        manifest["selection"] != answer["choice"]
        or manifest["fonts"] != jp.PROOF_FONTS
        or manifest["ties"] != answer["ties"]
        or len(rows) != (jp.N + jp.EMPTY) * 2 * len(jp.MODES)
        or manifest["labels"] != 2 * jp.N
        or choice["selection"] != development.SELECTION
        or choice["code"] != {p.name: digest(p) for p in HERE.glob("*.py")}
        or set(choice["readers"]) != set(arms)
        or set(choice["results"]) != set(arms)
        or set(answer["counts"]) != set(arms)
        or not (answer["winner"] == choice["chosen"] == development.compare(choice["results"]))
    ):
        raise ValueError("Changed line selection, code or sample counts")
    for i, r in enumerate(rows):
        line, mode = divmod(i, len(jp.MODES))
        group, k = divmod(line, 2)
        _, px, kind, texts = jp.sample(group)
        expected = group, k, jp.MODES[mode], "".join(texts[k]), px, kind
        if tuple(r[f] for f in ("group", "variant", "mode", "text", "px", "kind")) != expected:
            raise ValueError("Inconsistent order or label in the paired line experiment")
    preds = {}
    for arm in arms:
        summary = answer["counts"][arm]
        pin = summary["predictions"]
        rec = read_json(checked(folder / (arm + ".json"), pin))
        preds[arm] = rec.pop("outputs")
        if (
            rec["arm"] != choice["readers"][arm]
            or rec["manifest"] != answer["manifest"]
            or rec["threads"] != 4
            or len(set(rec["affinity"])) != 4
            or dict(rec, groups=jp.grade(rows, preds[arm]), predictions=pin) != summary
        ):
            raise ValueError(f"Inconsistent outputs for {arm}")
    pairs = [(jp.BASE, name) for name in jp.ARMS] + [
        ("repeat", "flat"),
        ("flat", "paper"),
        ("repeat", "paper"),
    ]
    contrasts = {a + "_to_" + b: jp.change(rows, preds[a], preds[b]) for a, b in pairs}
    accepted = jp.eligible(choice["chosen"], answer["counts"], contrasts)
    if contrasts != answer["paired"] or accepted != answer["eligible"]:
        raise ValueError("Line accuracy, interval or release decision changed")
    return choice["chosen"], accepted


def verify_digits(home):
    folder = home / "proof"
    answer = read_json(folder / "results.json")
    seal = read_json(checked(folder / "sealed.json", answer["sealed"]))
    choice = read_json(checked(home / "choice.json", seal["choice"]))
    for k in ("manifest", "truth"):
        checked(folder / (k + ".json"), seal[k])
    record = read_json(checked(folder / "outputs.json", answer["outputs"]))
    selected = study.winner(choice["candidates"])
    if (
        record["registry"] != choice["models"]
        or set(choice["models"]) != set(study.ARMS)
        or set(choice["candidates"]) != set(study.ARMS)
        or set(answer["models"]) != set(study.ARMS)
        or record["manifest"] != seal["manifest"]
        or not (record["source"] == choice["sources"] == study.sources())
        or not (selected == choice["selected"] == answer["selected"])
    ):
        raise ValueError("Incorrect patch model, policy or input")
    policies = {k: choice["candidates"][k]["cutoffs"] for k in study.ARMS}
    all_rows = glyph.summarize(folder, record, policies)
    checks = glyph.gate(all_rows[selected]) if selected else {"development": False}
    if all_rows != answer["models"] or checks != answer["checks"] or all(checks.values()) != answer["passed"]:
        raise ValueError("Patch totals, interval or release decision changed")
    return selected, all(checks.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print("Verified additional Japanese comparison", *verify_lines(args.folder / "separate"), flush=True)
    print("Verified additional glyph comparison", *verify_digits(args.folder / "lens"), flush=True)


if __name__ == "__main__":
    main()
