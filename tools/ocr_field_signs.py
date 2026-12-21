"""Post-evaluation inspection of signed amounts. No output from this tool enters OCR."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ocr.field_audit.evaluate import amount_digits, edit, ratio
from ocr.field_audit.evidence import norm
from ocr.field_audit.provenance import digest


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mark_pixels(data, truth, docs):
    """Measure unprocessed pixels in the annotated sign box on both registered images."""
    marks = defaultdict(dict)
    for key, doc in docs.items():
        page = doc["pages"][0]
        path = data / doc["file"]
        if doc["file"] != key + ".png" or Path(key).name != key or digest(path) != doc["sha256"]:
            raise ValueError("Source image changed")
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gt = truth[key]
        pair, view = gt["pair"], gt["version"]
        if gt["fields"] != truth[pair + "-clean"]["fields"] or im.shape != (
            page["height"],
            page["width"],
        ):
            raise ValueError("Unpaired reference")
        for f in page["fields"]:
            label = gt["fields"][f["id"]]
            if f["kind"] != "amount" or not label["text"].startswith("-"):
                continue
            x, y, r, b = label["glyphs"][0]
            crop = im[y:b, x:r]
            if not crop.size or crop.shape != (b - y, r - x):
                raise ValueError("Missing annotated sign box")
            marks[pair, f["id"]][view] = int(np.count_nonzero(crop < 247))
    if not marks or any(set(views) != {"clean", "fax"} for views in marks.values()):
        raise ValueError("Missing scan pair")
    return marks


def score(folder, data, truth, docs, marks):
    from ocr.field_audit.ledger import apply_amount_review, field_complete

    policies = {p: Counter() for p in ("model", "binary", "degraded", "all")}
    signs, seen = Counter(), set()
    with (folder / "observations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            page = json.loads(line)
            key = page["id"]
            gt = truth[key]
            if (
                key in seen
                or page["sha256"] != docs[key]["sha256"]
                or [f["id"] for f in page["fields"]] != list(gt["fields"])
            ):
                raise ValueError("Unexpected document or field identity")
            seen.add(key)
            image = cv2.imread(str(data / docs[key]["file"]), cv2.IMREAD_COLOR)
            for policy, counts in policies.items():
                closed, wrong = True, False
                for original in page["fields"]:
                    f = apply_amount_review(original, None if policy == "model" else policy, image=image)
                    actual = f["auto_value"]
                    expected = norm(gt["fields"][f["id"]]["text"])
                    closed &= field_complete(f)
                    counts["fields"] += 1
                    amount = f["kind"] == "amount"
                    if policy == "model" and amount and gt["version"] == "fax" and expected.startswith("-"):
                        n = marks[gt["pair"], f["id"]]
                        empty = n["fax"] == 0 and n["clean"] > 0
                        signs.update(
                            signed=1,
                            clean_box_empty=int(n["clean"] == 0),
                            empty_in_fax_only=int(empty),
                            empty_held=int(empty and actual is None),
                            empty_candidate_lacks_sign=int(empty and not f["candidate"].startswith("-")),
                            empty_wrong_sign_accepted=int(
                                empty and actual is not None and not actual.startswith("-")
                            ),
                        )
                    if actual is None:
                        wrong |= bool(f["status"] == "確認済み空欄" and expected)
                        continue
                    guessed = norm(actual)
                    mistake = guessed != expected
                    wrong |= mistake
                    counts.update(
                        accepted=1,
                        accepted_correct=int(not mistake),
                        accepted_amount=int(amount),
                        accepted_amount_wrong=int(amount and mistake),
                        accepted_D_or_amount=int(
                            mistake
                            and (
                                edit(expected, guessed)["delete"] > 0
                                or (amount and amount_digits(expected) != amount_digits(guessed))
                            )
                        ),
                    )
                counts.update(complete=int(closed), complete_wrong=int(closed and wrong))
    measured = load(folder / "metrics.json")
    model = policies["model"]
    if seen != set(docs) or any(v != (measured["all"] | measured["pages"])[k] for k, v in model.items()):
        raise ValueError("Standalone analysis disagrees with locked evaluation")
    for result in policies.values():
        result["new_holds"] = model["accepted"] - result["accepted"]
        result["automatic_rate"] = ratio(result["accepted"], result["fields"])
        result["accepted_accuracy"] = ratio(result["accepted_correct"], result["accepted"])
    return dict(signs=signs, review=policies)


def analyze(root, experiment):
    from ocr.field_audit.scan import load_scan

    lock = experiment / "frozen.json"
    state = load(lock)["state"]
    data = root / "confirm"
    labels, manifest = data / "truth.json", data / "manifest.json"
    info = state["corpus"]["confirm"]
    if (
        state["primary"] != "confirm"
        or digest(lock) != load(experiment / "finished.json")["frozen"]
        or digest(labels) != info["truth_sha256"]
        or digest(manifest) != info["manifest_sha256"]
    ):
        raise ValueError("Expected a completed confirmation run and unchanged fixtures")
    docs = {d["id"]: d for d in load(manifest)["documents"]}
    truth = load(labels)
    marks = mark_pixels(data, truth, docs)
    result = dict(
        frozen=digest(lock),
        scan=load_scan()[1],
        note="Post-hoc policy replay, not a new independent evaluation. Sign box ink is gray < 247.",
    )
    for profile in ("int8", "std"):
        for engine in ("rust1", "python1"):
            tag = f"confirm-{profile}-{engine}"
            result[tag] = score(experiment / tag, data, truth, docs, marks)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    result = analyze(args.root, args.experiment)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
