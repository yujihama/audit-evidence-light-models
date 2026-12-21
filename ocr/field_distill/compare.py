"""CPU-only, single-read comparison. A reader test is not an automatic-approval measurement."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rapidfuzz.distance import Levenshtein

from field_audit.image import CHARS, MODEL, normalize
from field_audit.observe import rule_mask
from field_audit.vision import prepare

from .sources import digest, dump, pixels, read_json


def greedy(ids):
    prev = 0
    text = []
    for i in ids:
        if i and i != prev:
            text.append(CHARS[i - 1])
        prev = i
    return "".join(text)


def generate(root, records, corrected=False):
    from field_audit.illumination import compensate

    for row in records:
        im = pixels(root, row)
        dark = im < 200
        page = row["pages"][0]
        for f in page["fields"]:
            x, y, r, b = f["box"]
            border = rule_mask(dark, f["box"])
            block = im[y:b, x:r]
            meta, ink, _ = prepare(block, page["rotation"], border)
            if corrected:
                ink = compensate(block, page["rotation"], border, meta, ink)
            yield row["id"], f["id"], f["kind"], normalize(ink)[0]


def make_inputs(root, cache, corrected=False):
    records = read_json(root / "manifest.json")["documents"]
    if len({o["id"] for o in records}) != len(records):
        raise ValueError("Duplicate input")
    cv2.setNumThreads(1)
    # No evaluation labels enter this cache.
    ids, fields, kinds, strips = zip(*generate(root, records, corrected))
    np.savez(
        cache,
        ids=ids,
        fields=fields,
        kinds=kinds,
        ink=np.asarray(strips)[:, None],
        manifest=digest(root / "manifest.json"),
    )


def read(path, strips, threads):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    if sess.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Use CPU for comparisons")
    for start in range(0, len(strips), 64):
        inputs = strips[start : start + 64].astype(np.float32) / 255.0
        logits, den, rej = sess.run(None, {"ink": inputs})
        if not all(np.isfinite(x).all() for x in (logits, den, rej)):
            raise ValueError("Nonfinite outputs")
        for ids, count, score in zip(logits.argmax(2).tolist(), den.sum(1), rej):
            yield greedy(ids), float(count), bool(score >= 0.0)


def check(truth, pred, count, rej, kind):
    c = Counter(
        n=1,
        exact=int(pred == truth),
        chars=len(truth),
        count=int(round(count) == len(truth)),
        reject=int(rej),
        wrong_kept=int(pred != truth and not rej),
    )
    if pred != truth:
        for op in Levenshtein.editops(truth, pred):
            c[op.tag] += 1
    if kind == "amount":
        c["amounts"] += 1
        c["amount_errors"] += int(pred != truth)
        c["wrong_digits_or_sign"] += int(
            "".join(x for x in pred if x in "+-0123456789") != "".join(x for x in truth if x in "+-0123456789")
        )
        c["sign_loss"] += int(truth.startswith("-") and not pred.startswith("-"))
    return c


def assess(model, folder, data, out, threads):
    keys = list(zip(data["ids"].tolist(), data["fields"].tolist(), data["kinds"].tolist()))
    outputs = list(read(model, data["ink"], threads))
    if len(keys) != len(outputs) or len(keys) != len(set(keys)):
        raise ValueError("Missing or repeated output")
    gt = read_json(folder / "truth.json")
    expected = [
        (d["id"], f["id"], f["kind"])
        for d in read_json(folder / "manifest.json")["documents"]
        for f in d["pages"][0]["fields"]
    ]
    if expected != keys:
        raise ValueError("Input cache changed")
    scores, by_pair = defaultdict(Counter), defaultdict(Counter)
    errors = []
    for (doc, field, kind), (pred, count, rej) in zip(keys, outputs):
        info = gt[doc]
        target = info["fields"][field]
        text, control = target["text"], target["control"]
        c = check(text, pred, count, rej, kind)
        if control:
            scores["control_" + control].update(c)
        if text and control not in ("unknown", "obscured"):
            for group in ("readable", info["version"], "kind_" + kind):
                scores[group].update(c)
            by_pair[info["pair"]].update(c)
        elif not text:
            scores["blank"].update(c)
        if text != pred:
            errors.append([doc, field, text, pred, rej])
    dump(
        out,
        dict(
            sha256=digest(model),
            manifest=str(data["manifest"]),
            inputs=len(keys),
            scores=scores,
            pairs=by_pair,
            errors=errors,
        ),
    )
    a = scores["readable"]
    print(
        out.stem,
        "known nonempty",
        a["exact"],
        "/",
        a["n"],
        "count",
        a["count"],
        "D/I/S",
        a["delete"],
        a["insert"],
        a["replace"],
        "amount errors",
        a["amount_errors"],
        flush=True,
    )


def evaluate(folder, out, models, threads, corrected=False):
    out.mkdir(parents=True, exist_ok=True)
    from field_audit import illumination

    revision = digest(Path(illumination.__file__))[:12]
    cache = out / (f"corrected.{revision}.npz" if corrected else "inputs.npz")
    if not cache.exists():
        make_inputs(folder, cache, corrected)
    with np.load(cache, allow_pickle=False) as data:
        if str(data["manifest"]) != digest(folder / "manifest.json"):
            raise ValueError("Wrong cache")
        for spec in models:
            name, path = spec.split("=", 1)
            if not name or not name.replace("_", "").isalnum():
                raise ValueError("Expected an identifier")
            assess(Path(path), folder, data, out / (name + ("_light" if corrected else "") + ".json"), threads)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--model", action="append")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--corrected", action="store_true")
    a = cli.parse_args()
    defaults = ["current=" + str(MODEL / "field.onnx"), "compact=" + str(MODEL / "verify.onnx")]
    evaluate(a.folder, a.out, a.model or defaults, a.threads, a.corrected)
