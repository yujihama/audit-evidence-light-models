"""Detect a damaged count head before promoting a field reader, independently of the CTC scores."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .sources import checked, dump, read_json

SEED = 6037131
COUNT = 512


def compare(reference, actual, lengths):
    values = []
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or not lengths.size or (lengths < 0).any() or not np.isfinite(lengths).all():
        raise ValueError("Invalid count references")
    for density in (reference, actual):
        if (
            density.ndim != 2
            or len(density) != len(lengths)
            or density.shape != reference.shape
            or not density.size
            or not np.isfinite(density).all()
            or density.min() < 0
            or density.max() > 1
        ):
            raise ValueError("Invalid density map")
        values.append(density.sum(1, dtype=np.float64))
    a, b = values
    err = np.abs(b - a)
    result = dict(
        n=len(a),
        float_correct=int((np.rint(a) == lengths).sum()),
        correct=int((np.rint(b) == lengths).sum()),
        mean_shift=float(err.mean()),
        p95_shift=float(np.quantile(err, 0.95)),
        over_one=int((err > 1.0).sum()),
    )
    # This sanity gate catches collapsed quantization. Accuracy is measured on separate data.
    result["pass"] = bool(
        result["mean_shift"] < 0.25
        and result["p95_shift"] < 0.60
        and result["correct"] >= result["float_correct"] - 0.06 * len(a)
        and result["correct"] >= 0.85 * len(a)
    )
    return result


def probes():
    from field_audit.train import batches
    from field_audit.synth import fonts

    stream = batches(fonts(), SEED, 32, native=True, compact=True)
    strips = []
    labels = []
    for _ in range(100):
        images, _, lengths, _, rejected = next(stream)
        ok = rejected.numpy() == 0
        strips.extend(images.numpy()[ok])
        labels.extend(lengths.numpy()[ok])
        if len(strips) >= COUNT:
            break
    x = np.stack(strips[:COUNT])
    y = np.asarray(labels[:COUNT], dtype="<i8")
    if len(x) != COUNT or not (y == 0).any() or not (y >= 9).any():
        raise ValueError("Missing count controls")
    return (
        [{"ink": i.astype("f") / 255.0} for i in np.split(x, COUNT // 32)],
        y,
        hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
    )


def assess(root, required, optional=()):
    from .count_bias import measure

    batches, labels, h = probes()
    report = dict(seed=SEED, probes=h, results={})
    cache = {}

    def count(path):
        meta = read_json(path / "train.json")
        pin = meta["sha256"]
        model = checked(path / "field.onnx", pin)
        if pin not in cache:
            cache[pin] = measure(model, batches, ("density",))[0]
        return cache[pin], meta

    for name in (*required, *optional):
        q, meta = count(root / "run" / name)
        base = name.rsplit("_", 1)[0]
        ref, parent = count(root / "run" / base)
        if meta["quantized_from"] != parent["sha256"]:
            raise ValueError("Incorrect floating-point reference")
        results = compare(ref, q, labels)
        report["results"][name] = dict(
            **results, sha256=meta["sha256"], parent=parent["sha256"], required=name in required
        )
        if name in required and not results["pass"]:
            raise ValueError(f"Count head failed for {name} {results}")
    return report


def selected(root):
    from field_audit import bundle, printed as crop_only
    from .crop_fit import MODELS

    report = assess(root, MODELS)
    for folder, name in zip((bundle.DISTILLED, crop_only.SUPPLEMENT), MODELS, strict=True):
        checked(folder / "field.onnx", report["results"][name]["sha256"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--other", action="append", default=[])
    args = p.parse_args()
    from .crop_fit import MODELS

    result = assess(args.root, MODELS, args.other)
    dump(args.out, result)
    for name, s in result["results"].items():
        print(name, s["float_correct"], s["correct"], round(s["mean_shift"], 3), s["pass"])
