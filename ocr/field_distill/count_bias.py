"""Match the deployed density mass to its float parent on a fixed, training-only calibration stream.

Only the last affine map of the independent count head can change. No OCR transcript, inferred length,
development labels or output from evaluation are used to estimate this bias.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from field_audit.quantize import Calibration
from .sources import checked, digest, dump, read_json


def align(reference, actual):
    if (
        reference.shape != actual.shape
        or reference.ndim != 2
        or not reference.size
        or not np.isfinite([reference, actual]).all()
        or min(reference.min(), actual.min()) < 0
        or max(reference.max(), actual.max()) > 1
    ):
        raise ValueError("Invalid density maps")
    q = np.clip(actual.astype(np.float64), 1e-9, 1 - 1e-9)
    odds = (1 - q) / q
    target = reference.sum(1, dtype=np.float64)

    def residual(offset):
        return (1 / (1 + odds * np.exp(-offset))).sum(1) - target

    lo, hi = -1.0, 1.0
    if residual(lo).mean() > 0 or residual(hi).mean() < 0:
        raise ValueError("Excessive bias in count head")
    for _ in range(32):
        mid = (lo + hi) / 2
        if residual(mid).mean() > 0:
            hi = mid
        else:
            lo = mid
    return mid


def measure(path, samples, names=("logits", "density", "reject")):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        path if isinstance(path, bytes) else str(path), opts, providers=["CPUExecutionProvider"]
    )
    return tuple(
        np.concatenate(arrays) for arrays in zip(*(session.run(list(names), x) for x in samples), strict=True)
    )


def refit(model, samples, reference):
    """Gauss-Newton fit of the 1x1 density convolution. Preserve positions as well as total mass."""
    probe = copy.deepcopy(model)
    ((features, weights, constant),) = [
        n.input for n in probe.graph.node if n.name == "/density/density.1/Conv" and n.op_type == "Conv"
    ]
    (w,) = [x for x in model.graph.initializer if x.name == weights]
    (b,) = [x for x in model.graph.initializer if x.name == constant]
    if list(w.dims) != [1, 48, 1, 1] or sum(weights in n.input for n in probe.graph.node) != 1:
        raise ValueError("Invalid density head")
    probe.graph.output.append(
        onnx.helper.make_tensor_value_info(features, onnx.TensorProto.FLOAT, [None, 48, 1, None])
    )
    (x,) = measure(probe.SerializeToString(), samples, (features,))
    design = np.concatenate((x[:, :, 0, :].transpose(0, 2, 1), np.ones((*reference.shape, 1))), axis=2)
    initial = np.r_[numpy_helper.to_array(w).ravel(), numpy_helper.to_array(b)].astype(np.float64)
    coef = initial.copy()
    ridge = 2.0
    for _ in range(6):
        pred = 1 / (1 + np.exp(np.clip(-(design @ coef), -60.0, 60.0)))
        # Fit only the independent density predictions of the verified floating-point parent.
        residual = reference - pred
        jac = design * (pred * (1 - pred))[:, :, None]
        grouped = jac.sum(1)
        per_frame = jac.reshape(-1, len(coef))
        lhs = grouped.T @ grouped + 2 * per_frame.T @ per_frame + ridge * np.eye(len(coef))
        rhs = grouped.T @ residual.sum(1) + 2 * per_frame.T @ residual.ravel() + ridge * (initial - coef)
        coef += np.linalg.solve(lhs, rhs)
    if not np.isfinite(coef).all():
        raise ValueError("Nonfinite count model")
    w.CopyFrom(numpy_helper.from_array(coef[:-1].reshape(w.dims).astype(np.float32), name=weights))
    b.CopyFrom(numpy_helper.from_array(coef[-1:].astype(np.float32), name=constant))
    return measure(model.SerializeToString(), samples, ("density",))[0]


def calibrate(parent, quantized, out, *, fit=False):
    base = read_json(parent / "train.json")
    meta = read_json(quantized / "train.json")
    config = meta["quantization"]
    if (
        base["sha256"] != meta["quantized_from"]
        or len(config.get("float_convolutions", [])) != 2
        or config["seed"] != 570319
        or "density_calibration" in config
    ):
        raise ValueError("Need a matching quantized field reader with a float density head")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    samples = list(iter(Calibration().get_next, None))
    ref = measure(checked(parent / "field.onnx", base["sha256"]), samples)[1]
    path = checked(quantized / "field.onnx", meta["sha256"])
    logits, old, reject = measure(path, samples)
    if len(ref) != config["samples"]:
        raise ValueError("Wrong calibration batch")
    model = onnx.load(path)
    (name,) = [
        n.input[2] for n in model.graph.node if n.name == "/density/density.1/Conv" and n.op_type == "Conv"
    ]
    (bias,) = [f for f in model.graph.initializer if f.name == name]
    predicted = refit(model, samples, ref) if fit else old
    raw = numpy_helper.to_array(bias)
    if (
        raw.shape != (1,)
        or raw.dtype != np.float32
        or sum(name in node.input for node in model.graph.node) != 1
    ):
        raise ValueError("Unexpected density bias")
    offset = align(ref, predicted)
    bias.CopyFrom(numpy_helper.from_array(raw + np.float32(offset), name=name))
    out.mkdir(parents=True, exist_ok=True)
    target = out / "field.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, target)
    logits2, now, reject2 = measure(target, samples)
    before, after = [(v - ref).astype(np.float64).sum(1) for v in (old, now)]
    if (
        not np.array_equal(logits, logits2)
        or not np.array_equal(reject, reject2)
        or abs(after.mean()) > 1.0e-4
        or np.abs(after).mean() > np.abs(before).mean() + 0.005
    ):
        raise ValueError("Failed independent count calibration")
    config["density_calibration"] = dict(
        input_sha256=meta["sha256"],
        reference=base["sha256"],
        offset=offset,
        fit_last=fit,
        before_mae=float(np.abs(before).mean()),
        after_mae=float(np.abs(after).mean()),
    )
    meta["sha256"] = digest(target)
    dump(out / "train.json", meta)
    print(
        parent.name,
        round(offset, 5),
        round(float(np.abs(before).mean()), 5),
        round(float(np.abs(after).mean()), 5),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fit", action="store_true", help="Distil the last 1x1 convolution before correcting the mean"
    )
    for key in ("parent", "quantized", "out"):
        p.add_argument(key, type=Path)
    calibrate(**vars(p.parse_args()))
