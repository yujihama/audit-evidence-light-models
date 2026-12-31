"""Measure an optional integer field model using only a new synthetic calibration stream."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .synth import fonts
from .train import batches


class Calibration(CalibrationDataReader):
    def __init__(self):
        self.data = batches(fonts(), 570319, 24, native=True)
        self.left = 32

    def get_next(self):
        if self.left == 0:
            return None
        self.left -= 1
        x = next(self.data)[0]
        return {"ink": x.numpy().astype(np.float32) / 255.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--preserve-density",
        action="store_true",
        help="Keep the count head in float. Sigmoid rounding bias accumulates across the whole line.",
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    origin = args.path / "field.onnx"
    prepared = out / "prepared.onnx"
    target = out / "field.onnx"
    quant_pre_process(str(origin), str(prepared))
    excluded = []
    if args.preserve_density:
        import onnx

        excluded = [
            n.name
            for n in onnx.load(prepared).graph.node
            if n.op_type == "Conv" and n.name.startswith("/density/")
        ]
        if len(excluded) != 2:
            raise ValueError("Cannot identify both density convolutions")
    quantize_static(
        str(prepared),
        str(target),
        Calibration(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=excluded,
        calibrate_method=CalibrationMethod.MinMax,
    )
    meta = json.loads((args.path / "train.json").read_text(encoding="utf-8"))
    meta.update(
        quantized_from=meta["sha256"],
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        quantization=dict(seed=570319, method="MinMax QDQ per-channel Conv", samples=768),
    )
    if excluded:
        meta["quantization"]["float_convolutions"] = excluded
    (out / "train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
