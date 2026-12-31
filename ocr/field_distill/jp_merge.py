"""Average matching self-distilled backbones offline. The deployed model still needs one forward pass."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

import distill_net
from .japanese import FONTS_SHA, HERE, PARENT, PINS, parent
from .jp_train import PIN
from .sources import checked, digest, dump, read_json

MATCH = (
    "parent",
    "input",
    "seed",
    "steps",
    "lr",
    "fonts",
    "candidates",
    "distinct",
    "hard",
    "clean",
    "blank",
    "scans",
    "extra",
    "context",
    "distillation",
    "weight",
)


def merge(inputs, out):
    parent()
    if len(inputs) < 2 or out.exists():
        raise ValueError("Need two or more readers and a fresh output")
    records = []
    states = []
    for path in inputs:
        meta = read_json(path / "transfer.json")
        if (
            meta["parent"] != PINS
            or meta["input"] != PIN
            or meta["fonts"] != FONTS_SHA
            or meta.get("components")
            or meta.get("press")
            or meta.get("singles")
            or not meta["distillation"]
            or not meta["history"][-1]["aligned"]
            or meta["scans"] != read_json(HERE / "scans.lock.json")
            or (meta.get("extra") and meta["extra"] != read_json(HERE / "extra.lock.json")["sha256"])
            or (meta.get("context") and meta["context"] != read_json(HERE / "context.lock.json")["sha256"])
            or meta["source"] not in ("paper", "mixed", "uniform")
            or any(meta.get(k) != records[0].get(k) for k in MATCH if records)
            or meta["source"] in {m["source"] for m in records}
        ):
            raise ValueError("Cannot combine unrelated checkpoints")
        for f in ("chars.txt", "line_head.npz"):
            checked(path / f, PINS[f])
        checked(path / "line_body.onnx", meta["body"])
        checkpoint = torch.load(
            checked(path / "ema.pt", meta["checkpoint"]), map_location="cpu", weights_only=True
        )
        if checkpoint["step"] != meta["steps"]:
            raise ValueError("Wrong checkpoint step")
        records.append(meta)
        states.append(checkpoint["ema"])
    if not any(r["source"] == "paper" for r in records):
        raise ValueError("Include a complete paper run")
    torch.set_num_threads(1)
    net = distill_net.Teacher(str(PARENT / "line_body.onnx")).body.cpu().eval()
    for state in states:
        net.load_state_dict(state, strict=True)
    names = {k for k, v in net.named_parameters() if v.is_floating_point()}
    parameters = {}
    for name in states[0]:
        values = [s[name] for s in states]
        if name in names:
            value = torch.stack(values).mean(0)
            if not value.isfinite().all():
                raise ValueError("Invalid parameter")
            parameters[name] = value
        else:
            if any(not torch.equal(values[0], v) for v in values[1:]):
                raise ValueError("Incompatible graph constants")
            parameters[name] = values[0]
    net.load_state_dict(parameters, strict=True)
    out.mkdir(parents=True)
    for f in ("chars.txt", "line_head.npz"):
        shutil.copyfile(PARENT / f, out / f)
    torch.save(dict(ema=net.state_dict(), step=records[0]["steps"]), out / "ema.pt")
    body = out / "line_body.onnx"
    tau = float(np.load(PARENT / "line_head.npz", allow_pickle=False)["tau"])
    distill_net.export_body(net, str(body), dict(head="line_head.npz", tau=tau))
    info = {k: records[0].get(k) for k in MATCH}
    info.update(
        body=digest(body),
        source="average",
        checkpoint=digest(out / "ema.pt"),
        torch=str(torch.__version__),
        components=[
            dict(
                arm=m["source"],
                body=m["body"],
                checkpoint=m["checkpoint"],
                transfer=digest(d / "transfer.json"),
                aligned=m["history"][-1]["aligned"],
            )
            for d, m in zip(inputs, records, strict=True)
        ],
    )
    dump(out / "transfer.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    merge(**vars(p.parse_args()))
