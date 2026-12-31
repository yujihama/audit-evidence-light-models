"""Two fixed checkpoint averages. No new labels, optimizer steps or test data are involved."""

import argparse
from pathlib import Path
import torch

from .print_release import AVERAGES, REFINED, check_run, parent_info, sources
from .printed import PrintNet, export
from .sources import checked, digest, dump


def combine(items):
    """Average floating tensors once in float64. Integer batch counters do not affect inference."""
    if not items or any(w <= 0 for _, w in items):
        raise ValueError("Invalid average")
    first = items[0][0]
    if any(set(x) != set(first) for x, _ in items):
        raise ValueError("Incompatible states")
    state = {}
    for key, template in first.items():
        parts = [(x[key], w) for x, w in items]
        if any(v.shape != template.shape or v.dtype != template.dtype for v, w in parts):
            raise ValueError("Incompatible tensor")
        if not template.is_floating_point():
            if not key.endswith("num_batches_tracked") and any(
                not torch.equal(template, v) for v, _ in parts
            ):
                raise ValueError("Unexpected integer state")
            state[key] = template.clone()
        else:
            value = sum(v.double() * w for v, w in parts) / sum(w for v, w in parts)
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Non-finite mean")
            state[key] = value.to(template.dtype)
    return state


def mix(root, key):
    rule = AVERAGES[key]
    out = root / key
    if out.exists():
        raise FileExistsError(out)
    weights = dict.fromkeys(REFINED, 1)
    if rule == "anchor":
        weights["print_kd"] = len(REFINED)
    receipts = {}
    items = []
    alphabet = (root / "print_kd" / "chars.txt").read_text(encoding="utf8")
    for member, count in weights.items():
        folder = root / member
        receipts[member] = info = parent_info(folder, count)
        data = torch.load(
            checked(folder / "ema.pt", info["checkpoint"]), map_location="cpu", weights_only=True
        )
        if data["step"] != info["steps"] or (folder / "chars.txt").read_text(encoding="utf8") != alphabet:
            raise ValueError("Wrong parent checkpoint")
        items.append((data["ema"], count))
    net = PrintNet()
    net.load_state_dict(combine(items), strict=True)
    out.mkdir()
    torch.save(dict(ema=net.state_dict(), step=0), out / "ema.pt")
    models = export(net.eval(), out, alphabet)
    metadata = dict(
        **sources(),
        models=models,
        characters=len(alphabet),
        initial="random",
        teacher="self_ema",
        steps=0,
        checkpoint=digest(out / "ema.pt"),
        torch=str(torch.__version__),
        average=dict(rule=rule, members=receipts),
        params=sum(p.numel() for p in net.parameters()),
    )
    dump(out / "training.json", metadata)
    print(key, check_run(out)["models"]["line_body.onnx"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in AVERAGES:
        mix(args.root, name)
