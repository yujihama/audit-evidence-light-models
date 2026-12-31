"""Train the optional, independent visual check on balanced counterfactual examples."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from field_audit.pair_check import EXTENDED, H, LABELS, W

from .pair_data import COUNT, DTYPE, ROOT, SEED, VALIDATION, EXTENDED_COUNT, EXTENDED_VALIDATION, EXTENDED_SEED
from .sources import FONTS_SHA, checked, digest, dump, read_json

BATCH = 256
TRAIN_SEED = 6823370


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


def model(alphabet=LABELS):
    return nn.Sequential(
        block(1, 16, 2),
        block(16, 24),
        block(24, 32, 2),
        block(32, 48),
        block(48, 64, 2),
        block(64, 80),
        nn.Conv2d(80, 48, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(48 * 4 * 7, len(alphabet) + 1),
    )


def inputs(path, extended=False):
    pin = "extended.lock.json" if extended else "pairs.lock.json"
    obj = read_json(checked(path / "input.json", read_json(ROOT / pin)["sha256"]))
    labels = EXTENDED if extended else LABELS
    count, val = (EXTENDED_COUNT, EXTENDED_VALIDATION) if extended else (COUNT, VALIDATION)
    if (
        obj["train"] != 4 * count
        or obj["validation"] != 4 * val
        or obj["alphabet"] != labels
        or obj["seed"] != (EXTENDED_SEED if extended else SEED)
        or obj["fonts_sha256"] != FONTS_SHA
        or obj["paper"] != read_json(ROOT / "paper.lock.json")["sha256"]
    ):
        raise ValueError("Unexpected local verification data")
    a = np.load(checked(path / "pairs.npy", obj["sha256"]), allow_pickle=False, mmap_mode="r")
    if a.dtype != DTYPE or len(a) != 4 * (count + val) or np.max(a["label"]) > len(labels):
        raise ValueError("Unexpected patch input")
    return a, obj


@torch.no_grad()
def metrics(net, x, y, alphabet=LABELS):
    pred = torch.cat([net(batch.float() / 255.0) for batch in x.split(BATCH)]).argmax(1)
    correct = (pred == y).cpu().numpy().reshape(-1, 2)
    actual = y.cpu().numpy().reshape(-1, 2)
    groups = {}
    for name, mask in [
        ("all", actual >= 0),
        ("0O", actual < 2),
        ("1I", (2 <= actual) & (actual < 4)),
        ("comma_period", (4 <= actual) & (actual < 6)),
        ("other_known", (6 <= actual) & (actual < len(alphabet))),
        ("other", actual == len(alphabet)),
    ]:
        groups[name] = [
            dict(n=int(keep.sum()), correct=int(c[keep].sum())) for c, keep in zip(correct.T, mask.T)
        ]
    return groups


def train(folder, out, epochs, extended=False):
    import onnxruntime as ort

    a, src = inputs(folder, extended)
    alphabet = src["alphabet"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pairs.json").exists():
        raise FileExistsError(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(TRAIN_SEED)
    torch.set_num_threads(1)
    n = src["train"]
    x = torch.from_numpy(a["pixels"].copy()).unsqueeze(1).to(device)
    y = torch.from_numpy(a["label"].astype(np.int64)).to(device)
    net = model(alphabet).train().to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.013)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * (n // BATCH), pct_start=0.12)
    rows = []
    start = time.monotonic()
    step = 0
    print("device", device, "examples", n, "epochs", epochs, flush=True)
    for epoch in range(1, epochs + 1):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(n, device=device).split(BATCH):
            step += 1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(x[idx].float() / 255.0)
                loss = nn.functional.cross_entropy(logits, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            sch.step()
            with torch.no_grad():
                total += loss
                alpha = max(0.012, 5 / (5 + step))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), alpha)
                for b, c in zip(ema.buffers(), net.buffers()):
                    if b.is_floating_point():
                        b.lerp_(c, alpha)
        val = metrics(ema, x[n:], y[n:], alphabet)
        mean = total.item() / (n // BATCH)
        rows.append(dict(epoch=epoch, loss=mean, validation=val))
        print(epoch, round(time.monotonic() - start, 1), "s", round(mean, 5), val["all"], flush=True)
    torch.save(ema.state_dict(), out / "checkpoint.pt")
    path = out / "pairs.onnx"
    sample = x[n : n + 32].cpu().float() / 255.0
    ema = ema.cpu()
    torch.onnx.export(
        ema,
        (sample,),
        str(path),
        input_names=["ink"],
        output_names=["logits"],
        dynamic_axes={"ink": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values = session.run(None, {"ink": sample.numpy()})[0]
    np.testing.assert_allclose(ema(sample).numpy(), values, rtol=1e-4, atol=1e-4)
    meta = dict(
        sha256=digest(path),
        fonts_sha256=FONTS_SHA,
        alphabet=alphabet,
        shape=[H, W],
        inputs=src,
        seed=TRAIN_SEED,
        epochs=epochs,
        batch=BATCH,
        checkpoint_sha256=digest(out / "checkpoint.pt"),
        parameters=sum(p.numel() for p in ema.parameters()),
        log=rows,
        torch=str(torch.__version__),
    )
    dump(out / "pairs.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    if a.epochs < 1:
        p.error("Require a positive epoch count")
    train(a.data, a.out, a.epochs, a.extended)
