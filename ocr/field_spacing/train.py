"""Repeat the optical classifier training with matched labels across both layouts."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from field_distill.sources import checked, digest, dump, read_json
from field_lens import train as recipe
from field_lens.optics import ABSTAIN, H, W, LABELS
from .data import load, fixed, FIXED

ARMS = ("clear", "control", "flat", "flat_kd", "paper", "paper_kd")


def prepare(work, arm, smoke):
    root = work / ("spacing/smoke" if smoke else "spacing")
    a, n, pin = load(root / "data", smoke)
    b, _, old = fixed.load(work / "lens/data", False)
    if old != FIXED or not np.array_equal(a["gold"], b["gold"][: len(a)]):
        raise ValueError("Pair controls differ")
    b = b[: len(a)]
    usable = np.all(a["visible"] & b["visible"], axis=1)
    # Natural-advance images are used by all models except the matched fixed-width control.
    k = 0 if arm == "clear" else 1 if arm.startswith("flat") else 2
    view = (b if arm == "control" else a)["views"][:, k].copy()
    keep = a["visible"][:, 0] if arm == "clear" else usable
    y = np.where(keep[:, None], a["gold"], ABSTAIN)
    return root, pin, a, n, view, y


def teacher(root, pin, images, y, smoke):
    meta = read_json(root / "clear/training.json")
    if (
        meta["arm"] != "clear"
        or meta["input"] != pin
        or meta["smoke"] != smoke
        or meta["recipe"] != digest(Path(recipe.__file__))
        or meta["script"] != digest(Path(__file__))
    ):
        raise ValueError("Unexpected clear reference")
    ref = recipe.Glass()
    ref.load_state_dict(
        torch.load(checked(root / "clear/ema.pt", meta["weights"]), map_location="cpu", weights_only=True)
    )
    ref = ref.to(y.device, memory_format=torch.channels_last).eval().requires_grad_(False)
    tl, tf = recipe.scores(ref, torch.from_numpy(images.copy()).to(y.device))
    mask = recipe.reliable(tl, y)
    n = len(y)
    kd = dict(
        teacher=meta["weights"],
        eligible=int(mask.sum()),
        pairs=n,
        temperature=2,
        logit_weight=0.32,
        feature_weight=0.42,
        threshold=0.90,
    )
    if not smoke and kd["eligible"] < n // 3:
        raise ValueError("Too few matched, correct teacher pairs")
    return kd, tl.reshape(n, 2, -1), tf.reshape(n, 2, -1), mask


def train(work, arm, smoke=False):
    if arm not in ARMS:
        raise ValueError("Unknown typography")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(recipe.SEED)
    root, pin, original, n, views, labels = prepare(work, arm, smoke)
    out = root / arm
    out.mkdir(exist_ok=False)
    x = torch.from_numpy(views).cuda()
    y = torch.from_numpy(labels).to(x.device, dtype=torch.long)
    batch = 32 if smoke else recipe.BATCH
    epochs = 2 if smoke else recipe.EPOCHS
    net = recipe.Glass().to(x.device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    def state(model):
        return [w for w in (*model.parameters(), *model.buffers()) if w.is_floating_point()]

    saved, current = state(ema), state(net)
    kd = None
    if arm.endswith("_kd"):
        kd, tl, tf, mask = teacher(root, pin, original["views"][:n, 0], y[:n], smoke)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.02, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        total_steps=epochs * (n // batch),
        pct_start=0.08,
        cycle_momentum=False,
        final_div_factor=75,
    )
    rng = torch.Generator(device=x.device).manual_seed(recipe.SEED + 301)
    start = time.monotonic()
    history = []
    step = 0
    for epoch in range(epochs):
        net.train()
        total = torch.zeros((), device=x.device)
        for i in torch.randperm(n, generator=rng, device=x.device).split(batch):
            inp = x[i].flatten(0, 1).unsqueeze(1).float() / 255.0
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, feat = net(inp)
            loss = F.cross_entropy(logits.float(), y[i].ravel())
            if kd:
                loss = loss + recipe.transfer(
                    (logits.float(), feat.float()), (tl[i].flatten(0, 1), tf[i].flatten(0, 1)), mask[i]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            schedule.step()
            with torch.no_grad():
                torch._foreach_lerp_(saved, current, max(0.015, 3 / (3 + step)))
                step += 1
                total += loss.detach()
        sanity = recipe.test(ema, x[n:], y[n:])
        history.append(dict(epoch=epoch + 1, check=sanity, loss=float(total) / (n // batch)))
        print(arm, epoch + 1, round(time.monotonic() - start, 1), sanity, flush=True)
    torch.save(ema.state_dict(), out / "ema.pt")
    diff = recipe.export(ema, x[n : n + 24], out)
    manifest = dict(
        arm=arm,
        smoke=smoke,
        input=pin,
        fixed=FIXED,
        script=digest(Path(__file__)),
        recipe=digest(Path(recipe.__file__)),
        labels=LABELS,
        shape=[H, W],
        init="random",
        seed=recipe.SEED,
        batch=batch,
        device=torch.cuda.get_device_name(),
        distillation=kd,
        epochs=epochs,
        steps=step,
        training=int((y[:n, 0] != ABSTAIN).sum()),
        history=history,
        seconds=time.monotonic() - start,
        export_max_error=diff,
        weights=digest(out / "ema.pt"),
        model=digest(out / "lens.onnx"),
    )
    dump(out / "training.json", manifest)
    print("Complete", arm, manifest["training"], kd, manifest["model"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.work, args.arm, args.smoke)
