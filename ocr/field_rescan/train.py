"""Paired continuation. Use train/extra/context, their additional printings, and no evaluation input."""

import argparse
import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from field_distill.printed import BATCH, HARD, NORMAL, SINGLE, EMPTY, PrintNet, Prints, losses, export
from field_distill.print_release import check_run
from field_distill.sources import checked, dump, digest
from . import ARMS, BASE, STEPS, EXPOSURES, LR, RECIPE, SEED, SLOTS, WARM_START
from .expose import Press, STYLES


def source_data(jp, device):
    base = jp / BASE
    checked(base / "training.json", RECIPE)
    info = check_run(base)
    if info["checkpoint"] != WARM_START or info["continuation"]["arm"] != "marks6":
        raise ValueError("Expected the original six-slot self-distilled print checkpoint")
    weights = torch.load(checked(base / "ema.pt", WARM_START), map_location="cpu", weights_only=True)
    if weights["step"] != info["steps"]:
        raise ValueError("Warm start does not cover the full course")
    train = Prints(jp, device)
    train.continuation(jp, "style")
    signs = train.punctuation(jp, SLOTS)
    if (
        train.totals != info["input"]
        or train.geometry_pin != info["geometry"]
        or train.press_pin != info["press"]
        or train.style_pin != info["continuation"]["styles"]
        or train.reprint_pin != info["continuation"]["additional"]
        or any(signs[k] != info["punctuation"][k] for k in signs)
    ):
        raise ValueError("Different source material")
    train.rng.manual_seed(SEED + 3)
    return train, info, weights


def train(jp, root, arm, smoke=False):
    out = root / (arm + ("-check" if smoke else ""))
    out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    source, info, state = source_data(jp, device)
    print("Inputs verified", arm, source.totals, flush=True)
    model = PrintNet().to(device).train()
    model.load_state_dict(state["ema"], strict=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    start = info["continuation"]["base_steps"] + info["steps"]
    press = Press(device, arm)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.075)
    stats = torch.zeros(7, device=device)
    logs = []
    t0 = time.monotonic()
    n = 16 if smoke else STEPS
    for i in range(1, n + 1):
        batch = press.apply(source.batch(start + i), i)
        opt.zero_grad(set_to_none=True)
        loss, m = losses(model, batch, start + i, device, ema, SLOTS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            alpha = max(0.009, 5.0 / (i + 5))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), alpha)
            for a, b in zip(ema.buffers(), model.buffers(), strict=True):
                if a.is_floating_point():
                    a.lerp_(b, alpha)
            stats += m
        if i in (1, n) or i % 500 == 0:
            ll, cc, dd, nnn, ss, gg, align = stats.tolist()
            if not math.isfinite(ll):
                raise ValueError("Nonfinite objective")
            logs.append(
                dict(
                    step=i,
                    loss=ll / i,
                    ctc=cc / i,
                    dense=dd / i,
                    negative=nnn / i,
                    match=int(align),
                    features=ss / i,
                    gate=gg / i,
                )
            )
            print(
                i,
                round(time.monotonic() - t0, 2),
                round(ll / i, 5),
                round(cc / i, 5),
                int(align),
                press.counts.tolist(),
                flush=True,
            )
    if smoke:
        return
    torch.save(dict(ema=ema.state_dict(), step=n, logs=logs), out / "ema.pt")
    files = export(ema, out, source.alphabet)
    eligible = press.counts.tolist()
    details = dict(
        arm=arm,
        base_steps=start,
        recipe=RECIPE,
        checkpoint=WARM_START,
        styles=source.style_pin,
        additional=source.reprint_pin,
        paired_slots=source.alt_count.tolist(),
        prior=info["continuation"],
        styles_in_order=STYLES,
        per_step=0 if arm == "repeat" else EXPOSURES,
        attempted=0 if arm == "repeat" else EXPOSURES * STEPS,
        supported_flat=eligible[0],
        supported_paper=eligible[1],
        used=eligible[2],
        by_style=press.by_style.tolist(),
    )
    # The initial model is still our random-initialised network. Retain the full checkpoint chain.
    data = dict(
        models=files,
        seed=SEED,
        steps=n,
        lr=LR,
        stats=logs,
        continuation=details,
        punctuation=dict(info["punctuation"], draws=n * SLOTS, distinct=min(source.twin_count, n * SLOTS)),
        batch=BATCH,
        hard=HARD,
        clean=NORMAL,
        singles=SINGLE,
        blank=EMPTY,
        draws=dict(zip(("primary", "secondary", "clear"), source.consumed.tolist(), strict=True)),
        checkpoint=digest(out / "ema.pt"),
        torch=str(torch.__version__),
        device=device,
        opencv=cv2.__version__,
        numpy=np.__version__,
        params=sum(x.numel() for x in model.parameters()),
    )
    for key in ("characters", "initial", "teacher", "paper", "fonts", "geometry", "press", "input"):
        data[key] = info[key]
    dump(out / "training.json", data)
    print("Exported", files["line_body.onnx"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    train(a.root / "jp", a.root / "separate", a.arm, a.smoke)
