"""Train the clear-print teacher and four matched students. All models start at random."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from field_distill.sources import checked, digest, dump, read_json
from .data import load
from .optics import H, W, LABELS, ABSTAIN

TEACHER = "clear"
ARMS = ("flat", "flat_kd", "paper", "paper_kd")
SEED = 21928897
BATCH = 128  # sibling pairs, not individual glyphs
EPOCHS = 12


def block(a, b, step=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Glass(nn.Module):
    """A small receptive field for ink plus a whole-strip projection to compare baseline and typeface."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            block(1, 24, 2),
            block(24, 32),
            block(32, 48, 2),
            block(48, 48),
            block(48, 72, 2),
            block(72, 88),
            nn.Conv2d(88, 32, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 12, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.head = nn.Linear(128, ABSTAIN + 1)

    def forward(self, x):
        f = self.backbone(x)
        return self.head(f), f


@torch.no_grad()
def scores(model, images):
    rows = []
    model.eval()
    for a in images.split(256):
        logits, f = model(a.flatten(0, 1).unsqueeze(1).float() / 255.0)
        rows.append(torch.cat((logits, f), 1))
    z = torch.cat(rows)
    return z[:, : ABSTAIN + 1], z[:, ABSTAIN + 1 :]


@torch.no_grad()
def test(model, images, labels):
    logits, _ = scores(model, images)
    best = logits.argmax(dim=1).view(-1, 2)
    keep = labels[:, 0] != ABSTAIN
    good = (best == labels).all(1)
    return dict(
        pairs=int(len(keep)),
        eligible=int(keep.sum()),
        both=int((good & keep).sum()),
        rejected=int((good & ~keep).sum()),
        slot=int((best == labels).sum()),
    )


def reliable(logits, y):
    """Both clear siblings must be confidently right and both degraded images must be usable."""
    p, ix = logits.softmax(-1).max(-1)
    return ((ix == y.ravel()) & (p >= 0.90) & (ix != ABSTAIN)).reshape(-1, 2).all(1)


def transfer(student, teacher, usable):
    logits, f = student
    tl, tf = teacher
    logp = F.log_softmax(logits / 2.0, dim=1)
    kl = 4.0 * F.kl_div(logp, (tl / 2.0).softmax(dim=1), reduction="none").sum(1)
    diff = 1.0 - F.cosine_similarity(f, tf, dim=1)
    contribution = (0.32 * kl + 0.42 * diff).reshape(-1, 2).mean(1)
    return (usable * contribution).sum() / usable.sum().clamp_min(1)


def export(model, sample, out):
    path = out / "lens.onnx"
    model = model.eval().cpu()
    x = sample.flatten(0, 1).unsqueeze(1).cpu().float() / 255.0
    module = nn.Sequential(model.backbone, model.head)
    with torch.no_grad():
        expect = module(x).numpy()
    torch.onnx.export(
        module,
        (x,),
        str(path),
        input_names=["ink"],
        output_names=["logits"],
        dynamic_axes={"ink": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])
    got = session.run(None, {"ink": x.numpy()})[0]
    if got.shape != expect.shape or not np.allclose(got, expect, atol=0.00015, rtol=0.0001):
        raise ValueError("The exported patch reader disagrees on the CPU")
    return float(np.abs(got - expect).max())


def train(root, arm, smoke=False):
    if arm not in (TEACHER, *ARMS):
        raise ValueError("Unknown arm")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    d, n, pin = load(root / "data", smoke)
    batch = 32 if smoke else BATCH
    epochs = 2 if smoke else EPOCHS
    if n % batch:
        raise ValueError("Need whole batches")
    idx = 0 if arm == TEACHER else 2 if arm.startswith("paper") else 1
    x = torch.from_numpy(d["views"][:, idx].copy()).to(device)
    valid = d["visible"][:, 0] if arm == TEACHER else np.all(d["visible"], axis=1)
    y = torch.as_tensor(np.where(valid[:, None], d["gold"], ABSTAIN), device=device, dtype=torch.long)
    out = root / arm
    out.mkdir(exist_ok=False, parents=True)
    net = Glass().to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    param = list(ema.parameters())
    live = list(net.parameters())
    running = [b for b in ema.buffers() if b.is_floating_point()]
    current = [b for b in net.buffers() if b.is_floating_point()]
    kd = None
    if arm.endswith("_kd"):
        record = read_json(root / TEACHER / "training.json")
        if (
            record["input"] != pin
            or record["arm"] != TEACHER
            or record["epochs"] != epochs
            or record["script"] != digest(Path(__file__))
            or record["distillation"]
        ):
            raise ValueError("Unexpected teacher")
        teacher = Glass()
        teacher.load_state_dict(
            torch.load(
                checked(root / TEACHER / "ema.pt", record["weights"]), weights_only=True, map_location="cpu"
            )
        )
        teacher = teacher.to(device, memory_format=torch.channels_last).requires_grad_(False)
        original = torch.from_numpy(d["views"][:n, 0].copy()).to(device)
        tl, tf = scores(teacher, original)
        mask = reliable(tl, y[:n])
        tl = tl.view(n, 2, -1)
        tf = tf.view(n, 2, -1)
        kd = dict(
            teacher=record["weights"],
            eligible=int(mask.sum()),
            pairs=n,
            temperature=2,
            logit_weight=0.32,
            feature_weight=0.42,
            threshold=0.90,
        )
        if not smoke and kd["eligible"] < n // 3:
            raise ValueError("Not enough paired teacher examples")
        del original, teacher
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.02, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        total_steps=epochs * (n // batch),
        pct_start=0.08,
        cycle_momentum=False,
        final_div_factor=75,
    )
    rng = torch.Generator(device=device).manual_seed(SEED + 301)
    rows = []
    start = time.monotonic()
    step = 0
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        net.train()
        for ix in torch.randperm(n, generator=rng, device=device).split(batch):
            a = x[ix].flatten(0, 1).unsqueeze(1).float() / 255.0
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, feat = net(a)
            loss = F.cross_entropy(logits.float(), y[ix].ravel())
            if kd:
                loss = loss + transfer(
                    (logits.float(), feat.float()), (tl[ix].flatten(0, 1), tf[ix].flatten(0, 1)), mask[ix]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            schedule.step()
            with torch.no_grad():
                alpha = max(0.015, 3 / (3 + step))
                step += 1
                torch._foreach_lerp_(param, live, alpha)
                torch._foreach_lerp_(running, current, alpha)
                total += loss.detach()
        check = test(ema, x[n:], y[n:])
        row = dict(epoch=epoch + 1, validation=check, loss=float(total) / (n // batch))
        rows.append(row)
        print(arm, epoch + 1, round(time.monotonic() - start, 1), round(row["loss"], 5), check, flush=True)
    torch.save(ema.state_dict(), out / "ema.pt")
    error = export(ema, x[n : n + 24], out)
    meta = dict(
        script=digest(Path(__file__)),
        arm=arm,
        input=pin,
        smoke=smoke,
        device=torch.cuda.get_device_name(),
        seed=SEED,
        init="random",
        images_per_pair=2,
        distillation=kd,
        labels=LABELS,
        shape=[H, W],
        steps=step,
        batch=batch,
        epochs=epochs,
        elapsed=time.monotonic() - start,
        recipe=rows,
        weights=digest(out / "ema.pt"),
        model=digest(out / "lens.onnx"),
        export_max_error=error,
    )
    dump(out / "training.json", meta)
    print(arm, "done", kd, meta["model"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=(TEACHER, *ARMS))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.folder, args.arm, args.smoke)
