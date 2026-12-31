"""Train the visual field reader, the independent centre density head and reject head.
Run from ocr/ with FONT_DIR set. No source page, transcript, pretrained weights or teacher.
"""

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .image import CHARS, HEIGHT, MODEL, STRIDE, WIDTH, normalize
from .synth import SEEDS, fonts, make_pair, print_pair


def conv(cin, cout, kernel, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, (kernel // 2) * dilation, dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class FieldNet(nn.Module):
    def __init__(self, compact=False):
        super().__init__()
        if compact:
            # ReLU can be fused into the quantised convolutions. Avoid expanding
            # the feature height again after the strip has collapsed to one row.
            def block(a, b, stride=1, dilation=1, line=False):
                kernel = (1, 3) if line else 3
                pad = (0, dilation) if line else dilation
                return nn.Sequential(
                    nn.Conv2d(a, b, kernel, stride, pad, dilation, bias=False), nn.BatchNorm2d(b), nn.ReLU()
                )

            self.visual = nn.Sequential(
                block(1, 16, 2),
                block(16, 32, (2, 1)),
                block(32, 32),
                block(32, 48, (2, 1)),
                block(48, 64),
                block(64, 80, (2, 1)),
                block(80, 96),
                block(96, 128, (2, 1)),
            )
            self.density = nn.Sequential(block(128, 48, line=True), nn.Conv2d(48, 1, 1))
            self.reject = nn.Sequential(block(128, 32, line=True), nn.Conv2d(32, 1, 1))
            self.context = nn.Sequential(
                block(128, 128, dilation=2, line=True), block(128, 128, dilation=4, line=True)
            )
            self.read = nn.Conv2d(128, len(CHARS) + 1, 1)
            return
        self.visual = nn.Sequential(
            conv(1, 24, 3, 2),
            conv(24, 32, 3),
            conv(32, 48, 3, (2, 1)),
            conv(48, 48, 3),
            conv(48, 64, 3, (2, 1)),
            conv(64, 80, 3),
            conv(80, 96, 3, (2, 1)),
            conv(96, 96, 3),
            conv(96, 128, 3, (2, 1)),
        )
        # Neither auxiliary prediction has access to CTC logits, ids, or decoded length.
        self.density = nn.Sequential(conv(128, 48, 3), nn.Conv2d(48, 1, 1))
        self.reject = nn.Sequential(conv(128, 32, 3), nn.Conv2d(32, 1, 1))
        self.context = nn.Sequential(conv(128, 128, 3, dilation=2), conv(128, 128, 3, dilation=4))
        self.read = nn.Conv2d(128, len(CHARS) + 1, 1)

    def forward(self, x):
        f = self.visual(x)
        logits = self.read(f + self.context(f)).squeeze(2).transpose(1, 2)
        density = self.density(f).flatten(1).sigmoid()
        reject = self.reject(f).flatten(1).amax(1)
        return logits, density, reject


def batches(paths, seed, batch, native=False, compact=False, *, native_pair=print_pair):
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    ids = {c: i + 1 for i, c in enumerate(CHARS)}
    while True:
        x = np.zeros((batch, 1, HEIGHT, WIDTH), np.uint8)
        target = np.zeros((batch, 24), np.int64)
        density = np.zeros((batch, WIDTH // STRIDE), np.float32)
        reject = np.zeros(batch, np.float32)
        lens = np.zeros(batch, np.int64)
        for k in range(0, batch, 2):
            if native and rng.random() < 0.75:
                pair = native_pair(rng, noise, paths, flag_erased=compact)
            else:
                pair = make_pair(rng, noise, paths)
            for j, (ink, text, centers, bad) in enumerate(pair):
                i = k + j
                if rng.random() < 0.025:
                    ink.fill(0)
                    text, bad = "", False
                    centers = np.empty(0)
                strip, (ox, _, sx, _) = normalize(
                    ink, rng.randint(18, 24), rng.randint(-2, 2), rng.randint(5, 12)
                )
                x[i, 0] = strip
                reject[i] = bad or ("□" in text)
                if bad:
                    lens[i] = -1
                    continue
                target[i, : len(text)] = [ids[c] for c in text]
                lens[i] = len(text)
                # Triangular kernels with exactly one unit of mass per glyph.
                for cx in centers:
                    px = min(WIDTH // STRIDE - 1.01, max(0.0, (cx * sx + ox) / STRIDE - 0.5))
                    a = int(px)
                    density[i, a] += 1 - (px - a)
                    density[i, a + 1] += px - a
        yield tuple(torch.from_numpy(t) for t in (x, target, lens, density, reject))


class Streams(torch.utils.data.IterableDataset):
    def __init__(self, paths, batch, native, compact=False):
        self.paths, self.batch, self.native = paths, batch, native
        self.compact = compact

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        return batches(
            self.paths,
            SEEDS["train"] + 100 * self.native + 500 * self.compact + (w.id if w else 0),
            self.batch,
            self.native,
            self.compact,
        )


def decode(row):
    prev, out = 0, []
    for i in row:
        if i and prev != i:
            out.append(CHARS[i - 1])
        prev = i
    return "".join(out)


@torch.no_grad()
def measure(net, validation, device):
    checks = []
    for x, target, lens, _, reject in validation:
        logits, density, rej = net(x.to(device).float() / 255.0)
        pred = logits.argmax(2).cpu().tolist()
        estimated = density.sum(1).cpu().numpy()
        rej = rej.sigmoid().cpu().numpy()
        for i, n in enumerate(lens.tolist()):
            true = "".join(CHARS[t - 1] for t in target[i, :n].tolist())
            checks.append(
                (
                    i % 2,
                    n > 0 and not reject[i].item(),
                    decode(pred[i]) == true,
                    round(float(estimated[i])) == n,
                    rej[i] > 0.5,
                    reject[i].item(),
                )
            )
    data = np.array(checks, dtype=bool)
    metrics = {}
    for j, name in enumerate(("clean", "fax")):
        g = data[(data[:, 0] == j) & data[:, 1]]
        metrics[name] = dict(
            n=len(g), exact=round(float(g[:, 2].mean()), 5), count=round(float(g[:, 3].mean()), 5)
        )
    metrics.update(
        reject_recall=round(float(data[data[:, 5], 4].mean()), 5),
        reject_fpr=round(float(data[~data[:, 5], 4].mean()), 5),
    )
    return metrics


def export(net, out, sample):
    import onnxruntime as ort

    path = out / "field.onnx"
    net = copy.deepcopy(net).cpu().eval()
    x = sample[:7].float() / 255.0
    names = ["logits", "density", "reject"]
    torch.onnx.export(
        net,
        (x,),
        str(path),
        input_names=["ink"],
        output_names=names,
        dynamic_axes={k: {0: "batch"} for k in ["ink"] + names},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for actual, ref in zip(session.run(None, {"ink": x.numpy()}), net(x)):
        np.testing.assert_allclose(actual, ref.detach().numpy(), rtol=1e-3, atol=2e-4)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--print-adapt", type=Path, help="directory of the paired first stage from this trainer")
    p.add_argument("--compact", action="store_true", help="Train the fused CPU variant from scratch")
    args = p.parse_args()
    if args.batch < 2 or args.batch % 2:
        p.error("batch must contain pairs")
    if args.compact and args.print_adapt:
        p.error("Compact model starts from scratch")
    paths = fonts()
    torch.set_num_threads(1)
    torch.manual_seed(SEEDS["train"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    net = FieldNet(args.compact).to(device, memory_format=torch.channels_last)
    parent = None
    if args.print_adapt:
        parent = json.loads((args.print_adapt / "train.json").read_text(encoding="utf-8"))
        checkpoint = args.print_adapt / "checkpoint.pt"
        if (
            parent["fonts_sha256"] != hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest()
            or parent["alphabet"] != CHARS
            or parent["seed"] != SEEDS["train"]
            or parent["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        ):
            raise ValueError("Mismatched first-stage checkpoint or font lineage")
        net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["ema"])
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.00025)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.00075 if parent else 0.0025, total_steps=args.steps, pct_start=0.09
    )
    native = bool(parent) or args.compact
    dl = torch.utils.data.DataLoader(
        Streams(paths, args.batch, native, args.compact),
        batch_size=None,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )
    it = iter(dl)
    val_stream = batches(paths, SEEDS["dev"], 64)
    validation = [next(val_stream) for _ in range(24)]
    start, log = 0, []
    if args.resume:
        chk = torch.load(out / "checkpoint.pt", map_location=device, weights_only=True)
        net.load_state_dict(chk["net"])
        ema.load_state_dict(chk["ema"])
        opt.load_state_dict(chk["opt"])
        scheduler.load_state_dict(chk["schedule"])
        start, log = chk["step"], chk["log"]
        for _ in range(start):
            next(it)
    print(
        f"print adaptation={bool(parent)}, {len(paths)} OFL fonts, {device}, {sum(p.numel() for p in net.parameters())} parameters",
        flush=True,
    )
    t0 = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        x, tgt, lens, den, reject = next(it)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, density, rej = net(x.to(device, non_blocking=True).float() / 255.0)
        n = lens.clamp_min(0)
        keep = (lens >= 0).to(device)
        lp = logits.float().log_softmax(-1).transpose(0, 1)
        ctc = F.ctc_loss(lp, tgt, torch.full_like(n, lp.size(0)), n, zero_infinity=True, reduction="none")
        ctc = (keep * ctc / n.to(device).clamp_min(1)).mean()
        d = density.float()
        local = F.binary_cross_entropy(d, den.to(device).clamp_max(1.0), reduction="none").sum(1)
        local = (local * keep / n.to(device).clamp_min(1)).mean()
        count = (F.smooth_l1_loss(d.sum(1), n.to(device).float(), reduction="none") * keep).mean()
        reject_loss = F.binary_cross_entropy_with_logits(rej.float(), reject.to(device))
        loss = ctc + 0.5 * local + 0.12 * count + 0.32 * reject_loss
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            alpha = max(0.006, 5.0 / (5 + step))
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, alpha)
            for a, b in zip(ema.buffers(), net.buffers()):
                if a.is_floating_point():
                    a.lerp_(b, alpha)
        if step == 1 or step % 100 == 0:
            print(
                f"{step}/{args.steps} {time.monotonic() - t0:.1f}s loss={loss.item():.4f} "
                f"ctc={ctc.item():.4f} count={count.item():.4f} reject={reject_loss.item():.4f}",
                flush=True,
            )
        if step % args.every == 0 or step == args.steps:
            metrics = measure(ema, validation, device)
            print(step, metrics, flush=True)
            log.append(dict(step=step, **metrics))
            torch.save(
                dict(
                    net=net.state_dict(),
                    ema=ema.state_dict(),
                    step=step,
                    log=log,
                    opt=opt.state_dict(),
                    schedule=scheduler.state_dict(),
                ),
                out / "checkpoint.tmp",
            )
            (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
    digest = export(ema, out, validation[0][0])
    meta = dict(
        data="synthetic only, paired clean/fax. No teacher or external weights.",
        fonts_sha256=hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest(),
        sha256=digest,
        alphabet=CHARS,
        steps=args.steps,
        batch=args.batch,
        workers=args.workers,
        seed=SEEDS["train"] + 100 * native + 500 * args.compact,
        compact=args.compact,
        init_seed=SEEDS["train"],
        dev_seed=SEEDS["dev"],
        dev=log,
        torch=str(torch.__version__),
        parent=parent,
        checkpoint_sha256=hashlib.sha256((out / "checkpoint.pt").read_bytes()).hexdigest(),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    (out / "train.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
