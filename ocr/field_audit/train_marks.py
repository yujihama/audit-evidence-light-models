"""Learn to withhold unfamiliar shapes. Pixel strips only, no OCR text or test samples."""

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

from .corpus import render
from .image import CHARS, HEIGHT, MODEL, WIDTH, normalize
from .marks import DEV_MARKS, TRAIN_MARKS, extra_pool, verify_sets
from .synth import fonts, make_text

TRAIN_SEED = 1786201
DEV_SEED = 5248927
STRIDE = 4
BINS = WIDTH // STRIDE


def choose_extra(extra):
    import unicodedata

    return (tuple(extra), tuple(c for c in extra if unicodedata.category(c)[0] in "PS"))


def add_stroke(im, box, rng):
    """Simulate an unfamiliar glyph by adding a local stroke, never a replacement label."""
    x0, y0, x1, y1 = map(int, box)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 5:
        return False
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    variant = rng.randrange(5)
    width = rng.choice([1, 1, 2])
    if variant < 2:
        yy = rng.randint(y0 + h // 3, y1 - h // 5)
        start, end = (x0 - 1, yy), (x1 + 1, yy)
    elif variant < 4:
        yy = y0 - rng.randint(2, 4) if variant == 2 else y1 + rng.randint(1, 3)
        start, end = (cx - w // 6, yy), (cx + w // 6, yy + rng.choice([-1, 0, 1]))
    else:
        start, end = (x0, cy + h // 3), (x1, cy - h // 3)
    before = int(np.count_nonzero(im))
    cv2.line(im, start, end, 255, width, cv2.LINE_AA)
    return int(np.count_nonzero(im)) - before >= 3


def sample(rng, noise, paths, marks, extra, choices):
    # Give the same layouts to in-set and out-of-set examples. Do not use a
    # fixed prefix, fixed slot, dictionary or known expected length.
    kind = rng.choice(("id", "id", "amount", "date", "account", "code", "code", "repeat"))
    text = make_text(rng, kind)
    k = rng.randrange(len(text))
    if rng.random() < 0.36:
        text = text[:k] + rng.choice("-,./+():%") + text[k + 1 :]
    path = None
    modify = False
    if extra and rng.random() < 0.34:
        if rng.random() < 0.30:
            modify = True
        else:
            glyph = rng.choice(choices[int(rng.random() < 0.55)])
            path = rng.choice(extra[glyph])
            text = text[:k] + glyph + text[k + 1 :]
    elif rng.random() < (0.27 if extra else 0.46):
        # Balance non-alphabetic anomalies and more confusable letters.
        glyphs = marks if marks != TRAIN_MARKS or rng.random() < 0.42 else marks.split("abc", 1)[0]
        text = text[:k] + rng.choice(glyphs) + text[k + 1 :]
    img, boxes = render(text, path or rng.choice(paths), rng.randint(16, 35), 392, 72)
    left, top = rng.randint(3, 9), rng.randint(3, 10)
    clean = cv2.copyMakeBorder(255 - img, top, 5, left, 5, cv2.BORDER_CONSTANT)
    if modify and add_stroke(clean, boxes[k] + [left, top, left, top], rng):
        text = text[:k] + "□" + text[k + 1 :]
    h, w = clean.shape
    small = cv2.resize(
        clean,
        (round(w * rng.uniform(0.68, 1.03)), round(h * rng.uniform(0.36, 0.81))),
        interpolation=cv2.INTER_AREA,
    )
    small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.18, 0.59))
    fax = cv2.resize(
        ((small + noise.normal(0, rng.uniform(0, 7), small.shape)) > rng.uniform(62, 123)).astype(np.uint8)
        * 255,
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    return clean, fax, text, boxes[:, [0, 2]] + left


def batches(paths, seed, batch, dev=False, extra=None, augment=None):
    choices = choose_extra(extra) if extra else None
    if batch < 2 or batch % 2:
        raise ValueError("Supply a positive even batch size")
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    labels = {c: i for i, c in enumerate(CHARS[:-1])}
    cv2.setNumThreads(1)
    while True:
        x = np.empty((batch, 1, HEIGHT, WIDTH), np.uint8)
        labels_at = np.full((batch, BINS), -100, np.int64)
        marks = np.zeros((batch, BINS), np.float32)
        for first in range(0, batch, 2):
            clean, fax, text, extents = sample(
                rng, noise, paths, DEV_MARKS if dev else TRAIN_MARKS, extra, choices
            )
            pairs = augment(clean, fax, rng) if augment else ((clean, clean), (fax, fax))
            for j, (im, signal) in enumerate(pairs):
                i = first + j
                params = (21, 0, 8) if dev else (rng.randint(18, 24), rng.randint(-2, 2), rng.randint(5, 13))
                x[i, 0], (ox, _, sx, _) = normalize(im, *params)
                occupied = (signal > 48).any(axis=0)
                for char, (a, b) in zip(text, extents):
                    # A missing glyph cannot be inferred from the remaining text.
                    if not occupied[max(a, 0) : b].any():
                        continue
                    u = min(BINS - 1, max(0, int(((a + b) * 0.5 * sx + ox) / STRIDE)))
                    labels_at[i, u] = labels.get(char, len(labels))
                    if char not in labels:
                        marks[i, max(0, u - 1) : u + 2] = 1
        yield tuple(torch.from_numpy(values) for values in (x, labels_at, marks))


class Examples(torch.utils.data.IterableDataset):
    def __init__(self, paths, batch, extra=None, seed=TRAIN_SEED, augment=None):
        self.paths, self.batch, self.extra = paths, batch, extra
        self.seed, self.augment = seed, augment

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        return batches(
            self.paths, self.seed + (info.id if info else 0), self.batch, extra=self.extra, augment=self.augment
        )


class MarkNet(nn.Module):
    """Column-wise detector and a training-only known-character classifier."""

    def __init__(self):
        super().__init__()

        def layer(inp, out, stride=1):
            return nn.Sequential(nn.Conv2d(inp, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU())

        self.visual = nn.Sequential(
            layer(1, 16, 2),
            layer(16, 24, (2, 1)),
            layer(24, 32),
            layer(32, 48, 2),
            layer(48, 64),
            layer(64, 80, (2, 1)),
            layer(80, 96, (2, 1)),
        )
        self.flag = nn.Sequential(
            nn.Conv2d(96, 48, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 1, 1),
        )
        self.classifier = nn.Conv2d(96, len(CHARS), 1)

    def forward(self, x):
        f = self.visual(x)
        return self.flag(f).flatten(1), self.classifier(f).squeeze(2)


def loss(scores, auxiliary, known, marks):
    # An unknown anywhere in a strip must be sufficient to veto automatic use.
    coarse = F.binary_cross_entropy_with_logits(scores.amax(1), marks.amax(1))
    local = F.binary_cross_entropy_with_logits(scores, marks, reduction="none")
    local = (local * (1 + 18 * marks)).mean()
    return coarse + 2 * local + 0.45 * F.cross_entropy(auxiliary, known)


@torch.no_grad()
def assess(net, batches, device):
    y, p = [], []
    for x, _, marks in batches:
        scores, _ = net(x.to(device).float() / 255.0)
        y.extend(marks.amax(1).bool().numpy())
        p.extend(scores.amax(1).sigmoid().cpu().numpy())
    stats = {}
    for j, k in enumerate(("clean", "fax")):
        truth = np.asarray(y[j::2])
        pred = np.asarray(p[j::2])
        stats[k] = dict(
            n=len(truth),
            exposed=int(truth.sum()),
            recall=round(float((pred[truth] > 0.5).mean()), 6),
            false_alarm=round(float((pred[~truth] > 0.5).mean()), 6),
        )
    return stats


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ink):
        return self.net(ink)[0]


def train(
    out,
    steps,
    batch,
    workers,
    every,
    device,
    diverse,
    *,
    seed=TRAIN_SEED,
    augment=None,
    initial=None,
    lr=0.0024,
):
    paths = fonts()
    verify_sets(paths)
    extra = extra_pool(paths) if diverse else {}
    print("Additional shapes", len(extra), flush=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
    out.mkdir(exist_ok=True, parents=True)
    net = MarkNet().to(device, memory_format=torch.channels_last)
    if initial:
        net.load_state_dict(initial["weights"], strict=True)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.09)
    stream = iter(
        torch.utils.data.DataLoader(
            Examples(paths, batch, extra, seed, augment),
            batch_size=None,
            num_workers=workers,
            pin_memory=device == "cuda",
        )
    )
    dev = batches(paths, DEV_SEED, 64, True)
    val = [next(dev) for _ in range(32)]
    history = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        inputs, labels, targets = next(stream)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            scores, classes = net(inputs.to(device, non_blocking=True).float() / 255.0)
        value = loss(scores.float(), classes.float(), labels.to(device), targets.to(device))
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            decay = min(0.996, 1.0 - 1.0 / step)
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - decay)
            for a, b in zip(ema.buffers(), net.buffers()):
                if torch.is_floating_point(a):
                    a.lerp_(b, 1.0 - decay)
                else:
                    a.copy_(b)
        if step == 1 or step % 250 == 0:
            print(f"{step}/{steps} {time.monotonic() - start:.1f}s loss={value.item():.4f}", flush=True)
        if step % every == 0 or step == steps:
            scores = assess(ema, val, device)
            history.append(dict(step=step, **scores))
            print(step, scores, flush=True)
            torch.save(ema.state_dict(), out / "marks.pt")
    binary = out / "marks.onnx"
    torch.onnx.export(
        Export(ema.cpu()).eval(),
        (torch.zeros(2, 1, HEIGHT, WIDTH),),
        str(binary),
        input_names=["ink"],
        output_names=["scores"],
        dynamic_axes={"ink": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    meta = dict(
        data="Synthetic only. No teacher, OCR text input, external images or pretrained weights.",
        fonts_sha256=hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest(),
        sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        alphabet=CHARS,
        negatives=TRAIN_MARKS,
        additional="".join(extra),
        added_strokes=bool(extra),
        development=DEV_MARKS,
        steps=steps,
        batch=batch,
        workers=workers,
        seed=seed,
        dev_seed=DEV_SEED,
        stride=STRIDE,
        dev=history,
    )
    if initial:
        meta.update(initial["metadata"], lr=lr)
    (out / "marks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--every", type=int, default=2000)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    train(**vars(parser.parse_args()))
