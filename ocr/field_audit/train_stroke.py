"""Train a damage detector on unseen synthetic numbers. Hide the probe during training.

The probe is a separately rendered minus sign, with a gap to the neighbouring text.
The target is loss measured on the raster, not a label inferred from the OCR value.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .corpus import render
from .image import MODEL
from .stroke import StrokeReader, quality_strip
from .synth import fonts


def sample(rng, noise, paths, phase=False):
    value = rng.randint(11, 10 ** rng.randint(4, 11) - 1)
    text = f"{value:,}" if rng.random() < 0.75 else str(value)
    if rng.random() < 0.35:
        text += f".{rng.randrange(100):02}"
    # A blank gap prevents leakage of the label at the left edge.
    gray, boxes = render("- " + text, rng.choice(paths), rng.randint(16, 36), 400, 64)
    tx = int(boxes[2, 0])
    left = rng.randint(1, 11)
    cut = tx + left
    end = (int(boxes[0, 2]) + tx) // 2 + left
    ink = cv2.copyMakeBorder(255 - gray, rng.randint(0, 9), rng.randint(1, 9), left, 4, cv2.BORDER_CONSTANT)
    if phase:
        # The vertical phase of a missing sign is unknowable. Probe the same font,
        # size and corruption at seven nearby baselines, outside the network input.
        # Wide gutters isolate the test strokes from both text and each other.
        ink = cv2.copyMakeBorder(ink, 5, 5, 0, 0, cv2.BORDER_CONSTANT)
        probe = cv2.copyMakeBorder(ink[:, :end], 0, 0, 4, 4, cv2.BORDER_CONSTANT)
        ink = np.hstack([np.roll(probe, dy, axis=0) for dy in range(-3, 4)] + [ink[:, end:]])
        cut = 7 * probe.shape[1] + (cut - end)
    h, w = ink.shape
    if rng.random() < 0.9:
        small = cv2.resize(
            ink,
            (round(w * rng.uniform(0.68, 1.0)), round(h * rng.uniform(0.31, 0.74))),
            interpolation=cv2.INTER_AREA,
        )
        small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.23, 0.58))
        binary = small + noise.normal(0, rng.uniform(0.0, 7.0), small.shape) > rng.uniform(59, 126)
        ink = cv2.resize(binary.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    # Exclude any sign and the gap from the model input. A mark with no horizontal
    # extent or no visible ink is unsafe even if the rest of the field looks crisp.
    if phase:
        marks = (ink[:, : 7 * probe.shape[1]] > 55).any(0).reshape(7, -1)
        return quality_strip(ink[:, cut:]), float((marks.sum(1) < 2).mean())
    cols = np.count_nonzero((ink[:, :end] > 55).any(0))
    return quality_strip(ink[:, cut:]), float(cols < 2)


def batch_stream(batch, seed, paths, phase=False):
    cv2.setNumThreads(1)
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    while True:
        x, y = zip(*(sample(rng, noise, paths, phase) for _ in range(batch)))
        yield torch.from_numpy(np.stack(x)[:, None]), torch.tensor(y, dtype=torch.float32)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, batch, paths, seed, phase):
        self.batch, self.paths, self.seed, self.phase = batch, paths, seed, phase

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        return batch_stream(self.batch, self.seed + (worker.id if worker else 0), self.paths, self.phase)


def model():
    layers = []
    n = 1
    for m, stride in [(12, 2), (20, 1), (24, 2), (36, 1), (48, 2), (64, 1)]:
        layers.extend([nn.Conv2d(n, m, 3, stride, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU()])
        n = m
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(n, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--phase", action="store_true", help="Average loss over multiple scan alignments")
    args = parser.parse_args()
    out, device = args.out, args.device
    out.mkdir(exist_ok=True, parents=True)
    paths = fonts()
    seed = 894322 if args.phase else 67291
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    net = model().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.003, total_steps=args.steps, pct_start=0.08)
    loader = iter(
        torch.utils.data.DataLoader(
            Stream(args.batch, paths, seed, args.phase), batch_size=None, num_workers=args.workers
        )
    )
    validation = next(batch_stream(3200, 892331, paths))
    t0 = time.monotonic()
    progress = []
    for step in range(1, args.steps + 1):
        x, y = next(loader)
        optimizer.zero_grad(set_to_none=True)
        pred = net(x.to(device).float() / 255.0)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, y.to(device))
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 500 == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                x, y = validation
                p = torch.cat(
                    [net(z.to(device).float() / 255.0).sigmoid().cpu().flatten() for z in x.split(128)]
                )
                progress.append(
                    dict(
                        step=step,
                        n=len(y),
                        lost=int(y.sum()),
                        brier=float(((p - y) ** 2).mean()),
                        low_risk=int((p < 0.03).sum()),
                        lost_low=int(y[p < 0.03].sum()),
                    )
                )
            net.train()
            print(f"{time.monotonic() - t0:.1f}s", progress[-1], flush=True)
    predictor = nn.Sequential(net.cpu(), nn.Sigmoid()).eval()
    path = out / "stroke.onnx"
    x = validation[0][:8].float() / 255.0
    torch.onnx.export(
        predictor,
        (x,),
        str(path),
        input_names=["ink"],
        output_names=["lost"],
        opset_version=17,
        dynamic_axes={"ink": {0: "batch"}, "lost": {0: "batch"}},
        dynamo=False,
    )
    reader = StrokeReader(path)
    test = validation[0].float() / 255.0
    actual = np.concatenate([reader.session.run(None, {"ink": t.numpy()})[0] for t in test.split(64)])
    ref = p[:, None].numpy()
    np.testing.assert_allclose(actual, ref, atol=2e-5)
    meta = dict(
        seed=seed,
        phases=7 if args.phase else 1,
        validation_seed=892331,
        workers=args.workers,
        batch=args.batch,
        samples=args.steps * args.batch,
        validation=progress,
        onnx_max_error=float(abs(actual - ref).max()),
        fonts_sha256=hashlib.sha256((MODEL / "fonts.json").read_bytes()).hexdigest(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (out / "stroke.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
