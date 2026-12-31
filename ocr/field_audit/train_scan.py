"""Fit a veto for rebinarised scans, using independently drawn pairs and unused random seeds."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from .image import MODEL
from .provenance import digest
from .scan import INPUTS, VERSION, checksum, features, predict
from .synth import fonts

SPLITS = {"fit": (361103, 24000), "calibrate": (780023, 4096), "validate": (537712, 4096)}


@lru_cache(maxsize=160)
def font(path, size):
    return ImageFont.truetype(path, size)


def jpeg(im, quality):
    ok, data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not simulate compression")
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def pair(paths, rng, noise):
    """Same text, font, ink, paper and compression. Change only the low-resolution scan."""
    n = rng.randrange(1, 10 ** rng.randint(3, 11))
    s = ("-" if rng.random() < 0.4 else "") + (f"{n:,}" if rng.random() < 0.8 else str(n))
    if rng.random() < 0.45:
        s += f".{rng.randrange(100):02}"
    face = font(rng.choice(paths), rng.randint(15, 38))
    x, y, r, b = face.getbbox(s)
    width, height = r - x + rng.randint(16, 145), b - y + rng.randint(18, 38)
    canvas = Image.new("L", (width, height), 255)
    ImageDraw.Draw(canvas).text((width - r - rng.randint(5, 12), (height - b - y) // 2), s, fill=0, font=face)
    original = np.asarray(canvas)
    low = cv2.resize(
        original,
        (round(width * rng.uniform(0.55, 1.0)), round(height * rng.uniform(0.27, 0.73))),
        interpolation=cv2.INTER_AREA,
    )
    low = cv2.GaussianBlur(low, (3, 3), rng.uniform(0.15, 0.60))
    fax = np.where(low + noise.normal(0, rng.uniform(0, 5), low.shape) < rng.uniform(130, 196), 0, 255).astype(
        np.uint8
    )
    fax = cv2.resize(fax, (width, height), interpolation=cv2.INTER_NEAREST)
    quality = rng.randint(38, 99) if rng.random() < 0.8 else None
    ink = rng.randint(0, 42) if rng.random() < 0.5 else 0
    paper = rng.randint(208, 255) if rng.random() < 0.4 else 255
    resize = rng.uniform(0.68, 0.99) if rng.random() < 0.38 else None
    jitter = rng.uniform(0.2, 5.0) if rng.random() < 0.25 else None

    def encode(im):
        im = cv2.convertScaleAbs(im, alpha=(paper - ink) / 255.0, beta=ink)
        if jitter:
            im = np.clip(im + noise.normal(0, jitter, im.shape), 0, 255).astype(np.uint8)
        if quality:
            im = jpeg(im, quality)
        if resize:
            small = cv2.resize(im, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
            im = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
        return features(im)

    return encode(original), encode(fax)


def dataset(paths, seed, count):
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    result = []
    for _ in range(count * 2):
        a, b = pair(paths, rng, noise)
        if a is not None and b is not None:
            result.extend([a, b])
        if len(result) == count * 2:
            return np.stack(result)
    raise RuntimeError("Not enough nonblank pairs")


def fit(rows):
    x = torch.as_tensor(rows, dtype=torch.float32)
    y = torch.tensor([0.0, 1.0]).repeat(len(x) // 2)
    mu, sigma = x.mean(dim=0), x.std(dim=0).clamp_min(0.015)
    x = (x - mu) / sigma
    net = nn.Sequential(nn.Linear(INPUTS, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.003)
    for _ in range(30):
        for batch in torch.randperm(len(x)).split(256):
            optim.zero_grad(set_to_none=True)
            pred = net(x[batch])[:, 0]
            nn.functional.binary_cross_entropy_with_logits(pred, y[batch]).backward()
            optim.step()
    params = dict(
        mean=mu.tolist(),
        scale=sigma.tolist(),
        layers=[
            dict(weight=m.weight.detach().tolist(), bias=m.bias.detach().tolist())
            for m in net
            if isinstance(m, nn.Linear)
        ],
    )
    with torch.no_grad():
        ref = net(x).sigmoid().flatten().numpy()
    np.testing.assert_allclose(ref, predict(rows, params), atol=3e-5)
    return params


def rates(x, params, threshold):
    pred = predict(x, params) >= threshold
    return dict(pairs=len(pred) // 2, damaged_held=int(pred[1::2].sum()), intact_held=int(pred[::2].sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(813504)
    paths = fonts()
    x = {}
    for name, settings in SPLITS.items():
        x[name] = dataset(paths, *settings)
        print(name, len(x[name]), flush=True)
    params = fit(x["fit"])
    # Aim to retain at most 0.5% of simulated damaged crops. No OCR result is a feature.
    scores = predict(x["calibrate"][1::2], params)
    cutoff = float(np.quantile(scores, 0.005, method="lower"))
    if not 0 < cutoff < 1:
        raise ValueError("Unusable calibration threshold")
    meta = dict(
        version=VERSION,
        fonts_sha256=digest(MODEL / "fonts.json"),
        seed=813504,
        partitions=SPLITS,
        epochs=30,
        batch=256,
        params=params,
        threshold=cutoff,
        tail=0.005,
        metrics={k: rates(v, params, cutoff) for k, v in x.items()},
    )
    meta["sha256"] = checksum(meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(meta, allow_nan=False, indent=1) + "\n", encoding="utf8")
    print(cutoff, meta["metrics"], flush=True)


if __name__ == "__main__":
    main()
