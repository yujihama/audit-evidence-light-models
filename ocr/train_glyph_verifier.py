"""Train the optional isolated printed glyph verifier on OFL fonts."""

import argparse
import os
from pathlib import Path
import random
import unicodedata

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional as F

FONTS = [
    "BIZUDGothic-Regular",
    "BIZUDMincho-Regular",
    "BIZUDGothic-Bold",
    "NotoSansJP_wght",
    "NotoSerifJP_wght",
    "MPLUS1p-Regular",
    "MPLUS1p-Bold",
    "ZenMaruGothic-Regular",
    "ZenOldMincho-Regular",
    "IBMPlexSansJP-Regular",
    "Kosugi-Regular",
    "SawarabiGothic-Regular",
    "KleeOne-Regular",
    "HinaMincho-Regular",
]
EXCLUDE = set(
    "𠮷麒靑∑☃㊙∫♫♠♧◉∆㋐㌔⚠☂☀♣♥♨☎♬♦☞✿♪★☆♩♤◈◯▣⊗◐◎∇≪∮⊥≠≒∞∂√∝⊿∴㊗㊥㈱㌢㍻㍍㍑㋑㋒㊧㊨〠〒卍螺蟻麟鴎鯨驚薔薇髙龍髪辻贔屓賜煉錬鷺隼"
)


def dataset(root, chars):
    rng = random.Random(372)
    images, labels = [], []
    ids = {c: i + 1 for i, c in enumerate(chars) if not c.isspace() and c != "□"}
    for name in FONTS:
        path = root / (name + ".ttf")
        with TTFont(path) as f:
            cmap = set(map(chr, f.getBestCmap()))
        unknown = sorted(
            c
            for c in cmap.difference(chars, EXCLUDE)
            if 0x2000 <= ord(c) <= 0x9FFF and unicodedata.category(c)[0] in "LS"
        )
        rng.shuffle(unknown)
        symbols = [c for c in unknown if ord(c) < 0x3400]
        known = sorted(set(ids) & cmap)
        marks = [c for c in known if c.isascii() or unicodedata.category(c)[0] in "PSN"]
        fonts = [ImageFont.truetype(str(path), size) for size in (21, 26, 31, 36)]
        for c in known + marks * 3 + unknown[:850] + symbols:
            im = Image.new("L", (56, 56))
            ImageDraw.Draw(im).text((28, 28), c, font=rng.choice(fonts), anchor="mm", fill=255)
            a = np.asarray(im)
            ys, xs = np.where(a > 75)
            if not len(xs):
                continue
            a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            h, w = a.shape
            d = max(h, w)
            h, w = [max(1, (v * 22 + d // 2) // d) for v in (h, w)]
            out = np.zeros((24, 24), np.uint8)
            y, x = (24 - h) // 2, (24 - w) // 2
            out[y : y + h, x : x + w] = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
            images.append(out)
            labels.append(ids.get(c, 0))
    return torch.tensor(np.stack(images), device="cuda")[:, None].float() / 255, torch.tensor(
        labels, device="cuda"
    )


def train(root, out):
    torch.manual_seed(372)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    chars = (
        (Path(__file__).parent / "models/g4_clean_qat_int8/chars.txt")
        .read_text(encoding="utf8")
        .rstrip("\n")
    )
    x, y = dataset(root, chars)
    print("samples", len(y), flush=True)
    layers = []
    prev = 1
    for k in [24, 48, 80]:
        for _ in range(2):
            layers.extend(
                [nn.Conv2d(prev, k, 3, padding=1, bias=False), nn.BatchNorm2d(k), nn.ReLU()]
            )
            prev = k
        layers.append(nn.MaxPool2d(2))
    net = (
        nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(720, 160),
            nn.BatchNorm1d(160),
            nn.Linear(160, len(chars) + 1),
        )
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    steps = (len(y) + 511) // 512
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=38, steps_per_epoch=steps, pct_start=0.12
    )
    for epoch in range(38):
        correct = 0
        for idx in torch.randperm(len(y), device="cuda").split(512):
            a = x[idx]
            theta = (
                torch.eye(2, 3, device="cuda")[None]
                + torch.randn(len(a), 2, 3, device="cuda") * 0.032
            )
            a = F.grid_sample(
                a, F.affine_grid(theta, a.shape, align_corners=False), align_corners=False
            )
            a = (a * (0.8 + 0.7 * torch.rand(len(a), 1, 1, 1, device="cuda"))).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(a.contiguous(memory_format=torch.channels_last))
                loss = F.cross_entropy(logits, y[idx])
            loss.backward()
            opt.step()
            schedule.step()
            correct += (logits.argmax(1) == y[idx]).sum()
        print(epoch, float(correct) / len(y), flush=True)
    net.eval().cpu()
    torch.onnx.export(
        net,
        torch.zeros(1, 1, 24, 24),
        str(out),
        input_names=["image"],
        output_names=["scores"],
        dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--font-dir", type=Path, default=os.environ.get("FONT_DIR", "../data/fonts_free")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.font_dir, args.out)
