"""Train and per-channel INT8-quantize the single-character printed glyph verifier on OFL fonts."""

import argparse
import os
from pathlib import Path
import random
import unicodedata

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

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
    "𠮷麒靑∑☃㊙∫♫♠♧◉∆㋐㌔⚠☂☀♣♥♨☎♬♦☞✿♪★☆♩♤◈◯▣⊗◐◎∇≪∮⊥≠≒∞∂√∝⊿∴㊗㊥㈱㌢㍻㍍㍑㋑㋒㊧㊨〠〒卍螺蟻麟鴎鯨驚薔薇檸檬髙龍髪辻贔屓賜煉錬鷺隼"
)


def quantize_onnx_weights_per_channel_int8(onnx_path: Path):
    """Compress FP32 Conv/Gemm initializers >= 1024 elements to per-channel INT8 DequantizeLinear (opset >= 13)."""
    raw = onnx_path.read_bytes()

    def read_varint(buf, pos):
        res, shift = 0, 0
        while True:
            b = buf[pos]
            pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res, pos
            shift += 7

    def parse_fields(buf):
        pos, n = 0, len(buf)
        out = []
        while pos < n:
            tag, pos = read_varint(buf, pos)
            fn, wt = tag >> 3, tag & 7
            if wt == 0:
                val, pos = read_varint(buf, pos)
            elif wt == 2:
                ln, pos = read_varint(buf, pos)
                val = buf[pos : pos + ln]
                pos += ln
            elif wt == 5:
                val = buf[pos : pos + 4]
                pos += 4
            elif wt == 1:
                val = buf[pos : pos + 8]
                pos += 8
            else:
                raise ValueError(f"Unsupported protobuf wire type {wt}")
            out.append((fn, wt, val))
        return out

    def pb_varint(v):
        if v < 0:
            v += 1 << 64
        o = bytearray()
        while v > 0x7F:
            o.append((v & 0x7F) | 0x80)
            v >>= 7
        o.append(v)
        return bytes(o)

    def pb_field(fn, wt, val):
        tag = pb_varint((fn << 3) | wt)
        if wt == 0:
            return tag + pb_varint(val)
        if wt == 2:
            return tag + pb_varint(len(val)) + val
        return tag + val

    def parse_tensor(buf):
        dims, dt, name, raw_d, flt_d = [], 0, b"", None, None
        for fn, wt, val in parse_fields(buf):
            if fn == 1 and wt == 0:
                dims.append(val)
            elif fn == 1 and wt == 2:
                p = 0
                while p < len(val):
                    d, p = read_varint(val, p)
                    dims.append(d)
            elif fn == 2:
                dt = val
            elif fn == 4 and wt == 2:
                flt_d = np.frombuffer(val, dtype=np.float32).copy()
            elif fn == 8:
                name = val
            elif fn == 9:
                raw_d = val
        arr = None
        if dt == 1:
            if raw_d is not None:
                arr = np.frombuffer(raw_d, dtype=np.float32).reshape(dims).copy()
            elif flt_d is not None:
                arr = flt_d.reshape(dims).copy()
        return name, dt, dims, arr

    def make_tensor(name_b, arr, dt):
        b = b"".join(pb_field(1, 0, int(d)) for d in arr.shape)
        b += pb_field(2, 0, dt) + pb_field(8, 2, name_b) + pb_field(9, 2, np.ascontiguousarray(arr).tobytes())
        return b

    def make_dq_node(q_name, sc_name, zp_name, out_name):
        attr_axis = pb_field(1, 2, b"axis") + pb_field(3, 0, 0) + pb_field(20, 0, 2)
        return (
            pb_field(1, 2, q_name)
            + pb_field(1, 2, sc_name)
            + pb_field(1, 2, zp_name)
            + pb_field(2, 2, out_name)
            + pb_field(4, 2, b"DequantizeLinear")
            + pb_field(5, 2, attr_axis)
        )

    new_m = []
    for fn, wt, val in parse_fields(raw):
        if fn == 7 and wt == 2:
            nodes, inits, others, dq_nodes = [], [], [], []
            for gfn, gwt, gval in parse_fields(val):
                if gfn == 1:
                    nodes.append((gfn, gwt, gval))
                elif gfn == 5:
                    nm, dt, _, arr = parse_tensor(gval)
                    if dt == 1 and arr is not None and arr.ndim >= 2 and arr.size >= 1024:
                        flat = arr.reshape(arr.shape[0], -1)
                        sc = (np.maximum(np.abs(flat).max(axis=1), 1e-8) / 127.0).astype(np.float32)
                        q = np.clip(np.round(flat / sc[:, None]), -127, 127).astype(np.int8).reshape(arr.shape)
                        zp = np.zeros(arr.shape[0], dtype=np.int8)
                        q_nm, sc_nm, zp_nm = nm + b"_q8", nm + b"_sc", nm + b"_zp"
                        inits.extend([(5, 2, make_tensor(q_nm, q, 3)), (5, 2, make_tensor(sc_nm, sc, 1)), (5, 2, make_tensor(zp_nm, zp, 3))])
                        dq_nodes.append((1, 2, make_dq_node(q_nm, sc_nm, zp_nm, nm)))
                    else:
                        inits.append((gfn, gwt, gval))
                else:
                    others.append((gfn, gwt, gval))
            new_m.append((7, 2, b"".join(pb_field(f, w, v) for f, w, v in (dq_nodes + nodes + inits + others))))
        else:
            new_m.append((fn, wt, val))
    onnx_path.write_bytes(b"".join(pb_field(f, w, v) for f, w, v in new_m))


def dataset(root, chars):
    import torch

    rng = random.Random(372)
    images, labels = [], []
    ids = {c: i + 1 for i, c in enumerate(chars) if not c.isspace() and c != "□"}
    for name in FONTS:
        path = root / (name + ".ttf")
        with TTFont(path) as f:
            cmap = set(map(chr, f.getBestCmap()))
        unknown = sorted(
            c for c in cmap.difference(chars, EXCLUDE) if 0x2000 <= ord(c) <= 0x9FFF and unicodedata.category(c)[0] in "LS"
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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.tensor(np.stack(images), device=dev)[:, None].float() / 255, torch.tensor(labels, device=dev)


def train(root, out):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(372)
    torch.set_num_threads(3)
    chars = (Path(__file__).parent / "models/g4_clean_qat_int8/chars.txt").read_text(encoding="utf-8").rstrip("\n")
    x, y = dataset(root, chars)
    dev = x.device
    layers = []
    prev = 1
    for k in [24, 48, 80]:
        for _ in range(2):
            layers.extend([nn.Conv2d(prev, k, 3, padding=1, bias=False), nn.BatchNorm2d(k), nn.ReLU()])
            prev = k
        layers.append(nn.MaxPool2d(2))
    net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(720, 160), nn.BatchNorm1d(160), nn.Linear(160, len(chars) + 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    steps = (len(y) + 511) // 512
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.004, epochs=38, steps_per_epoch=steps, pct_start=0.12)
    for epoch in range(38):
        correct = 0
        for idx in torch.randperm(len(y), device=dev).split(512):
            a = x[idx]
            theta = torch.eye(2, 3, device=dev)[None] + torch.randn(len(a), 2, 3, device=dev) * 0.032
            a = F.grid_sample(a, F.affine_grid(theta, a.shape, align_corners=False), align_corners=False)
            a = (a * (0.8 + 0.7 * torch.rand(len(a), 1, 1, 1, device=dev))).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            logits = net(a)
            loss = F.cross_entropy(logits, y[idx])
            loss.backward()
            opt.step()
            schedule.step()
            correct += int((logits.argmax(1) == y[idx]).sum())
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
    quantize_onnx_weights_per_channel_int8(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-dir", type=Path, default=Path(os.environ.get("FONT_DIR", "../data/fonts_free")))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.font_dir, args.out)
