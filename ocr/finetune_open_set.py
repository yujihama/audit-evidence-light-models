"""Fine-tune selected sparse CTC rows on synthetic OFL text; keep the encoder frozen.

Requires torch, Pillow, fontTools, numpy, opencv-python and onnxruntime.
Writes candidate deltas outside the deployed models for separate regression testing.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import unicodedata

import cv2
from fontTools.ttLib import TTFont
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
import torch

MODELS = ("g4_clean_qat_int8", "g3f_clean_lite_p70", "g3f_clean_lite_p70_int8")
EXCLUDED = set("𠮷麒靑∑☃㊙∫♫♠♧◉∆㋐㌔⚠")
# Two independent fits prevent the more frequent symbol from dominating.
# Include the experimental reject class in both; export only the selected rows.
RECIPES = [
    ("□÷", "÷", [.56, .16, .12, .08, .08], .9995, "÷"),
    ("□÷恒※", "÷÷恒※", [.48, .16, .12, .08, .16], .9999, "恒"),
]


def samples(root, chars, count, split, targets, extras, frequencies):
    rng = np.random.default_rng(3700 + split)
    fonts = ["BIZUDGothic-Regular", "MPLUS1p-Regular", "ZenKakuGothicNew-Regular",
             "BIZUDMincho-Regular"] if not split else ["NotoSerifJP_wght"]
    images, labels = [], []
    for name in fonts:
        path = root / (name + ".ttf")
        with TTFont(path) as face:
            cmap = set(map(chr, face.getBestCmap()))
        known = sorted(set(chars).intersection(cmap) - set(targets + " "))
        symbols = [c for c in "※×＋－＝：・◎●▲△☆★○◇①⑦②￥％１２３４５６７８９０" if c in known]
        # Separate unseen characters by code point as well as by font.
        unseen = sorted(c for c in cmap.difference(chars, EXCLUDED)
                        if (ord(c) % 5 == 0) == bool(split)
                        and (0x2000 <= ord(c) <= 0x32ff or 0x4e00 <= ord(c) <= 0x9fff)
                        and unicodedata.category(c)[0] in "LS")
        marks = [c for c in unseen if ord(c) < 0x3300]
        faces = [ImageFont.truetype(str(path), size) for size in range(17, 29)]
        for _ in range(count // len(fonts)):
            image = Image.new("L", (208, 32), 255)
            draw = ImageDraw.Draw(image)
            face = faces[rng.integers(len(faces))]
            y = int(rng.integers(12, 17))
            line = []
            for j in range(8):
                pool = (known, symbols, unseen, marks, extras)[rng.choice(5, p=frequencies)]
                c = pool[rng.integers(len(pool))]
                draw.text((20+24*j, y), c, font=face, fill=20, anchor="mm")
                line.append(c if c in chars else "□")
            a = np.asarray(image)
            if rng.random() < .4:
                height = int(rng.integers(14, 28))
                a = cv2.resize(cv2.resize(a, (height*6, height), interpolation=cv2.INTER_AREA),
                               (208, 32), interpolation=cv2.INTER_CUBIC)
            images.append(a)
            labels.append(line)
    return np.stack(images), np.array(labels)


def features(session, pool, w, b, tau):
    images, labels = pool
    chunks = []
    for start in range(0, len(images), 64):
        x = np.pad(images[start:start+64], ((0, 0), (0, 0), (0, 16)), constant_values=255)
        f, zb = session.run(None, {"image": x[:, None].astype(np.float32) / 255})
        # Ignore blanks and ambiguous alignments at character boundaries.
        i, t = np.where(zb > tau)
        pos = ((t + .5) * 224 / zb.shape[1] - 20) / 24
        valid = (pos > -.42) & (pos < 7.42) & (np.abs(pos - pos.round()) < .42)
        i, t = i[valid], t[valid]
        y = labels[start+i, pos[valid].round().astype(int)]
        chunks.append((f[i, :, t], y))
    feats = torch.tensor(np.concatenate([x for x, _ in chunks]), device=w.device)
    ys = np.concatenate([y for _, y in chunks])
    frozen = torch.cat([(x @ w.T + b).max(1).values for x in feats.split(1024)])
    return feats, ys, frozen


def train(model, pools, device, targets, quantile, selected):
    head = np.load(model / "line_head.npz")
    w, b = (torch.tensor(head[k], dtype=torch.float32, device=device) for k in ("W", "b"))
    chars = (model / "chars.txt").read_text(encoding="utf8").rstrip("\n")
    rows = [chars.index(c)+1 for c in targets]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model / "line_body.onnx"), opts, providers=["CPUExecutionProvider"])
    x, labels, mx = features(session, pools[0], w, b, float(head["tau"]))
    xv, val, mv = features(session, pools[1], w, b, float(head["tau"]))
    dw = torch.zeros_like(w[rows], requires_grad=True)
    db = torch.zeros_like(b[rows], requires_grad=True)
    opt = torch.optim.Adam([dw, db], lr=.025)
    y = torch.tensor(np.stack([labels == c for c in targets], 1), device=device)
    for step in range(450):
        idx = torch.randint(len(x), (2048,), device=device)
        gap = x[idx] @ (w[rows] + dw).T + b[rows] + db - mx[idx, None]
        # Frozen best logit is a hard competitor; discourage overriding known text.
        loss = torch.nn.functional.softplus(torch.where(y[idx], 2-gap, gap+3)).mean() + .003 * dw.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    scales = dw.detach().abs().amax(1).clamp_min(1e-9) / 127
    quant = (dw.detach() / scales[:, None]).round().to(torch.int8)
    gap = xv @ (w[rows] + quant * scales[:, None]).T + b[rows] + db.detach() - mv[:, None]
    bias = db.detach().clone()
    for j, c in enumerate(targets):
        positive = torch.tensor(val == c, device=device)
        known = torch.tensor((val != c) & (val != "□"), device=device)
        # Limit new overrides on independent known-character calibration frames.
        shift = torch.quantile(gap[known, j], quantile).clamp_min(0)
        bias[j] -= shift
        print(model.name, c, "frames", len(val), "above frozen max", int((gap[positive, j] > shift).sum()),
              "/", int(positive.sum()), "known overrides", int((gap[known, j] > shift).sum()), flush=True)
    i = targets.index(selected)
    return rows[i], scales[i].item(), bias[i].item(), quant[i].cpu().numpy().tobytes()


def export(out, model, results):
    rows, scales, biases, weights = zip(*results)
    data = dict(model=model, dim=len(weights[0]), rows=rows, scales=scales, db=biases,
                q_dW_b64=base64.b64encode(b"".join(weights)).decode())
    (out / model).mkdir(parents=True, exist_ok=True)
    (out / model / "line_head_delta.json").write_bytes((json.dumps(data) + "\n").encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", type=Path, default=os.getenv("FONT_DIR", "../data/fonts_free"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    torch.manual_seed(37)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parent / "models"
    alphabet = (root / MODELS[0] / "chars.txt").read_text(encoding="utf8").rstrip("\n")
    results = {name: [] for name in MODELS}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for targets, extras, frequencies, quantile, selected in RECIPES:
        torch.manual_seed(37)
        pools = [samples(args.font_dir, alphabet, n, i, targets, extras, frequencies)
                 for i, n in enumerate([6400, 2000])]
        for name in MODELS:
            chars = (root / name / "chars.txt").read_text(encoding="utf8").rstrip("\n")
            if set(chars) != set(alphabet):
                raise ValueError(f"Unexpected vocabulary for {name}")
            results[name].append(train(root / name, pools, device, targets, quantile, selected))
    for name in MODELS:
        export(args.out, name, results[name])
