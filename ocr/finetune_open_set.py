"""Fine-tune selected sparse CTC rows on synthetic OFL text; keep the encoder frozen.

Pure NumPy + ONNX Runtime implementation (no torch dependency required).
Uses only SIL OFL open fonts from data/fonts_free and excludes evaluation unknown glyphs.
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

MODELS = ("g4_clean_qat_int8", "g3f_clean_lite_p70", "g3f_clean_lite_p70_int8")
EXCLUDED = set("𠮷麒靑∑☃㊙∫♫♠♧◉∆㋐㌔⚠薔薇檸檬")
RECIPES = [
    ("□÷", "÷", [0.56, 0.16, 0.12, 0.08, 0.08], 0.9998, "÷"),
    ("□÷恒※", "÷÷恒※", [0.48, 0.16, 0.12, 0.08, 0.16], 0.9999, "恒"),
]


def samples(root, chars, count, split, targets, extras, frequencies):
    rng = np.random.default_rng(3700 + split)
    fonts = (
        ["BIZUDGothic-Regular", "MPLUS1p-Regular", "ZenKakuGothicNew-Regular", "BIZUDMincho-Regular"]
        if not split
        else ["NotoSerifJP_wght"]
    )
    images, labels = [], []
    for name in fonts:
        path = root / (name + ".ttf")
        with TTFont(path) as face:
            cmap = set(map(chr, face.getBestCmap()))
        known = sorted(set(chars).intersection(cmap) - set(targets + " "))
        symbols = [c for c in "=+-:/※×＋－＝：・◎●▲△☆★○◇①⑦②￥％１２３４５６７８９０" if c in known]
        unseen = sorted(
            c
            for c in cmap.difference(chars, EXCLUDED)
            if (ord(c) % 5 == 0) == bool(split)
            and (0x2000 <= ord(c) <= 0x32FF or 0x4E00 <= ord(c) <= 0x9FFF)
            and unicodedata.category(c)[0] in "LS"
        )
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
                draw.text((20 + 24 * j, y), c, font=face, fill=20, anchor="mm")
                line.append(c if c in chars else "□")
            a = np.asarray(image)
            if rng.random() < 0.4:
                height = int(rng.integers(14, 28))
                a = cv2.resize(
                    cv2.resize(a, (height * 6, height), interpolation=cv2.INTER_AREA),
                    (208, 32),
                    interpolation=cv2.INTER_CUBIC,
                )
            images.append(a)
            labels.append(line)
    return np.stack(images), np.array(labels)


def features(session, pool, w, b, tau):
    images, labels = pool
    chunks = []
    for start in range(0, len(images), 64):
        x = np.pad(images[start : start + 64], ((0, 0), (0, 0), (0, 16)), constant_values=255)
        f, zb = session.run(None, {"image": x[:, None].astype(np.float32) / 255.0})
        i, t = np.where(zb > tau)
        pos = ((t + 0.5) * 224.0 / zb.shape[1] - 20.0) / 24.0
        valid = (pos > -0.42) & (pos < 7.42) & (np.abs(pos - np.round(pos)) < 0.42)
        i, t = i[valid], t[valid]
        y = labels[start + i, np.round(pos[valid]).astype(int)]
        chunks.append((f[i, :, t].astype(np.float32), y))
    feats = np.concatenate([c[0] for c in chunks], axis=0)
    ys = np.concatenate([c[1] for c in chunks], axis=0)
    frozen_parts = []
    w_t = np.ascontiguousarray(w.T, dtype=np.float32)
    for s in range(0, len(feats), 1024):
        logits = feats[s : s + 1024] @ w_t + b
        frozen_parts.append(logits.max(axis=1))
    frozen = np.concatenate(frozen_parts, axis=0)
    return feats, ys, frozen


def _sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def train(model, pools, targets, quantile, selected):
    head = np.load(model / "line_head.npz")
    w = head["W"].astype(np.float32)
    b = head["b"].astype(np.float32)
    chars = (model / "chars.txt").read_text(encoding="utf-8").rstrip("\n")
    rows = [chars.index(c) + 1 for c in targets]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model / "line_body.onnx"), opts, providers=["CPUExecutionProvider"])
    x, labels, mx = features(session, pools[0], w, b, float(head["tau"]))
    xv, val, mv = features(session, pools[1], w, b, float(head["tau"]))

    rng = np.random.default_rng(37)
    k_t = len(rows)
    dim = w.shape[1]
    dw = np.zeros((k_t, dim), dtype=np.float64)
    db = np.zeros(k_t, dtype=np.float64)
    mw, vw = np.zeros_like(dw), np.zeros_like(dw)
    mb, vb = np.zeros_like(db), np.zeros_like(db)
    lr, beta1, beta2, eps = 0.025, 0.9, 0.999, 1e-8

    y = np.stack([labels == c for c in targets], axis=1)
    w_rows = w[rows].astype(np.float64)
    b_rows = b[rows].astype(np.float64)
    inv_denom = 1.0 / (2048.0 * k_t)

    for step in range(1, 451):
        idx = rng.integers(0, len(x), size=2048)
        xb = x[idx].astype(np.float64)
        yb = y[idx]
        gap = xb @ (w_rows + dw).T + (b_rows + db) - mx[idx, None].astype(np.float64)
        # loss = mean(softplus(where(yb, 2 - gap, gap + 3))) + 0.003 * sum(dw^2)
        arg = np.where(yb, 2.0 - gap, gap + 3.0)
        sig = _sigmoid(arg)
        d_gap = np.where(yb, -sig, sig) * inv_denom
        g_dw = d_gap.T @ xb + 0.006 * dw
        g_db = d_gap.sum(axis=0)

        mw = beta1 * mw + (1.0 - beta1) * g_dw
        vw = beta2 * vw + (1.0 - beta2) * (g_dw * g_dw)
        mb = beta1 * mb + (1.0 - beta1) * g_db
        vb = beta2 * vb + (1.0 - beta2) * (g_db * g_db)
        c1 = 1.0 - beta1 ** step
        c2 = 1.0 - beta2 ** step
        dw -= lr * (mw / c1) / (np.sqrt(vw / c2) + eps)
        db -= lr * (mb / c1) / (np.sqrt(vb / c2) + eps)

    dw_f = dw.astype(np.float32)
    db_f = db.astype(np.float32)
    scales = np.maximum(np.abs(dw_f).max(axis=1), 1e-9) / 127.0
    quant = np.clip(np.round(dw_f / scales[:, None]), -127, 127).astype(np.int8)
    gap_v = xv @ (w[rows] + quant.astype(np.float32) * scales[:, None]).T + (b[rows] + db_f) - mv[:, None]
    bias = db_f.copy()
    for j, c in enumerate(targets):
        positive = val == c
        known = (val != c) & (val != "□")
        shift = max(0.0, float(np.quantile(gap_v[known, j], quantile)))
        bias[j] -= shift
        print(
            model.name,
            c,
            "frames",
            len(val),
            "above frozen max",
            int((gap_v[positive, j] > shift).sum()),
            "/",
            int(positive.sum()),
            "known overrides",
            int((gap_v[known, j] > shift).sum()),
            flush=True,
        )
    i = targets.index(selected)
    return int(rows[i]), float(scales[i]), float(bias[i]), quant[i].tobytes()


def export(out, model, results):
    rows, scales, biases, weights = zip(*results)
    data = dict(
        model=model,
        dim=len(weights[0]),
        rows=list(rows),
        scales=list(scales),
        db=list(biases),
        q_dW_b64=base64.b64encode(b"".join(weights)).decode(),
    )
    (out / model).mkdir(parents=True, exist_ok=True)
    (out / model / "line_head_delta.json").write_bytes((json.dumps(data) + "\n").encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", type=Path, default=Path(os.getenv("FONT_DIR", "../data/fonts_free")))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parent / "models"
    alphabet = (root / MODELS[0] / "chars.txt").read_text(encoding="utf-8").rstrip("\n")
    results = {name: [] for name in MODELS}
    for targets, extras, frequencies, quantile, selected in RECIPES:
        pools = [
            samples(args.font_dir, alphabet, n, i, targets, extras, frequencies)
            for i, n in enumerate([6400, 2000])
        ]
        for name in MODELS:
            chars = (root / name / "chars.txt").read_text(encoding="utf-8").rstrip("\n")
            if set(chars) != set(alphabet):
                raise ValueError(f"Unexpected vocabulary for {name}")
            results[name].append(train(root / name, pools, targets, quantile, selected))
    for name in MODELS:
        export(args.out, name, results[name])
