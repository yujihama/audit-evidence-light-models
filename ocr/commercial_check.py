"""100% commercial-clean Line Checker (c2_clean) trainer and ONNX exporter.

Replaces linecheck2.py (which used Windows/Office fonts and tainted prep.pkl) with:
- Fonts: ONLY FONT_DIR (38 SIL OFL-1.1 / Apache-2.0 Google Fonts via free_fonts.py)
  + SIL OFL-1.1 non-JP script fonts in OTHER_FONT_DIR (NotoSansKR, NotoSansSC, NotoSansThai,
    NotoSansDevanagari, plus Arimo/Tinos from FONT_DIR for Cyrillic/Greek).
- Real data: ONLY prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc).
- Synthetic text: ONLY commercial_synth.py (zero wordfreq).
- Architecture: LineCheck2(w=1.0), ONNX input image [B, 1, 32, W], output logits [B, 8, W/4].

Usage:
  python commercial_check.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 24000] [--batch 192] [--width 1.0] [--workers 10]
"""
import argparse
import os
import pickle
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import free_fonts
import detsynth as D
import noisesynth as NS
from ocr_pipe import crop as pipe_crop

S = CS.S
SYM = set("0oO8xXzZsSHINl-.,:=+|/\\~ー一・…〃○●□■◇*×")
SHORT = list("-ー〃○×△●1234567890.,:") + [
    "--", "---", "〃", "同上", "済", "無", "有", "レ", "✓", "OK", "NG",
    "0", "00", "1", "10", "11", "12", "円", "個", "式", "本",
]
SIMP = "这们说时过发对还经开问进现见实际业东车门马书华电话亿与专为认让给谁请读写买卖钱银题页员边远运达连选区医药关闭间闻阳阴险隐难须顾顺领频颜风飞饭馆验骑鱼鸟龙"


def _load_hand_and_other_fonts():
    font_dir = os.environ["FONT_DIR"]
    other_dir = os.environ.get("OTHER_FONT_DIR", CS.DEFAULT_OTHER_FONT_DIR)
    jp, lat, hand_jp = free_fonts.listing(font_dir)
    hand_lat = [p for p in lat if os.path.basename(p).startswith(("Caveat", "CourierPrime"))] or lat[:2]
    if not hand_jp:
        hand_jp = [p for p, _ in jp[:4]]

    other_specs = [
        (os.path.join(other_dir, "NotoSansKR_wght.ttf"), lambda r: "".join(chr(int(r.integers(0xAC00, 0xD7A4))) for _ in range(int(r.integers(2, 12))))),
        (os.path.join(other_dir, "NotoSansSC_wght.ttf"), lambda r: "".join(str(r.choice(list(SIMP))) if r.random() < 0.6 else str(r.choice(S.KANJI1[:1500])) for _ in range(int(r.integers(3, 14))))),
        (os.path.join(other_dir, "NotoSansThai.ttf"), lambda r: "".join(chr(int(r.integers(0x0E01, 0x0E2F))) for _ in range(int(r.integers(3, 16))))),
        (os.path.join(other_dir, "NotoSansDevanagari.ttf"), lambda r: "".join(chr(int(r.integers(0x0915, 0x093A))) for _ in range(int(r.integers(3, 12))))),
        (os.path.join(font_dir, "Arimo_wght.ttf"), lambda r: "".join(chr(int(r.integers(0x0410, 0x0450))) for _ in range(int(r.integers(3, 16))))),
        (os.path.join(font_dir, "Tinos-Regular.ttf"), lambda r: "".join(chr(int(r.integers(0x0391, 0x03CA))) for _ in range(int(r.integers(3, 14)))).replace("\u03a2", "α")),
    ]
    other = [(p, fn) for p, fn in other_specs if os.path.exists(p)]
    return hand_jp, hand_lat, other


HAND_JP, HAND_LAT, OTHER_FONTS = _load_hand_and_other_fonts()


def fit32(a, max_w=512):
    w = int(np.clip(round(a.shape[1] * 32 / max(a.shape[0], 1)), 16, max_w))
    return cv2.resize(a, (w, 32), interpolation=cv2.INTER_AREA)


def script_of(t):
    return 0 if any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in t) else 1


def warp(rng, a, amp):
    h, w = a.shape
    gx = cv2.resize(rng.normal(0, 1, (3, max(2, w // 24 + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * amp
    gy = cv2.resize(rng.normal(0, 1, (3, max(2, w // 24 + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * amp
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(a, xx + gx, yy + gy, cv2.INTER_LINEAR, borderValue=255)


def hand_line_clean(rng):
    for _ in range(10):
        k = rng.random()
        t = CS.rand_line_clean(rng, int(rng.integers(2, 20))) if k < 0.75 else str(rng.choice(SHORT + ["1", "25", "380", "12/3", "済", "山田", "佐藤", "OK"]))
        fs = int(rng.integers(22, 46))
        jf = str(rng.choice(HAND_JP))
        lf = str(rng.choice(HAND_LAT))
        ink = int(rng.integers(0, 110))
        im = Image.new("L", (int(fs * (len(t) + 3) * 1.25), fs * 3), 255)
        x = fs * 0.5
        ok = False
        tilt = rng.uniform(-0.06, 0.06)
        for ch in t:
            if ch.isspace():
                x += fs * 0.4
                continue
            f = ImageFont.truetype(lf if ord(ch) < 128 else jf, max(8, int(fs * rng.uniform(0.85, 1.15))))
            g = Image.new("L", (fs * 2, fs * 2), 0)
            ImageDraw.Draw(g).text((fs * 0.4, fs * 0.3), ch, font=f, fill=255)
            g = g.rotate(rng.uniform(-7, 7), resample=Image.BILINEAR)
            bb = g.getbbox()
            if bb is None:
                continue
            g = g.crop(bb)
            y = fs * 0.9 + (bb[1] - fs * 0.3) + rng.uniform(-0.07, 0.07) * fs + tilt * x
            im.paste(Image.new("L", g.size, ink), (int(x), int(y)), g)
            x += g.size[0] + fs * rng.uniform(0.0, 0.22)
            ok = True
        if not ok:
            continue
        a = np.asarray(im)
        ys, xs = np.where(a < 200)
        if len(ys) < 5:
            continue
        m = int(fs * 0.25)
        a = a[
            max(0, ys.min() - int(rng.integers(1, m + 2))):ys.max() + int(rng.integers(2, m + 3)),
            max(0, xs.min() - int(rng.integers(0, fs))):xs.max() + int(rng.integers(1, fs)),
        ]
        a = warp(rng, a, rng.uniform(0.6, 2.2) * fs / 32)
        if rng.random() < 0.3:
            a = cv2.erode(a, np.ones((2, 2), np.uint8))
        return fit32(S.degrade(rng, a, 0.6)), t
    return CS.line_sample_clean(rng, max_w=512)


def other_line_clean(rng):
    for _ in range(10):
        fn, gen = OTHER_FONTS[int(rng.integers(len(OTHER_FONTS)))]
        t = gen(rng)
        fs = int(rng.integers(16, 44))
        f = ImageFont.truetype(fn, fs)
        im = Image.new("L", (int(fs * (len(t) + 3) * 1.2), fs * 3), 255)
        ImageDraw.Draw(im).text((fs // 2, fs // 2), t, font=f, fill=0)
        a = np.asarray(im)
        ys, xs = np.where(a < 128)
        if len(ys) < 5:
            continue
        m = int(fs * 0.3)
        a = a[
            max(0, ys.min() - int(rng.integers(1, m + 2))):ys.max() + int(rng.integers(2, m + 3)),
            max(0, xs.min() - int(rng.integers(0, fs))):xs.max() + int(rng.integers(1, fs)),
        ]
        return fit32(S.degrade(rng, a, 0.9)), t
    return hand_line_clean(rng)


def neg_synth_clean(rng):
    k = rng.random()
    if k < 0.28:
        a, _ = CS.line_sample_clean(rng, max_w=512)
        bg = float(np.median(a))
        f = a[:, ::-1].astype(np.float32)
        f = bg - (bg - f) * rng.uniform(0.08, 0.4)
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.2)) + rng.normal(0, rng.uniform(0, 5), f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)
    if k < 0.45:
        a, _ = CS.line_sample_clean(rng, max_w=512)
        b, _ = CS.line_sample_clean(rng, max_w=512)
        w = min(a.shape[1], b.shape[1])
        c = int(rng.integers(10, 22))
        return np.concatenate([a[32 - c:, :w], b[:32 - c, :w]], 0)
    W, H = int(rng.integers(60, 420)), int(rng.integers(14, 60))
    if k < 0.72:
        im = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(im)
        D.picture(rng, d, (0, 0, W, H), [], None, im)
        if rng.random() < 0.5:
            S.clutter(rng, d, W, H, 14)
        return fit32(S.degrade(rng, np.asarray(im), 0.8, th=20))
    if k < 0.88:
        # Noisesynth background junk (speckles, fibers, halftone, crease shadow) on >=256px canvas
        ch, cw = max(256, H * 2), max(256, W * 2)
        a = np.full((ch, cw), 255.0, np.float32)
        for op_name in rng.choice(["specks", "grain", "texture", "streaks", "halftone", "crumple", "relief", "blots"], size=int(rng.integers(1, 4)), replace=False):
            a = NS.OPS[str(op_name)](rng, np.clip(a, 0, 255).astype(np.float32))
        y0, x0 = (ch - H * 2) // 2, (cw - W * 2) // 2
        return fit32(np.clip(a[y0:y0 + H * 2, x0:x0 + W * 2], 0, 255).astype(np.uint8))
    a = np.full((H, W), 255, np.uint8)
    if rng.random() < 0.6:
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.6:
                cv2.line(a, (0, int(rng.integers(0, H))), (W, int(rng.integers(0, H))), int(rng.integers(0, 150)), int(rng.integers(1, 3)))
            else:
                cv2.line(a, (int(rng.integers(0, W)), 0), (int(rng.integers(0, W)), H), int(rng.integers(0, 150)), int(rng.integers(1, 3)))
    return fit32(S.degrade(rng, a, 1.0, th=20))


def load_teach_clean(prep_pkl):
    if not prep_pkl or not os.path.exists(prep_pkl):
        return {}, []
    teach = pickle.load(open(prep_pkl, "rb"))
    CS.assert_clean_keys(teach.keys())
    keys = sorted(teach)
    return teach, keys


def neg_real(rng, teach, tr_keys, data_root):
    for _ in range(20):
        key = tr_keys[int(rng.integers(len(tr_keys)))]
        v = teach[key]
        w, h = v["wh"]
        bh = int(rng.integers(14, 44))
        bw = int(bh * rng.uniform(1.0, 9))
        x = int(rng.integers(0, max(1, w - bw)))
        y = int(rng.integers(0, max(1, h - bh)))
        Q = v["raw"]
        if len(Q) and ((Q[:, :, 0].max(1) > x - 4) & (Q[:, :, 0].min(1) < x + bw + 4) & (Q[:, :, 1].max(1) > y - 4) & (Q[:, :, 1].min(1) < y + bh + 4)).any():
            continue
        g = cv2.imdecode(np.fromfile(os.path.join(data_root, key[0], key[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        a = pipe_crop(g, [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])
        if a is not None:
            return a[:, :512]
    return neg_synth_clean(rng)


def pos_real(rng, buf, teach, tr_keys, data_root):
    while not buf:
        key = tr_keys[int(rng.integers(len(tr_keys)))]
        v = teach[key]
        tm = v.get("tm")
        ok = [k for k, (s, t) in enumerate(zip(v["s"], v["t"])) if t.strip() and s >= 0.9 and (tm is None or tm[k] == t)]
        if not ok:
            continue
        g = cv2.imdecode(np.fromfile(os.path.join(data_root, key[0], key[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        for k in rng.choice(ok, min(16, len(ok)), replace=False):
            q = v["q"][k].copy()
            e1 = (q[1] - q[0] + q[2] - q[3]) / 2
            e2 = (q[3] - q[0] + q[2] - q[1]) / 2
            L = np.linalg.norm(e1) + 1e-6
            h = np.linalg.norm(e2) + 1e-6
            u = e1 / L
            w = e2 / h
            py = h * rng.uniform(0.02, 0.25)
            px = h * rng.uniform(0.05, 0.4)
            a = pipe_crop(g, q + np.array([-px * u - py * w, px * u - py * w, px * u + py * w, -px * u + py * w], np.float32))
            if a is not None and a.shape[1] <= 512:
                buf.append((a, v["t"][k]))
    return buf.pop()


def sample_clean(rng, buf, teach, tr_keys, data_root):
    k = rng.random()
    kind = 0
    t = ""
    if k < 0.30:
        a, t = CS.line_sample_clean(rng, max_w=512)
        sc = script_of(t)
    elif k < 0.36:
        t = str(rng.choice(SHORT))
        a, _ = CS.line_sample_clean(rng, max_w=512, text=t)
        sc = script_of(t)
    elif k < 0.50 and tr_keys:
        a, t = pos_real(rng, buf, teach, tr_keys, data_root)
        sc = script_of(t)
    elif k < 0.66:
        a, t = hand_line_clean(rng)
        kind = 1
        sc = script_of(t)
    elif k < 0.73 and OTHER_FONTS:
        a, t = other_line_clean(rng)
        sc = 2
    elif k < 0.90 or not tr_keys:
        a = neg_synth_clean(rng)
        kind = 2
        sc = -1
    else:
        a = neg_real(rng, teach, tr_keys, data_root)
        kind = 2
        sc = -1
    if a.shape[0] != 32:
        a = fit32(a)
    o = -1 if kind == 2 else 0
    if rng.random() < 0.5:
        a = np.ascontiguousarray(a[::-1, ::-1])
        if kind != 2:
            o = -1 if all(c in SYM or c.isspace() for c in t) else 1
    return a[:, :512], kind, o, sc


def ds(i, o, s=(1, 1)):
    return nn.Sequential(
        nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False),
        nn.BatchNorm2d(i),
        nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class LineCheck2(nn.Module):
    def __init__(self, w=1.0):
        super().__init__()
        c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c(16), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32), (2, 2)),
            ds(c(32), c(64)),
            ds(c(64), c(96), (2, 1)),
            ds(c(96), c(96)),
            ds(c(96), c(128), (2, 1)),
            nn.Conv2d(c(128), c(128), (2, 1), bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.seq = nn.Sequential(
            nn.Conv1d(c(128), c(128), 7, padding=3, groups=c(128), bias=False),
            nn.BatchNorm1d(c(128)),
            nn.ReLU(inplace=True),
            nn.Conv1d(c(128), c(128), 1, bias=False),
            nn.BatchNorm1d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv1d(c(128), 8, 1)

    def forward(self, x):
        return self.out(self.seq(self.cnn(x).squeeze(2)))


class CleanCheckStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, prep_pkl, data_root):
        self.seed = seed
        self.prep_pkl = prep_pkl
        self.data_root = data_root

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        teach, keys = load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        buf = []
        while True:
            yield sample_clean(rng, buf, teach, tr_keys, self.data_root)


def collate(b):
    w = (max(x[0].shape[1] for x in b) + 15) // 16 * 16
    x = torch.ones(len(b), 1, 32, w)
    for i, s in enumerate(b):
        x[i, 0, :, :s[0].shape[1]] = torch.from_numpy(s[0].astype(np.float32) / 255.0)
    return (
        x,
        torch.tensor([s[1] for s in b]),
        torch.tensor([s[2] for s in b]),
        torch.tensor([s[3] for s in b]),
        torch.tensor([s[0].shape[1] for s in b]),
    )


def pooled(lg, ws):
    T = lg.shape[2]
    m = (torch.arange(T, device=lg.device)[None] < ((ws.to(lg.device) + 3) // 4).clamp(min=1)[:, None]).float()
    return (lg * m[:, None]).sum(2) / m.sum(1, keepdim=True)


def losses(z, k, o, sc):
    return (
        F.cross_entropy(z[:, :3], k, label_smoothing=0.03)
        + F.cross_entropy(z[:, 3:5], o, ignore_index=-1)
        + F.cross_entropy(z[:, 5:8], sc, ignore_index=-1)
    )


def train_c2(data_root, prep_pkl, out_dir, steps=24000, bs=192, width=1.0, workers=10):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teach, keys = load_teach_clean(prep_pkl)
    tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(4242)
    vb = []
    val = [sample_clean(rng, vb, teach, val_keys or tr_keys, data_root) for _ in range(min(4000, max(500, steps)))]
    net = LineCheck2(width).to(dev)
    print(
        f"c2_clean: params={sum(p.numel() for p in net.parameters())} real_pages={len(tr_keys)} "
        f"hand_jp={len(HAND_JP)} hand_lat={len(HAND_LAT)} other={len(OTHER_FONTS)} val={len(val)}",
        flush=True,
    )
    dl = torch.utils.data.DataLoader(
        CleanCheckStream(9, prep_pkl, data_root),
        batch_size=bs,
        num_workers=workers,
        collate_fn=collate,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=max(steps, 4), pct_start=max(0.05, 2.0 / max(steps, 4)))
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    t0 = time.time()
    tl = 0.0
    for step, (x, k, o, sc, ws) in enumerate(dl, 1):
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            lg = net(x.to(dev, non_blocking=True))
        loss = losses(pooled(lg.float(), ws), k.to(dev), o.to(dev), sc.to(dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tl += loss.item()
        if step % 500 == 0 or step == steps:
            n_ = 500 if step % 500 == 0 else (step % 500)
            print(f"step {step} loss {tl / n_:.4f} {step / (time.time() - t0):.1f} it/s", flush=True)
            tl = 0.0
        if step % 4000 == 0 or step == steps:
            net.eval()
            Z = []
            with torch.no_grad():
                for i in range(0, len(val), 200):
                    b = collate(val[i:i + 200])
                    Z.append(pooled(net(b[0].to(dev)).float(), b[4]).cpu())
            Z = torch.cat(Z).numpy()
            K = np.array([s[1] for s in val])
            O = np.array([s[2] for s in val])
            SC = np.array([s[3] for s in val])
            pk = Z[:, :3].argmax(1)
            po = Z[:, 3:5].argmax(1)
            ps = Z[:, 5:8].argmax(1)
            net.train()
            print(
                "  val: kind=%.4f (print=%.4f hand=%.4f non=%.4f fp_non=%.4f) | orient=%.4f | script=%.4f (other=%.4f)"
                % (
                    (pk == K).mean(),
                    (pk[K == 0] == 0).mean() if (K == 0).any() else 0.0,
                    (pk[K == 1] == 1).mean() if (K == 1).any() else 0.0,
                    (pk[K == 2] == 2).mean() if (K == 2).any() else 0.0,
                    (pk[K < 2] == 2).mean() if (K < 2).any() else 0.0,
                    (po == O)[O >= 0].mean() if (O >= 0).any() else 0.0,
                    (ps == SC)[SC >= 0].mean() if (SC >= 0).any() else 0.0,
                    (ps[SC == 2] == 2).mean() if (SC == 2).any() else 0.0,
                ),
                flush=True,
            )
            torch.save(net.state_dict(), os.path.join(out_dir, "check.pt"))
        if step >= steps:
            break
    net.eval().cpu()
    onnx_path = os.path.join(out_dir, "check.onnx")
    torch.onnx.export(
        net,
        torch.ones(1, 1, 32, 320),
        onnx_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "b", 3: "w"}, "logits": {0: "b", 2: "t"}},
        opset_version=17,
        dynamo=False,
    )
    print("C2_CLEAN_DONE", onnx_path, flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    train_c2(args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.width, args.workers)
