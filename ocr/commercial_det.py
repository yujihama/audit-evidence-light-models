"""100% commercial-clean from-scratch Line Detector (d4_clean) trainer and ONNX exporter.

Lineage policy:
- Fonts: ONLY FONT_DIR (38 SIL OFL-1.1 / Apache-2.0 Google Fonts via free_fonts.py).
- Real data: ONLY prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc).
- Synthetic data: ONLY detsynth2.page_sample / detsynth.page_sample (with FONT_DIR open fonts,
  zero wordfreq, zero imggen/src or editj).
- From-scratch initialization (no d4/d5c_8k checkpoint inheritance).

Usage:
  python commercial_det.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 35000] [--anchor-steps 8000] [--batch 16] [--width 1.0] [--workers 8]
"""
import argparse
import copy
import os
import pickle
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import detsynth as D
import detsynth2 as D2
import noisesynth as NS
from detnet import DetNet, Export, boxes_from_map

S = CS.S
SZ = 640
NKEYS = [k for k in NS.WEIGHT if k != "photo"]
NP = np.array([NS.WEIGHT[k] for k in NKEYS], np.float64)
NP = NP / NP.sum()
TOK_CLEAN = ["-"] * 8 + ["1"] * 4 + ["―", "ー", "0", "2", "3", "7", "/", "○", "×", "・", ".", ":", "*", "※", "■", "レ", "〃", "A", "B", "有", "無", "済", "否", "要", "10", "12", "100", "0.5", "--", "1,000", "OK", "NG"]


def iou_match(P, G, th):
    if len(P) == 0 or len(G) == 0:
        return 0
    p = np.concatenate([P.min(1), P.max(1)], 1)
    g = np.concatenate([G.min(1), G.max(1)], 1)
    iw = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None)
    inter = iw * ih
    iou = inter / (((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))[:, None] + ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[None] - inter).clip(1e-6)
    n = 0
    used = set()
    for i in np.argsort(-iou.max(1)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= th and j not in used:
            used.add(j)
            n += 1
    return n


def evaluate(net, val, dev):
    net.eval()
    ex = Export(net)
    tp = npred = ngt = 0
    with torch.no_grad():
        for a, Q, _ in val:
            o = ex(torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(dev))[0].float().cpu().numpy()
            P, _ = boxes_from_map(o[0], o[1], raw=True)
            Q = Q[(np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1) >= 4) & (np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1) >= 4)] if len(Q) else Q
            tp += iou_match(P, Q, 0.5)
            npred += len(P)
            ngt += len(Q)
    net.train()
    p = tp / max(npred, 1)
    r = tp / max(ngt, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def real_sample_clean(rng, teach, tr_keys, data_root, key=None, size=SZ, aug=True):
    key = key or tr_keys[int(rng.integers(len(tr_keys)))]
    g = cv2.imdecode(np.fromfile(os.path.join(data_root, key[0], key[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
    Q = teach[key]["q"].copy()
    h, w = g.shape
    s = 0.9 * float(np.exp(rng.uniform(np.log(0.55), np.log(1.4)))) if aug else 0.9
    g = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    Q = Q * s
    h, w = g.shape
    if aug and len(Q) and rng.random() < 0.7:
        c = Q[int(rng.integers(len(Q)))].mean(0)
        x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * size, 0, max(0, w - size)))
        y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * size, 0, max(0, h - size)))
    elif aug:
        x0 = int(rng.integers(0, max(1, w - size + 1)))
        y0 = int(rng.integers(0, max(1, h - size + 1)))
    else:
        x0 = max(0, (w - size) // 2)
        y0 = max(0, (h - size) // 2)
    a = np.full((size, size), 255, np.uint8)
    c = g[y0:y0 + size, x0:x0 + size]
    a[:c.shape[0], :c.shape[1]] = c
    Q = Q - [x0, y0]
    lo = Q.min(1)
    hi = Q.max(1)
    area = np.maximum((hi - lo).prod(1), 1e-6)
    inside = (np.clip(np.minimum(hi, [c.shape[1], c.shape[0]]) - np.maximum(lo, 0), 0, None)).prod(1) / area
    keep = inside >= 0.92
    cut = (inside > 0) & ~keep
    I = Q[cut]
    Q = Q[keep]
    if aug:
        if rng.random() < 0.4:
            a = S.degrade(rng, a, 0.6, th=20)
        if rng.random() < 0.02:
            a = 255 - a
        a, Q, I = D.rot90(rng, a, Q.astype(np.float32), I.astype(np.float32))
    return a, Q.astype(np.float32), I.astype(np.float32)


def _degrade_page(rng, a):
    """Apply 100% synthetic dark/low-contrast or noisesynth page degradation."""
    r = rng.random()
    if r < 0.45:
        bg = rng.uniform(42, 130)
        ink = rng.uniform(0, max(8.0, bg - 20.0))
        f = ink + (a.astype(np.float32) / 255.0) * (bg - ink)
        if rng.random() < 0.5:
            h, w = f.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            gx = (xx / max(w, 1) - rng.uniform(0.1, 0.9)) * rng.uniform(-0.45, 0.45)
            gy = (yy / max(h, 1) - rng.uniform(0.1, 0.9)) * rng.uniform(-0.45, 0.45)
            f = f * np.clip(1.0 + gx + gy, 0.45, 1.35)
        f = f + rng.normal(0, rng.uniform(2, 8), f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)
    op = str(rng.choice(["specks", "grain", "texture", "streaks", "halftone", "crumple", "copyfx", "wet", "fade"]))
    f = NS.OPS[op](rng, a.astype(np.float32))
    return np.clip(f, 0, 255).astype(np.uint8)


def _lighten(rng, a):
    bg = float(np.percentile(a[::4, ::4], 90)) if a.size else 255.0
    return np.clip(bg - (bg - a.astype(np.float32)) * rng.uniform(0.12, 0.55), 0, 255).astype(np.uint8)


def _add_noise_multi(rng, a):
    names = sorted(rng.choice(NKEYS, int(rng.choice([1, 1, 2, 2, 3])), replace=False, p=NP), key=NS.ORDER.index)
    f = a.astype(np.float32)
    for k in names:
        f = NS.OPS[k](rng, np.clip(f, 0, 255).astype(np.float32))
    return np.clip(f, 0, 255).astype(np.uint8)


def _tok_sample_clean(rng, n=SZ):
    """Commercial-clean dense symbol/token table (helps tell '-'/'1'/codes apart from streaks)."""
    k = 2 if rng.random() < 0.3 else 1
    W_ = n * k
    im = Image.new("L", (W_, W_), 255)
    d = ImageDraw.Draw(im)
    quads = []
    st = D.St(
        rng,
        fs=int(rng.integers(7, 15) if k == 2 or rng.random() < 0.4 else rng.integers(15, 30)) * k,
        fill=int(rng.integers(0, 110) if rng.random() < 0.65 else rng.integers(110, 215)),
    )
    fs = st.fs
    m = int(rng.integers(0, 40)) * k
    pitch = int(fs * rng.uniform(1.25, 3.0)) + 1
    xs = [m]
    while xs[-1] < W_ - m - fs * 2:
        xs.append(xs[-1] + int(fs * rng.uniform(1.6, 9)))
    xs[-1] = min(xs[-1], W_ - m)
    ncol = max(1, len(xs) - 1)
    kinds = rng.choice(4, ncol, p=[0.35, 0.25, 0.2, 0.2])
    align = [str(rng.choice(["l", "c", "c", "r"])) for _ in range(ncol)]
    grid = str(rng.choice(["full", "full", "h", "none", "v"]))
    lw = int(rng.choice([1, 1, 2])) * k
    lc = int(rng.integers(0, 190))
    pf = rng.uniform(0.35, 0.95)
    y = m
    ys = [m]
    while y + pitch <= W_ - m:
        for c in range(ncol):
            if rng.random() > pf:
                continue
            cw = xs[c + 1] - xs[c] - 4 - 2 * lw
            if cw < fs * 0.8:
                continue
            kd = int(kinds[c])
            if kd == 0 and rng.random() < 0.85:
                s = "-"
            elif kd <= 1:
                s = str(rng.choice(TOK_CLEAN))
            elif kd == 2:
                s = str(int(rng.integers(0, 10 ** int(rng.integers(1, 5)))))
            else:
                s = (CS.ident_o0(rng) if rng.random() < 0.45 else CS.rand_line_clean(rng, 1))[:8]
            s = st.fit(s, cw)
            if not s:
                continue
            tl = st.length(s)
            a_ = align[c]
            tx = xs[c] + lw + 2 + (0 if a_ == "l" else (cw - tl) / 2 if a_ == "c" else cw - tl)
            D.put(d, tx, y + (pitch - fs * 1.18) / 2 + rng.uniform(-0.06, 0.06) * fs, s, st, quads)
        y += pitch
        ys.append(y)
    if grid in ("full", "h"):
        for yy in ys:
            d.line([(xs[0], yy), (xs[-1], yy)], fill=lc, width=lw)
    if grid in ("full", "v"):
        for xx in xs:
            d.line([(xx, ys[0]), (xx, ys[-1])], fill=lc, width=lw)
    a = np.asarray(im)
    Q = np.array(quads, np.float32).reshape(-1, 4, 2)
    if k > 1:
        a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
        Q = Q / k
    if rng.random() < 0.4:
        M = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-2.5, 2.5), 1.0)
        a = cv2.warpAffine(a, M, (n, n), flags=cv2.INTER_LINEAR, borderValue=255)
        Q = Q @ M[:, :2].T + M[:, 2]
    if rng.random() < 0.6:
        a = S.degrade(rng, a, 0.4, th=20)
    return a, Q.astype(np.float32), np.zeros((0, 4, 2), np.float32)


def _syn_page_clean(rng):
    u = rng.random()
    if u < 0.55:
        return D.page_sample(rng, SZ, SZ)
    if u < 0.80:
        return D2.page_sample(rng, SZ, SZ, p_small=0.25, p_vert=0.25)
    return _tok_sample_clean(rng, SZ)


def _clean_tr_keys(keys, data_root):
    tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
    nf = os.path.join(HERE, "models", "n1", "noise.onnx")
    if len(tr_keys) > 100 and os.path.exists(nf):
        try:
            import auto_profile as AP
            nm = AP.NoiseModel(nf, threads=2)
            kept = []
            for k in tr_keys:
                g = cv2.imdecode(np.fromfile(os.path.join(data_root, k[0], k[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
                if g is not None and nm(g) < 25.0:
                    kept.append(k)
            if len(kept) >= max(40, len(tr_keys) // 3):
                print(f"d4_clean: NoiseModel kept {len(kept)}/{len(tr_keys)} clean permissive pages", flush=True)
                tr_keys = kept
        except Exception as e:
            print(f"d4_clean: NoiseModel filter skipped ({e})", flush=True)
    return tr_keys


class CleanDetStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, data_root, prep_pkl, real_frac=0.5, dark_p=0.18, tr_keys=None):
        self.seed = seed
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.real_frac = real_frac
        self.dark_p = dark_p
        self.tr_keys = tr_keys

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        teach = pickle.load(open(self.prep_pkl, "rb")) if self.prep_pkl and os.path.exists(self.prep_pkl) else {}
        CS.assert_clean_keys(teach.keys())
        keys = sorted(teach)
        tr_keys = list(self.tr_keys) if self.tr_keys is not None else [k for i, k in enumerate(keys) if i % 40 != 0]
        jp_keys = [k for k in tr_keys if k[0] in ("u_pol", "u_invjp")]
        pool_keys = tr_keys + jp_keys * 3
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            if pool_keys and rng.random() < self.real_frac:
                a, Q, I = real_sample_clean(rng, teach, pool_keys, self.data_root)
            else:
                a, Q, I = _syn_page_clean(rng)
            if rng.random() < 0.20:
                a = _lighten(rng, a)
            if rng.random() < self.dark_p:
                a = _degrade_page(rng, a)
            k, ig, hm = D.rasterize(Q, I, SZ, SZ)
            yield (
                torch.from_numpy(a.astype(np.float32) / 255.0)[None],
                torch.from_numpy(k),
                torch.from_numpy(ig),
                torch.from_numpy(hm),
            )


class CleanAnchorStream(torch.utils.data.IterableDataset):
    """Paired (noisy, clean) 640x640 crops for Stage-2 Noise-Anchor Consistency (100% clean lineage)."""
    def __init__(self, seed, data_root, prep_pkl, real_frac=0.5, tr_keys=None):
        self.seed = seed
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.real_frac = real_frac
        self.tr_keys = tr_keys

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        teach = pickle.load(open(self.prep_pkl, "rb")) if self.prep_pkl and os.path.exists(self.prep_pkl) else {}
        CS.assert_clean_keys(teach.keys())
        keys = sorted(teach)
        tr_keys = list(self.tr_keys) if self.tr_keys is not None else [k for i, k in enumerate(keys) if i % 40 != 0]
        jp_keys = [k for k in tr_keys if k[0] in ("u_pol", "u_invjp")]
        pool_keys = tr_keys + jp_keys * 3
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            if pool_keys and rng.random() < self.real_frac:
                key = pool_keys[int(rng.integers(len(pool_keys)))]
                g = cv2.imdecode(np.fromfile(os.path.join(self.data_root, key[0], key[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                Q = teach[key]["q"].copy()
                h, w = g.shape
                s = 0.9 * float(np.exp(rng.uniform(np.log(0.65), np.log(1.5))))
                g = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                Q = Q * s
                h, w = g.shape
                if len(Q) and rng.random() < 0.7:
                    c = Q[int(rng.integers(len(Q)))].mean(0)
                    x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * SZ, 0, max(0, w - SZ)))
                    y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * SZ, 0, max(0, h - SZ)))
                else:
                    x0 = int(rng.integers(0, max(1, w - SZ + 1)))
                    y0 = int(rng.integers(0, max(1, h - SZ + 1)))
                a0 = np.full((SZ, SZ), 255, np.uint8)
                sub = g[y0:y0 + SZ, x0:x0 + SZ]
                a0[:sub.shape[0], :sub.shape[1]] = sub
            else:
                a0, Q, I = _syn_page_clean(rng)
                if rng.random() < 0.12:
                    b, _, _ = NS.photo(rng, a0.astype(np.float32), Q, I)
                    a0 = np.clip(b, 0, 255).astype(np.uint8)
            a1 = _lighten(rng, a0) if rng.random() < 0.28 else a0
            if rng.random() < 0.65:
                a1 = _add_noise_multi(rng, a1)
            elif rng.random() < 0.5:
                a1 = _degrade_page(rng, a1)
            rk = int(rng.choice([0, 1, 2, 3], p=[0.84, 0.06, 0.04, 0.06]))
            inv = rng.random() < 0.02
            if rk:
                a0 = np.rot90(a0, -rk)
                a1 = np.rot90(a1, -rk)
            if inv:
                a0 = 255 - a0
                a1 = 255 - a1
            yield (
                torch.from_numpy(np.ascontiguousarray(a1).astype(np.float32) / 255.0)[None],
                torch.from_numpy(np.ascontiguousarray(a0).astype(np.float32) / 255.0)[None],
            )


def _anchor_parts(o, tgt, hgt):
    """train_det4.py connected-component hysteresis + clean-teacher consistency loss."""
    lg = o[:, 0].float()
    m = tgt > 0.3
    st = (tgt > 0.6).float()
    for _ in range(48):
        st = F.max_pool2d(st[:, None], 3, 1, 1)[:, 0] * m
    weak = m & (st < 0.5)
    pt = torch.where(weak, tgt, m.float())
    pos = pt > 0.3
    neg = ~pos
    bce = F.binary_cross_entropy_with_logits(lg, pt, reduction="none") - F.binary_cross_entropy(pt.clamp(1e-6, 1 - 1e-6), pt, reduction="none")
    npos = int(pos.sum())
    nneg = min(int(neg.sum()), 3 * npos + 2000)
    l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / max(npos + nneg, 1)
    dm = (~weak).float()
    pr = lg.sigmoid() * dm
    l_d = 1 - (2 * (pr * pt).sum() + 1) / (pr.sum() + (pt * dm).sum() + 1)
    hp = pos & (hgt > 0) & (pt > 0.5)
    l_h = F.l1_loss(o[:, 1].float()[hp], hgt[hp]) if hp.any() else lg.sum() * 0
    return l_b, l_d, l_h, pt, weak


def _export_det(net, onnx_path):
    m = copy.deepcopy(net).eval().cpu()
    torch.onnx.export(
        Export(m),
        torch.ones(1, 1, 640, 640),
        onnx_path,
        input_names=["image"],
        output_names=["map"],
        dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}},
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


def train_det_clean(data_root, prep_pkl, out_dir, steps=35000, bs=16, width=1.0, workers=8, real_frac=0.5, init_pt=None, lr=2e-3, dark_p=0.18, anchor_steps=8000):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teach = pickle.load(open(prep_pkl, "rb")) if prep_pkl and os.path.exists(prep_pkl) else {}
    CS.assert_clean_keys(teach.keys())
    keys = sorted(teach)
    tr_keys = _clean_tr_keys(keys, data_root)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(777)
    val_s = [D2.page_sample(rng, SZ, SZ) for _ in range(min(80, max(16, steps)))]
    val_r = [real_sample_clean(rng, teach, val_keys, data_root, key=k, size=960, aug=False) for k in val_keys[:80]] if val_keys else []
    val_n = [(_add_noise_multi(rng, a), Q, I) for a, Q, I in (val_r or val_s)[:60]]

    net = DetNet(width).to(dev)
    if init_pt:
        net.load_state_dict(torch.load(init_pt, map_location=dev))
        print(f"Initialized from {init_pt}", flush=True)
    print(f"d4_clean: params={sum(p.numel() for p in net.parameters())} real_pages={len(tr_keys)} val_real={len(val_r)} steps={steps} anchor_steps={anchor_steps} dark_p={dark_p}", flush=True)
    if steps > 0:
        dl = torch.utils.data.DataLoader(
            CleanDetStream(3, data_root, prep_pkl, real_frac=real_frac, dark_p=dark_p, tr_keys=tr_keys),
            batch_size=bs,
            num_workers=workers,
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 4), pct_start=max(0.05, 2.0 / max(steps, 4)))
        scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
        t0 = time.time()
        tl = np.zeros(3)
        eval_every = min(5000, max(500, steps // 4))
        for step, (x, k, ig, hm) in enumerate(dl, 1):
            x, k, ig, hm = x.to(dev, non_blocking=True), k.to(dev, non_blocking=True).float(), ig.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                o = net(x)
            lg = o[:, 0].float()
            valid = ig == 0
            pos = (k > 0) & valid
            neg = (k == 0) & valid
            bce = F.binary_cross_entropy_with_logits(lg, k, reduction="none")
            npos = int(pos.sum())
            nneg = min(int(neg.sum()), 3 * npos + 2000)
            l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / max(npos + nneg, 1)
            pr = lg.sigmoid() * valid
            l_d = 1 - (2 * (pr * k).sum() + 1) / (pr.sum() + (k * valid).sum() + 1)
            l_h = F.l1_loss(o[:, 1].float()[pos], hm[pos]) if npos else lg.sum() * 0
            loss = l_b + l_d + 2 * l_h
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += [l_b.item(), l_d.item(), l_h.item()]
            if step % 500 == 0 or step == steps:
                n_ = 500 if step % 500 == 0 else (step % 500)
                print(f"step {step} bce={tl[0]/n_:.4f} dice={tl[1]/n_:.4f} h={tl[2]/n_:.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
                tl[:] = 0
            if step % eval_every == 0 or step == steps:
                s_p, s_r, s_f = evaluate(net, val_s, dev)
                r_p, r_r, r_f = evaluate(net, val_r, dev) if val_r else (0.0, 0.0, 0.0)
                print(f"  val syn: P={s_p:.3f} R={s_r:.3f} F={s_f:.3f} | real: P={r_p:.3f} R={r_r:.3f} F={r_f:.3f}", flush=True)
                torch.save(net.state_dict(), os.path.join(out_dir, "det.pt"))
            if step >= steps:
                break

    if anchor_steps > 0:
        torch.save(net.state_dict(), os.path.join(out_dir, "det_stage1.pt"))
        _export_det(net, os.path.join(out_dir, "det_stage1.onnx"))
        tea = DetNet(width).to(dev).eval()
        tea.load_state_dict(copy.deepcopy(net.state_dict()))
        for p in tea.parameters():
            p.requires_grad_(False)
        for mod in net.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        dl_a = torch.utils.data.DataLoader(
            CleanAnchorStream(13, data_root, prep_pkl, real_frac=real_frac, tr_keys=tr_keys),
            batch_size=bs,
            num_workers=workers,
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
        )
        opt_a = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
        sched_a = torch.optim.lr_scheduler.OneCycleLR(opt_a, 3e-4, total_steps=max(anchor_steps, 4), pct_start=max(0.05, 2.0 / max(anchor_steps, 4)))
        scaler_a = torch.amp.GradScaler(enabled=(dev == "cuda"))
        t0 = time.time()
        tl = np.zeros(3)
        eval_a = min(2000, max(200, anchor_steps // 2))
        print(f"d4_clean Stage-2 Noise-Anchor Consistency: steps={anchor_steps} lr=3e-4", flush=True)
        for step, (x1, x0) in enumerate(dl_a, 1):
            x1, x0 = x1.to(dev, non_blocking=True), x0.to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                to = tea(x0)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                oo = net(torch.cat([x1, x0]))
            o, o0 = oo[:len(x1)], oo[len(x1):]
            pt, ht = to[:, 0].float().sigmoid(), to[:, 1].float()
            l_b, l_d, l_h, _, _ = _anchor_parts(o, pt, ht)
            a_b, a_d, a_h, _, _ = _anchor_parts(o0, pt, ht)
            loss = l_b + l_d + 2 * l_h + (a_b + a_d + 2 * a_h)
            opt_a.zero_grad(set_to_none=True)
            scaler_a.scale(loss).backward()
            scaler_a.unscale_(opt_a)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler_a.step(opt_a)
            scaler_a.update()
            sched_a.step()
            tl += [l_b.item(), l_d.item(), (a_b + a_d).item()]
            if step % 500 == 0 or step == anchor_steps:
                n_ = 500 if step % 500 == 0 else (step % 500)
                print(f"anchor step {step} bce={tl[0]/n_:.4f} dice={tl[1]/n_:.4f} anc={tl[2]/n_:.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
                tl[:] = 0
            if step % eval_a == 0 or step == anchor_steps:
                _, _, r_f = evaluate(net, val_r or val_s, dev)
                n_p, n_r, n_f = evaluate(net, val_n, dev)
                print(f"  anchor val clean F={r_f:.3f} | noisy P={n_p:.3f} R={n_r:.3f} F={n_f:.3f}", flush=True)
                torch.save(net.state_dict(), os.path.join(out_dir, "det.pt"))
            if step >= anchor_steps:
                break

    onnx_path = _export_det(net, os.path.join(out_dir, "det.onnx"))
    print("DET_CLEAN_DONE", onnx_path, flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--steps", type=int, default=35000)
    ap.add_argument("--anchor-steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--real-frac", type=float, default=0.5)
    ap.add_argument("--init-pt", default=None)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dark-p", type=float, default=0.18)
    args = ap.parse_args()
    train_det_clean(args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.width, args.workers, args.real_frac, args.init_pt, args.lr, args.dark_p, args.anchor_steps)
