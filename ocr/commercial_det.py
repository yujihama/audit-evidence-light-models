"""100% commercial-clean from-scratch Line Detector (d4_clean) trainer and ONNX exporter.

Lineage policy:
- Fonts: ONLY FONT_DIR (38 SIL OFL-1.1 / Apache-2.0 Google Fonts via free_fonts.py).
- Real data: ONLY prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc).
- Synthetic data: ONLY detsynth2.page_sample / detsynth.page_sample (with FONT_DIR open fonts,
  zero wordfreq, zero imggen/src or editj).
- From-scratch initialization (no d4/d5c_8k checkpoint inheritance).

Usage:
  python commercial_det.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 30000] [--batch 16] [--width 1.0] [--workers 8]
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


class CleanDetStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, data_root, prep_pkl, real_frac=0.5, dark_p=0.30):
        self.seed = seed
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.real_frac = real_frac
        self.dark_p = dark_p

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        teach = pickle.load(open(self.prep_pkl, "rb")) if self.prep_pkl and os.path.exists(self.prep_pkl) else {}
        CS.assert_clean_keys(teach.keys())
        keys = sorted(teach)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            if tr_keys and rng.random() < self.real_frac:
                a, Q, I = real_sample_clean(rng, teach, tr_keys, self.data_root)
            else:
                a, Q, I = D2.page_sample(rng, SZ, SZ, p_small=0.35, p_vert=0.30)
            if rng.random() < self.dark_p:
                a = _degrade_page(rng, a)
            k, ig, hm = D.rasterize(Q, I, SZ, SZ)
            yield (
                torch.from_numpy(a.astype(np.float32) / 255.0)[None],
                torch.from_numpy(k),
                torch.from_numpy(ig),
                torch.from_numpy(hm),
            )


def train_det_clean(data_root, prep_pkl, out_dir, steps=30000, bs=16, width=1.0, workers=8, real_frac=0.5, init_pt=None, lr=2e-3, dark_p=0.30):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teach = pickle.load(open(prep_pkl, "rb")) if prep_pkl and os.path.exists(prep_pkl) else {}
    CS.assert_clean_keys(teach.keys())
    keys = sorted(teach)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(777)
    val_s = [D2.page_sample(rng, SZ, SZ) for _ in range(min(80, max(16, steps)))]
    val_r = [real_sample_clean(rng, teach, val_keys, data_root, key=k, size=960, aug=False) for k in val_keys[:80]] if val_keys else []

    net = DetNet(width).to(dev)
    if init_pt:
        net.load_state_dict(torch.load(init_pt, map_location=dev))
        print(f"Initialized from {init_pt}", flush=True)
    print(f"d4_clean: params={sum(p.numel() for p in net.parameters())} real_pages={len(keys)} val_real={len(val_r)} steps={steps} dark_p={dark_p}", flush=True)
    dl = torch.utils.data.DataLoader(
        CleanDetStream(3, data_root, prep_pkl, real_frac=real_frac, dark_p=dark_p),
        batch_size=bs,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    t0 = time.time()
    tl = np.zeros(3)
    eval_every = min(4000, max(500, steps // 4))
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
    net.eval().cpu()
    onnx_path = os.path.join(out_dir, "det.onnx")
    torch.onnx.export(
        Export(net),
        torch.ones(1, 1, 640, 640),
        onnx_path,
        input_names=["image"],
        output_names=["map"],
        dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}},
        opset_version=17,
        dynamo=False,
    )
    print("DET_CLEAN_DONE", onnx_path, flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--real-frac", type=float, default=0.5)
    ap.add_argument("--init-pt", default=None)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dark-p", type=float, default=0.30)
    args = ap.parse_args()
    train_det_clean(args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.width, args.workers, args.real_frac, args.init_pt, args.lr, args.dark_p)
