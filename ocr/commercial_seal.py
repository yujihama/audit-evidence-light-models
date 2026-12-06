"""100% commercial-clean Seal Verifier (s3_clean) negative miner, trainer, and ONNX exporter.

Lineage policy:
- Fonts: ONLY FONT_DIR (38 SIL OFL-1.1 / Apache-2.0 Google Fonts via free_fonts.py).
- Real negatives: ONLY permissive pools (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc):
  Safe (virtually zero-seal) pools: u_cord, u_cuad, u_dln, u_sroie, u_kat
  Filtered pools (filtered using ONLY stage-1 clean synthetic+safe-pool s3 model, never s3d/s3f):
    u_invjp, u_pol, u_tern, u_nwpo, u_ptinv
- ZERO u_ir, u_rvl, u_jdoc, wordfreq, Windows fonts, or tainted models.

Usage:
  python commercial_seal.py mine-safe DATA_ROOT OUT_SAFE.npy
  python commercial_seal.py train OUT_DIR NEG.npy [STEPS=14000] [BATCH=128]
  python commercial_seal.py mine-all DATA_ROOT STAGE1_ONNX OUT_ALL.npy
  python commercial_seal.py pipeline DATA_ROOT WORK_DIR OUT_MODEL_DIR [--smoke]
"""
import argparse
import glob
import os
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
import sealsynth as Z
from seal_pipe import SealPipe
from checks import SealChecker

SAFE_POOLS = [("u_cord", 600), ("u_cuad", 295), ("u_dln", 1500), ("u_sroie", 600), ("u_kat", 120)]
FILTER_POOLS = [("u_invjp", 200), ("u_pol", 250), ("u_tern", 400), ("u_nwpo", 60), ("u_ptinv", 120)]


def verify_pools_clean(pools):
    for p in pools:
        if p in CS.FORBIDDEN_POOLS or p not in CS.ALLOWED_POOLS:
            raise RuntimeError(f"Forbidden or unapproved pool for s3_clean: {p!r}")


def mine_safe_negatives(data_root, out_npy, max_per_pool=None):
    """Mine hard false-positive crops from safe permissive pools (zero seals, no s3d needed)."""
    CS.verify_clean_lineage()
    verify_pools_clean([p for p, _ in SAFE_POOLS])
    pipes = [SealPipe(os.path.join(HERE, "models", "s1v4", "s1.onnx"), os.path.join(HERE, "models", "s1v4", "s2.onnx"), keep=0, long_side=L) for L in (1100, 1320)]
    out = []
    for name, n in SAFE_POOLS:
        limit = min(n, max_per_pool) if max_per_pool else n
        files = sorted(glob.glob(os.path.join(data_root, name, "*.jpg")))[:limit]
        k0 = len(out)
        for f in files:
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            for p in pipes:
                for o in p(im):
                    out.append(cv2.cvtColor(cv2.resize(o["crop"], (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        print(f"  [safe] {name}: {len(files)} pages -> {len(out) - k0} crops", flush=True)
    a = np.stack(out)
    a = a[np.random.default_rng(0).permutation(len(a))]
    os.makedirs(os.path.dirname(os.path.abspath(out_npy)), exist_ok=True)
    np.save(out_npy, a)
    print("MINE_SAFE_DONE", a.shape, flush=True)
    return out_npy


def mine_all_negatives(data_root, stage1_onnx, out_npy, max_per_pool=None):
    """Mine negatives from all 10 permissive pools using clean stage-1 s3 model to filter real seals."""
    CS.verify_clean_lineage()
    all_pools = [(n, k, True) for n, k in SAFE_POOLS] + [(n, k, False) for n, k in FILTER_POOLS]
    verify_pools_clean([p for p, _, _ in all_pools])
    pipes = [SealPipe(os.path.join(HERE, "models", "s1v4", "s1.onnx"), os.path.join(HERE, "models", "s1v4", "s2.onnx"), keep=0, long_side=L) for L in (1100, 1320)]
    chk = SealChecker(stage1_onnx)
    out = []
    for name, n, safe in all_pools:
        limit = min(n, max_per_pool) if max_per_pool else n
        files = sorted(glob.glob(os.path.join(data_root, name, "*.jpg")))[:limit]
        k0 = len(out)
        drop = 0
        for f in files:
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            for p in pipes:
                items = p(im)
                if not items:
                    continue
                if not safe:
                    items = chk(items)
                for o in items:
                    if not safe and o["p_seal"] >= 0.25:
                        drop += 1
                        continue
                    out.append(cv2.cvtColor(cv2.resize(o["crop"], (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        print(f"  [all] {name}: {len(files)} pages -> {len(out) - k0} crops (filtered {drop})", flush=True)
    a = np.stack(out)
    a = a[np.random.default_rng(1).permutation(len(a))]
    os.makedirs(os.path.dirname(os.path.abspath(out_npy)), exist_ok=True)
    np.save(out_npy, a)
    print("MINE_ALL_DONE", a.shape, flush=True)
    return out_npy


def ds(i, o, s=1):
    return nn.Sequential(
        nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False),
        nn.BatchNorm2d(i),
        nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class SealCheck(nn.Module):
    def __init__(self, w=2):
        super().__init__()
        c = lambda n: n * w
        deep = [ds(c(128), c(128)), ds(c(128), c(128))] if w > 1 else []
        self.f = nn.Sequential(
            nn.Conv2d(3, c(16), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32), 2),
            ds(c(32), c(48)),
            ds(c(48), c(64), 2),
            ds(c(64), c(64)),
            ds(c(64), c(96), 2),
            ds(c(96), c(96)),
            ds(c(96), c(128), 2),
            *deep,
        )
        self.out = nn.Linear(c(128), 1)

    def forward(self, x):
        return self.out(self.f(x).mean((2, 3)))[:, 0]


class Sig(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).sigmoid()


def to_gray(rng, a):
    g = a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    k = rng.random()
    if k < 0.28:
        g = cv2.GaussianBlur(np.where(g > rng.uniform(105, 195), 255.0, 0.0).astype(np.float32), (0, 0), rng.uniform(0.3, 0.8))
    elif k < 0.50:
        g = g * rng.uniform(0.55, 0.9) + rng.normal(0, rng.uniform(1, 6), g.shape)
    elif k < 0.65:
        g = 255 - (255 - g) * rng.uniform(0.42, 0.82)
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


def _make_clean():
    import inspect
    src = inspect.getsource(Z.render_seal)
    i = src.index("    # かすれ・むら")
    j = src.index("    return a, (r > 0.5), ink_color(rng)")
    src = src[:i] + "    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.7)) * rng.uniform(0.8, 1.0)\n" + src[j:]
    ns = dict(vars(Z))
    exec(src.replace("def render_seal(", "def render_clean("), ns)
    return ns["render_clean"]


render_clean = _make_clean()


def speckle(rng, S):
    g = np.full((S, S), rng.uniform(205, 250), np.float32)
    for _ in range(int(rng.choice([0, 0, 1, 1, 2, 3]))):
        v = float(rng.uniform(0, 90))
        k = int(rng.integers(0, S))
        w = int(rng.integers(1, 4))
        if rng.random() < 0.6:
            g[k:k + w, int(rng.integers(0, S // 2)):] = v
        else:
            g[:, k:k + w] = v
    if rng.random() < 0.35:
        a = Z._text_alpha(rng, CS.rand_line_clean(rng, int(rng.integers(2, 8))), rng.uniform(10, 34))
        x, y = int(rng.integers(-20, S - 20)), int(rng.integers(0, S - 10))
        h, w = a.shape
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, S), min(y + h, S)
        if xa < xb and ya < yb:
            g[ya:yb, xa:xb] *= 1 - a[ya - y:yb - y, xa - x:xb - x]
    for _ in range(int(rng.integers(5, 70))):
        cv2.circle(g, (int(rng.integers(0, S)), int(rng.integers(0, S))), int(rng.choice([0, 0, 1, 1, 2, 3])), float(rng.uniform(40, 215)), -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.6)) + rng.normal(0, rng.uniform(0.5, 4), g.shape)
    if rng.random() < 0.25:
        g = np.where(g > rng.uniform(140, 200), 255.0, 0.0)
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


class CleanSealStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, neg_path, res=160, paste=0.5, rot=0.35, clean_p=0.3, speck=0.15, gray_p=0.58):
        self.seed = seed
        self.neg_path = neg_path
        self.res = res
        self.paste = paste
        self.rot = rot
        self.clean_p = clean_p
        self.speck = speck
        self.gray_p = gray_p

    def __iter__(self):
        CS.verify_clean_lineage()
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        neg = np.load(self.neg_path, mmap_mode="r")
        n = len(neg) - max(1, len(neg) // 10)
        res = self.res
        while True:
            real = rng.random() < 0.7
            if real:
                a = speckle(rng, res) if rng.random() < self.speck else np.array(neg[int(rng.integers(n))])
                if a.shape[0] != res or a.shape[1] != res:
                    a = cv2.resize(a, (res, res), interpolation=cv2.INTER_AREA)
                y = 0.0
                if rng.random() < self.rot:
                    a = np.ascontiguousarray(np.rot90(a, int(rng.integers(1, 4))))
                if rng.random() < 0.5:
                    a = a[:, ::-1]
                if rng.random() < 0.5:
                    s = rng.uniform(0.78, 1.0)
                    k = int(res * s)
                    x0, y0 = int(rng.integers(0, res + 1 - k)), int(rng.integers(0, res + 1 - k))
                    a = cv2.resize(np.ascontiguousarray(a[y0:y0 + k, x0:x0 + k]), (res, res), interpolation=cv2.INTER_LINEAR)
                if rng.random() < self.paste:
                    sd = int(rng.uniform(140, 320))
                    page = cv2.resize(np.ascontiguousarray(a), (sd, sd), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    cl = rng.random() < self.clean_p
                    im, _, col = (render_clean if cl else Z.render_seal)(rng, scale=rng.uniform(0.75, 1.25))
                    if cl and rng.random() < 0.35:
                        col = (float(rng.uniform(5, 65)),) * 3
                    if rng.random() < 0.35:
                        im = im * rng.uniform(0.28, 0.65)
                    if rng.random() < 0.3:
                        tint = np.array([[255, 250, 232], [252, 236, 236], [222, 214, 196]][int(rng.integers(0, 3))], np.float32) / 255.0
                        page = page * tint * rng.uniform(0.75, 1.0)
                    x = (sd - im.shape[1]) // 2 + int(rng.uniform(-0.2, 0.2) * sd)
                    y_ = (sd - im.shape[0]) // 2 + int(rng.uniform(-0.2, 0.2) * sd)
                    Z.stamp(page, im, col, x, y_)
                    xa, ya, xb, yb = max(x, 0), max(y_, 0), min(x + im.shape[1], sd), min(y_ + im.shape[0], sd)
                    vis = float(im[ya - y_:yb - y_, xa - x:xb - x].sum()) / max(float(im.sum()), 1e-6) if xa < xb and ya < yb else 0.0
                    if vis < 0.5:
                        continue
                    a = cv2.resize(np.clip(page, 0, 255).astype(np.uint8), (res, res), interpolation=cv2.INTER_AREA)
                    y = 1.0
            else:
                a, t = Z.crop_sample(rng, res)
                m = float((t > 0.3).mean())
                y = 1.0 if m >= 0.012 else 0.0 if m < 0.002 else -1.0
            if y < 0:
                continue
            if real and rng.random() < self.gray_p:
                a = to_gray(rng, a)
            yield torch.from_numpy(np.ascontiguousarray(a).astype(np.float32).transpose(2, 0, 1) / 255.0), torch.tensor(y)


def train_s3(out_dir, neg_npy, steps=14000, bs=128, width=3, res=160, workers=10, lr=3e-3, replay=2):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    neg = np.load(neg_npy, mmap_mode="r")
    nv = max(1, len(neg) // 10)
    rng = np.random.default_rng(99)
    vs = [Z.crop_sample(rng, res) for _ in range(1200)]
    vs = [(a, float((t > 0.3).mean())) for a, t in vs]
    val_neg_imgs = [cv2.resize(np.array(neg[len(neg) - nv + i]), (res, res), interpolation=cv2.INTER_AREA) for i in range(nv)]
    vx = torch.from_numpy(
        np.stack([a for a, m in vs if m >= 0.012 or m < 0.002] + val_neg_imgs).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    )
    vy = np.array([1 if m >= 0.012 else 0 for a, m in vs if m >= 0.012 or m < 0.002] + [0] * nv)
    vr = np.array([0] * (len(vy) - nv) + [1] * nv)
    net = SealCheck(width).to(dev)
    print(f"s3_clean: params={sum(p.numel() for p in net.parameters())} width={width} res={res} neg={len(neg)} val_pos={int(vy.sum())} val_neg_real={nv} replay={replay}", flush=True)
    dl = torch.utils.data.DataLoader(
        CleanSealStream(5, neg_npy, res=res),
        batch_size=bs,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    it = iter(dl)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    t0 = time.time()
    tl = 0.0
    pool = []
    rngp = np.random.default_rng(9)
    for step in range(1, steps + 1):
        if step % replay == 1 or replay <= 1 or not pool:
            x, y = next(it)
            pool.append((x, y))
            pool[:] = pool[-48:]
        else:
            x, y = pool[int(rngp.integers(len(pool)))]
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            lg = net(x)
        loss = F.binary_cross_entropy_with_logits(lg.float(), y)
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
        if step % 3000 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                p = torch.cat([net(vx[i:i + 256].to(dev)).sigmoid().cpu() for i in range(0, len(vx), 256)]).numpy()
            net.train()
            print(
                "  val(th=0.5): syn_pos=%.4f | syn_neg=%.4f | real_neg=%.4f"
                % ((p[vy == 1] >= 0.5).mean(), (p[(vy == 0) & (vr == 0)] < 0.5).mean(), (p[vr == 1] < 0.5).mean()),
                flush=True,
            )
            torch.save(net.state_dict(), os.path.join(out_dir, "s3.pt"))
        if step >= steps:
            break
    net.eval().cpu()
    onnx_path = os.path.join(out_dir, "s3.onnx")
    torch.onnx.export(
        Sig(net),
        torch.ones(1, 3, res, res),
        onnx_path,
        input_names=["image"],
        output_names=["p"],
        dynamic_axes={"image": {0: "b"}, "p": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    print("S3_CLEAN_DONE", onnx_path, flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("mine-safe")
    p1.add_argument("data_root")
    p1.add_argument("out_npy")
    p1.add_argument("--max-per-pool", type=int, default=None)

    p2 = sub.add_parser("mine-all")
    p2.add_argument("data_root")
    p2.add_argument("stage1_onnx")
    p2.add_argument("out_npy")
    p2.add_argument("--max-per-pool", type=int, default=None)

    p3 = sub.add_parser("train")
    p3.add_argument("out_dir")
    p3.add_argument("neg_npy")
    p3.add_argument("--steps", type=int, default=14000)
    p3.add_argument("--batch", type=int, default=128)
    p3.add_argument("--width", type=int, default=3)
    p3.add_argument("--res", type=int, default=160)
    p3.add_argument("--workers", type=int, default=10)

    p4 = sub.add_parser("pipeline")
    p4.add_argument("data_root")
    p4.add_argument("work_dir")
    p4.add_argument("out_dir")
    p4.add_argument("--smoke", action="store_true")
    p4.add_argument("--width", type=int, default=3)
    p4.add_argument("--res", type=int, default=160)

    args = ap.parse_args()
    if args.cmd == "mine-safe":
        mine_safe_negatives(args.data_root, args.out_npy, args.max_per_pool)
    elif args.cmd == "mine-all":
        mine_all_negatives(args.data_root, args.stage1_onnx, args.out_npy, args.max_per_pool)
    elif args.cmd == "train":
        train_s3(args.out_dir, args.neg_npy, args.steps, args.batch, args.width, args.res, args.workers)
    elif args.cmd == "pipeline":
        os.makedirs(args.work_dir, exist_ok=True)
        safe_npy = os.path.join(args.work_dir, "seal_neg_safe.npy")
        all_npy = os.path.join(args.work_dir, "seal_neg_clean.npy")
        st1_dir = os.path.join(args.work_dir, "s3_stage1")
        if args.smoke:
            mine_safe_negatives(args.data_root, safe_npy, max_per_pool=15)
            st1_onnx = train_s3(st1_dir, safe_npy, steps=100, bs=32, width=1, res=128, workers=2)
            mine_all_negatives(args.data_root, st1_onnx, all_npy, max_per_pool=15)
            train_s3(args.out_dir, all_npy, steps=100, bs=32, width=args.width, res=args.res, workers=2)
        else:
            if not os.path.exists(safe_npy):
                mine_safe_negatives(args.data_root, safe_npy)
            st1_onnx = os.path.join(st1_dir, "s3.onnx")
            if not os.path.exists(st1_onnx):
                train_s3(st1_dir, safe_npy, steps=5000, bs=128, width=1, res=128, workers=10)
            if not os.path.exists(all_npy):
                mine_all_negatives(args.data_root, st1_onnx, all_npy)
            train_s3(args.out_dir, all_npy, steps=16000, bs=128, width=args.width, res=args.res, workers=10)
