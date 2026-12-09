"""100% commercial-clean & rule-free calibrated Router/Verifier (v4_clean).

Fixes 7-26's v3 mismatch where build_ver.py and train_ver.py assumed fix_o0 and fix_kana.
Here, labels (y=1 iff main reader matches ground truth WITHOUT any post-processing rules)
and second-reader agreement features (ex) use purely rule-free normalization (_wn).

Lineage policy:
- Fonts: ONLY FONT_DIR (38 SIL OFL-1.1 / Apache-2.0 fonts via free_fonts.py) + OTHER_FONT_DIR.
- Real data: ONLY prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc).
- Synthetic & hard-degraded data: ONLY commercial_synth.py, commercial_check.py, noisesynth.py,
  sealsynth.py (ZERO wordfreq, ZERO imggen/src or editj).

Usage:
  python commercial_ver.py build MAIN.onnx SECOND.onnx PREP_CLEAN_PKL DATA_ROOT OUT_PREFIX N [--workers 8]
  python commercial_ver.py train OUT_PREFIX MAIN.onnx SECOND.onnx OUT_DIR [--epochs 8] [--batch 128]
  python commercial_ver.py eval DET.onnx CHECK.onnx MAIN.onnx SECOND.onnx VER_ONNX [--part dev|test]
"""
import argparse
import glob
import os
import pickle
import sys
import time
import unicodedata
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
from rapidfuzz import fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import commercial_check as CC
import noisesynth as NS
import sealsynth as Z
from ocr_pipe import LineDet, LineReader, crop, order
from checks import LineChecker

S = CS.S
_DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-")
_DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})


def norm_norule(s):
    """Rule-free normalization matching checks._wn and wordeval.norm (no fix_o0, no fix_kana)."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).translate(_DASH).replace("\\", "¥")
        if not c.isspace()
    ).upper()


def hard_synth_line(rng):
    """Generate a commercial-clean hard/degraded synthetic line (blur, motion, fax, dark, faint, jpg, stamp, lowres)."""
    text = CS.rand_line_clean(rng, p_code=0.45)
    a, lab = CS.line_sample_clean(rng, max_w=512, text=text, p_lowres=0.0)
    if lab == S.OTHER or not lab:
        return None, None
    kind = rng.random()
    f = a.astype(np.float32)
    h, w = f.shape
    if kind < 0.16:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.9, 1.8))
    elif kind < 0.26:
        klen = int(rng.choice([3, 5, 7]))
        ker = np.zeros((klen, klen), np.float32)
        if rng.random() < 0.5:
            ker[klen // 2, :] = 1.0 / klen
        else:
            ker[:, klen // 2] = 1.0 / klen
        f = cv2.filter2D(f, -1, ker)
    elif kind < 0.44:
        h2 = int(rng.integers(8, 16))
        w2 = max(8, int(round(w * h2 / 32)))
        f = cv2.resize(cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA), (w, 32), interpolation=cv2.INTER_LINEAR)
    elif kind < 0.62:
        bg = rng.uniform(60, 145)
        ink = rng.uniform(0, max(10.0, bg - 35.0))
        if rng.random() < 0.35:
            # Faint light-ink scan
            bg = float(np.percentile(f, 90))
            f = bg - (bg - f) * rng.uniform(0.14, 0.52)
        else:
            f = ink + (f / 255.0) * (bg - ink) + rng.normal(0, rng.uniform(3, 10), f.shape)
    elif kind < 0.80:
        ch, cw = max(256, h * 4), max(256, w)
        canvas = np.full((ch, cw), float(np.percentile(f, 90)), np.float32)
        y0 = (ch - h) // 2
        canvas[y0:y0 + h, :w] = f
        for op_name in rng.choice(["specks", "grain", "texture", "streaks", "halftone", "crumple", "copyfx", "wet", "fade", "shadow", "blots", "stain"], size=int(rng.integers(1, 3)), replace=False):
            canvas = NS.OPS[str(op_name)](rng, np.clip(canvas, 0, 255).astype(np.float32))
        f = canvas[y0:y0 + h, :w]
    elif kind < 0.90:
        q = int(rng.integers(15, 38))
        enc = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1]
        f = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    else:
        im, _, _ = Z.render_seal(rng, scale=rng.uniform(0.4, 0.8))
        sh, sw = im.shape
        x = int(rng.integers(-sw // 3, max(1, w - sw // 2)))
        y = int(rng.integers(-sh // 3, max(1, 32 - sh // 2)))
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + sw, w), min(y + 32, 32)
        if xa < xb and ya < yb:
            al = im[ya - y:yb - y, xa - x:xb - x] * rng.uniform(0.35, 0.75)
            f[ya:yb, xa:xb] = f[ya:yb, xa:xb] * (1.0 - al * 0.7)
    return np.clip(f, 0, 255).astype(np.uint8), lab


class BuildStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, prep_pkl, data_root, charset_set):
        self.seed = seed
        self.prep_pkl = prep_pkl
        self.data_root = data_root
        self.charset_set = charset_set

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        teach, keys = CC.load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        buf = []
        while True:
            k = rng.random()
            if k < 0.34:
                a, t = CS.line_sample_clean(rng, max_w=512)
                src = 0
            elif k < 0.50:
                a, t = hard_synth_line(rng)
                if a is None:
                    continue
                src = 5
            elif k < 0.62:
                a, t = CC.hand_line_clean(rng)
                src = 1
            elif k < 0.67 and CC.OTHER_FONTS:
                a, t = CC.other_line_clean(rng)
                t = None
                src = 2
            elif k < 0.74 or not tr_keys:
                a = CC.neg_synth_clean(rng) if (rng.random() < 0.65 or not tr_keys) else CC.neg_real(rng, teach, tr_keys, self.data_root)
                t = None
                src = 3
            else:
                a, t = CC.pos_real(rng, buf, teach, tr_keys, self.data_root)
                src = 4
            if a.shape[0] != 32:
                a = CC.fit32(a)
            if t is not None:
                nt = norm_norule(t)
                if not nt or any(c not in self.charset_set or c == S.OTHER for c in nt):
                    continue
                t = nt
            yield a[:, :512], t, src


def _collate_raw(b):
    return b


class _CUDATeacherReader:
    """Fast GPU batched equivalent of LineReader.run for line_body.onnx + line_head.npz."""
    def __init__(self, body_onnx, cpu_fallback):
        import onnx
        import distill_net as DN
        self.cpu = cpu_fallback
        self.chars = cpu_fallback.chars
        m = onnx.load(body_onnx)
        md = {p.key: p.value for p in m.metadata_props}
        head_rel = md.get("head", "line_head.npz")
        hpath = head_rel if os.path.isabs(head_rel) else os.path.join(os.path.dirname(os.path.abspath(body_onnx)), head_rel)
        h = np.load(hpath)
        self.tau = float(md.get("tau", h["tau"]))
        self.tea = DN.Teacher(body_onnx).to("cuda").eval()
        self.W = torch.from_numpy(np.ascontiguousarray(h["W"].T)).to("cuda")
        self.b = torch.from_numpy(np.ascontiguousarray(h["b"])).to("cuda")

    @torch.no_grad()
    def run(self, crops):
        n_crops = len(crops)
        if not n_crops:
            return [], np.zeros(0), []
        widths = [c.shape[1] for c in crops]
        w_max = (max(widths) + 8 + 15) // 16 * 16
        x = np.ones((n_crops, 1, 32, w_max), np.float32)
        inv = np.float32(1.0 / 255.0)
        for k, c in enumerate(crops):
            np.multiply(c, inv, out=x[k, 0, :, :widths[k]], casting="unsafe")
        xt = torch.from_numpy(x).to("cuda")
        f, zb = self.tea.body(xt)
        T = zb.shape[1]
        m = zb > self.tau
        ns = [min(T, (widths[k] * T + w_max - 1) // w_max + 1) for k in range(n_crops)]
        for k, n_ in enumerate(ns):
            m[k, n_:] = False
        lg = torch.zeros((n_crops, T), dtype=torch.int64, device="cuda")
        pm = torch.ones((n_crops, T), dtype=torch.float32, device="cuda")
        if m.any():
            z = f.permute(0, 2, 1)[m] @ self.W + self.b
            pr = z.softmax(-1)
            mx, j = pr.max(-1)
            lg[m] = j
            pm[m] = mx
        lg_np = lg.cpu().numpy()
        pm_np = pm.cpu().numpy()
        out = [""] * n_crops
        conf = np.zeros(n_crops)
        raw_ = [None] * n_crops
        for k, n_ in enumerate(ns):
            row = lg_np[k][:n_]
            nb = row > 0
            first = nb.copy()
            first[1:] &= row[1:] != row[:-1]
            out[k] = "".join(self.chars[c - 1] for c in row[first])
            raw_[k] = (row, pm_np[k][:n_])
            conf[k] = float(pm_np[k][:n_][nb].mean()) if nb.any() else 0.0
        return out, conf, raw_


def _make_ver_reader(onnx_path):
    cpu = LineReader(onnx_path, threads=max(2, min(4, os.cpu_count() or 2)), fix=False)
    if torch.cuda.is_available() and cpu.head is not None and onnx_path.endswith("line_body.onnx"):
        try:
            gpu = _CUDATeacherReader(onnx_path, cpu)
            return gpu
        except Exception as e:
            print(f"ver build CUDA reader fallback to CPU ({e})", flush=True)
    return cpu


def build_ver_data(main_onnx, second_onnx, prep_pkl, data_root, out_prefix, n_target, workers=8, seed=1):
    CS.verify_clean_lineage()
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    r1 = _make_ver_reader(main_onnx)
    r2 = _make_ver_reader(second_onnx)
    chars1 = r1.chars
    charset_set = set(chars1)
    dl = torch.utils.data.DataLoader(
        BuildStream(seed, prep_pkl, data_root, charset_set),
        batch_size=64,
        num_workers=workers,
        collate_fn=_collate_raw,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    rows = []
    shard = 0
    n = 0
    stat = np.zeros((6, 2))
    for b in dl:
        crops = [x[0] for x in b]
        t1_list, _, raw1 = r1.run(crops)
        t2_list, _, raw2 = r2.run(crops)
        for i, (a, gt, src) in enumerate(b):
            pred1 = norm_norule(t1_list[i])
            if gt is None and not pred1:
                continue
            y = int(gt is not None and pred1 == gt)
            idx1, cf1 = raw1[i]
            idx2, cf2 = raw2[i]
            rows.append((
                a,
                idx1.astype(np.int16),
                np.round(cf1 * 255).astype(np.uint8),
                y,
                src,
                idx2.astype(np.int16),
                np.round(cf2 * 255).astype(np.uint8),
            ))
            stat[src] += [1, y]
            n += 1
        if len(rows) >= 20000 or n >= n_target:
            out_file = f"{out_prefix}.{shard}.pkl"
            with open(out_file, "wb") as fp:
                pickle.dump(rows, fp)
            shard += 1
            rows = []
            print(
                f"built {n}/{n_target} | by_src (count, acc):",
                [(int(a_), round(b_ / max(a_, 1), 3)) for a_, b_ in stat],
                flush=True,
            )
        if n >= n_target:
            break
    print("VER_BUILD_CLEAN_DONE", flush=True)


def cb(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def c1(i, o, k=5, d=1):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=d * (k // 2), dilation=d, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True))


class VerNet(nn.Module):
    def __init__(self, nc, mode="full", two=True):
        super().__init__()
        self.mode = mode
        self.two = two
        self.cnn = nn.Sequential(
            cb(1, 24, 3, 2),
            cb(24, 48, 3, (2, 1)),
            cb(48, 64, 3, (2, 1)),
            cb(64, 96, 3, (2, 1)),
            nn.Conv2d(96, 96, (2, 1), bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.emb = nn.Embedding(nc + 1, 48)
        d = (96 if mode != "tok" else 0) + (48 + 2 if mode != "img" else 0) + (48 + 3 if two else 0)
        self.seq = nn.Sequential(c1(d, 128), c1(128, 128, 5, 2), c1(128, 128, 5, 4), c1(128, 128))
        self.step = nn.Conv1d(128, 1, 1)
        self.head = nn.Sequential(nn.Linear(128 * 2 + 3 + (2 if two else 0), 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, x, idx, conf, mask, idx2=None, conf2=None, ex=None):
        f = []
        if self.mode != "tok":
            f.append(self.cnn(x).squeeze(2))
        if self.mode != "img":
            f += [self.emb(idx).transpose(1, 2), conf[:, None], (idx > 0).float()[:, None]]
        if self.two:
            f += [self.emb(idx2).transpose(1, 2), conf2[:, None], (idx2 > 0).float()[:, None], (idx2 == idx).float()[:, None]]
        h = self.seq(torch.cat(f, 1) * mask[:, None])
        m = mask[:, None]
        n = m.sum(2).clamp(min=1)
        mean = (h * m).sum(2) / n
        mx = (h - (1 - m) * 1e4).max(2)[0]
        s = self.step(h).squeeze(1)
        smin = (s + (1 - mask) * 1e4).min(1)[0]
        nb = (idx > 0).float() * mask
        cm = (conf * nb).sum(1) / nb.sum(1).clamp(min=1)
        cmin = (conf + (1 - nb) * 9).min(1)[0].clamp(max=1)
        return self.head(torch.cat([mean, mx, smin[:, None], cm[:, None], cmin[:, None]] + ([ex] if self.two else []), 1)).squeeze(1)


class TwoNoRule:
    """Rule-free second-reader mapping and agreement computation (zero fix_o0 / fix_kana)."""
    def __init__(self, chars, chars2):
        self.chars = chars
        self.chars2 = chars2
        pos = {c: i + 1 for i, c in enumerate(chars)}
        self.map = np.array([0] + [pos.get(c, len(chars) + 1) for c in chars2], np.int16)

    def text(self, idx, chars):
        t = []
        p = 0
        for c in idx:
            if c != p and c:
                t.append(chars[c - 1])
            p = c
        return norm_norule("".join(t))

    def __call__(self, idx, idx2, cf2):
        a = self.text(idx, self.chars)
        b = self.text(idx2, self.chars2)
        return self.map[idx2], cf2, float(a == b), fuzz.ratio(a, b) / 100.0 if (a or b) else 1.0


def collate_ver(rows):
    W = (max(r[0].shape[1] for r in rows) + 15) // 16 * 16
    T = W // 2
    B = len(rows)
    x = np.ones((B, 1, 32, W), np.float32)
    idx = np.zeros((B, T), np.int64)
    cf = np.zeros((B, T), np.float32)
    mk = np.zeros((B, T), np.float32)
    i2 = np.zeros((B, T), np.int64)
    c2 = np.zeros((B, T), np.float32)
    for i, r in enumerate(rows):
        a = r[0]
        n = min(T, len(r[1]))
        x[i, 0, :, :a.shape[1]] = a.astype(np.float32) / 255.0
        idx[i, :n] = r[1][:n]
        cf[i, :n] = r[2][:n].astype(np.float32) / 255.0
        mk[i, :n] = 1
        a2 = np.repeat(r[5], 2)[:T]
        i2[i, :len(a2)] = a2
        c2[i, :len(a2)] = np.repeat(r[6], 2)[:T].astype(np.float32) / 255.0
    return (
        torch.from_numpy(x),
        torch.from_numpy(idx),
        torch.from_numpy(cf),
        torch.from_numpy(mk),
        torch.tensor([r[3] for r in rows], dtype=torch.float32),
        torch.tensor([r[4] for r in rows]),
        torch.from_numpy(i2),
        torch.from_numpy(c2),
        torch.tensor([[r[7], r[8]] for r in rows], dtype=torch.float32),
    )


def batches(rows, bs, rng):
    o = rng.permutation(len(rows)) if rng is not None else np.arange(len(rows))
    out = []
    for s in range(0, len(o), bs * 40):
        c = sorted(o[s:s + bs * 40], key=lambda i: rows[i][0].shape[1])
        out += [c[k:k + bs] for k in range(0, len(c), bs)]
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def auc(y, s):
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    p = y.sum()
    n = len(y) - p
    return float((r[y > 0].sum() - p * (p + 1) / 2) / max(p * n, 1))


def catch(y, s, rate):
    k = int(len(s) * rate)
    o = np.argsort(s, kind="stable")
    f = np.zeros(len(s), bool)
    f[o[:k]] = True
    e = y == 0
    return float((f & e).sum() / max(e.sum(), 1)), float(e[~f].mean()) if (~f).any() else 0.0


@torch.no_grad()
def predict(net, rows, dev, bs=256):
    net.eval()
    out = np.zeros(len(rows), np.float32)
    for b in batches(rows, bs, None):
        t = collate_ver([rows[i] for i in b])
        out[b] = torch.sigmoid(net(*[v.to(dev) for v in t[:4] + t[6:]])).float().cpu().numpy()
    return out


class Wrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, idx, conf, mask, idx2, conf2, ex):
        return torch.sigmoid(self.net(image, idx, conf, mask, idx2, conf2, ex))


def train_ver_clean(data_prefix, main_onnx, second_onnx, out_dir, epochs=8, bs=128):
    os.makedirs(out_dir, exist_ok=True)
    c_main = open(os.path.join(os.path.dirname(os.path.abspath(main_onnx)), "chars.txt"), encoding="utf-8").read().rstrip("\n")
    c_sec = open(os.path.join(os.path.dirname(os.path.abspath(second_onnx)), "chars.txt"), encoding="utf-8").read().rstrip("\n")
    tw = TwoNoRule(c_main, c_sec)
    nc = len(c_main) + 1
    fs = sorted(glob.glob(data_prefix + ".*.pkl"), key=lambda f: int(f.split(".")[-2]))
    rows = []
    for f in fs:
        for r in pickle.load(open(f, "rb")):
            a, i1, cf1, y, src, i2, cf2 = r
            rows.append((a, i1, cf1, y, src) + tw(i1, i2, cf2))
    nv = min(20000, max(50, len(rows) // 10), max(1, len(rows) // 3))
    va = rows[-nv:]
    tr = rows[:-nv]
    print(f"v4_clean: nc={nc} train={len(tr)} val={len(va)} acc_mean={np.mean([r[3] for r in tr]):.3f}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = VerNet(nc, "full", True).to(dev)
    steps = max(50, epochs * max(1, len(tr) // bs))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 10, pct_start=0.1 if steps < 200 else 0.05)
    rng = np.random.default_rng(1)
    yv = np.array([r[3] for r in va], np.float32)
    sv = np.array([r[4] for r in va])
    cmin = np.array([(r[2][r[1] > 0].min() / 255.0 if (r[1] > 0).any() else 0.0) for r in va], np.float32)
    dis = np.array([r[7] == 0 for r in va])
    print(f"  val baseline: dis={dis.mean():.3f}, cmin_auc={auc(yv, cmin):.4f}", flush=True)
    for e in range(epochs):
        net.train()
        tot = 0.0
        n = 0
        for b in batches(tr, bs, rng):
            if len(b) < 2:
                continue
            t = collate_ver([tr[i] for i in b])
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg = net(*[v.to(dev) for v in t[:4] + t[6:]])
            loss = F.binary_cross_entropy_with_logits(lg.float(), t[4].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot += float(loss)
            n += 1
        p = predict(net, va, dev)
        print(
            f"ep {e + 1} loss {tot / max(n, 1):.4f} | val AUC {auc(yv, p):.4f} | "
            f"10% catch {catch(yv, p, 0.1)[0]:.4f} | 20% catch {catch(yv, p, 0.2)[0]:.4f} | "
            f"hard AUC {auc(yv[sv == 5], p[sv == 5]) if (sv == 5).any() else 0.0:.4f}",
            flush=True,
        )
        torch.save({"sd": net.state_dict(), "nc": nc, "mode": "full", "two": True}, os.path.join(out_dir, "ver.pt"))
    net.eval().cpu()
    w = Wrap(net).eval()
    onnx_path = os.path.join(out_dir, "ver.onnx")
    names = ["image", "idx", "conf", "mask", "idx2", "conf2", "ex"]
    dyn = {"image": {0: "b", 3: "w"}, "ex": {0: "b"}, "p": {0: "b"}, **{nm: {0: "b", 1: "t"} for nm in names[1:6]}}
    r = np.random.default_rng(0)
    T = 160
    m = np.zeros((2, T), np.float32)
    m[:, :100] = 1
    sample = tuple(
        torch.from_numpy(a)
        for a in (
            r.random((2, 1, 32, 320), np.float32),
            r.integers(0, nc, (2, T)) * (r.random((2, T)) < 0.3),
            r.random((2, T), np.float32),
            m,
            r.integers(0, nc + 1, (2, T)) * (r.random((2, T)) < 0.3),
            r.random((2, T), np.float32),
            r.random((2, 2), np.float32),
        )
    )
    torch.onnx.export(w, sample, onnx_path, input_names=names, output_names=["p"], dynamic_axes=dyn, opset_version=17, dynamo=False)
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(c_main + "\n")
    print("V4_CLEAN_DONE", onnx_path, flush=True)
    return onnx_path


def eval_ver_norule(det_onnx, chk_onnx, main_onnx, second_onnx, ver_onnx, part="dev", ev_root=r"C:\Users\nyham\evidence_gpu"):
    """Evaluate router/verifier on Audit C WITHOUT fix_o0/fix_kana."""
    import commercial_eval as CE
    return CE.eval_ver(ev_root, det_onnx, chk_onnx, main_onnx, second_onnx, ver_onnx, part=part)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("main_onnx")
    pb.add_argument("second_onnx")
    pb.add_argument("prep_pkl")
    pb.add_argument("data_root")
    pb.add_argument("out_prefix")
    pb.add_argument("n", type=int)
    pb.add_argument("--workers", type=int, default=8)

    pt = sub.add_parser("train")
    pt.add_argument("data_prefix")
    pt.add_argument("main_onnx")
    pt.add_argument("second_onnx")
    pt.add_argument("out_dir")
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--batch", type=int, default=128)

    pe = sub.add_parser("eval")
    pe.add_argument("det_onnx")
    pe.add_argument("chk_onnx")
    pe.add_argument("main_onnx")
    pe.add_argument("second_onnx")
    pe.add_argument("ver_onnx")
    pe.add_argument("--part", default="dev")
    pe.add_argument("--ev-root", default=r"C:\Users\nyham\evidence_gpu")

    args = ap.parse_args()
    if args.cmd == "build":
        build_ver_data(args.main_onnx, args.second_onnx, args.prep_pkl, args.data_root, args.out_prefix, args.n, args.workers)
    elif args.cmd == "train":
        train_ver_clean(args.data_prefix, args.main_onnx, args.second_onnx, args.out_dir, args.epochs, args.batch)
    elif args.cmd == "eval":
        eval_ver_norule(args.det_onnx, args.chk_onnx, args.main_onnx, args.second_onnx, args.ver_onnx, args.part, args.ev_root)
