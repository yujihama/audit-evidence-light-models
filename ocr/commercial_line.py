"""100% commercial-clean OCR Line Reader training & sparse ONNX export (g3f_clean, g1_clean, h1_clean)
plus clearly separated checkpoint-initialized O/0 + homoglyph ablation (ablate-o0).

Strict lineage separation:
- Commands `train-main`, `train-second`, `train-hard`, `export-sparse`:
  100% commercial-clean from scratch (INIT=None for g3f_clean/g1_clean; h1_clean initializes
  ONLY from g3f_clean). Uses ONLY FONT_DIR open fonts, prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc),
  and code-generated commercial_synth.py text (zero wordfreq, zero Windows fonts, zero editj).
- Command `ablate-o0`:
  Checkpoint-initialized ablation starting from models/g3f_sp/line_body.onnx + line_head.npz
  to isolate contextual O/0 & homoglyph gains on top of existing g3f weights. NOT claimed as
  100% commercial-clean lineage.

Usage:
  python commercial_line.py train-main DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 40000] [--batch 160]
  python commercial_line.py train-second DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 30000] [--batch 160]
  python commercial_line.py train-hard INIT_PT DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 10000] [--batch 160]
  python commercial_line.py export-sparse LINE_PT OUT_DIR DATA_ROOT PREP_CLEAN_PKL [--arch main|second]
  python commercial_line.py ablate-o0 DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 8000] [--batch 160]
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
from rapidfuzz.distance import Levenshtein

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import commercial_ver as CV
import distill_net as D
from ocr_pipe import crop as pipe_crop, LineReader

S = CS.S


def ds(i, o, s=(1, 1)):
    return nn.Sequential(
        nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False),
        nn.BatchNorm2d(i),
        nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class T1d(nn.Module):
    def __init__(self, c, k=7, d=1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(c, c, k, padding=d * (k // 2), dilation=d, groups=c, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.Conv1d(c, c, 1, bias=False),
            nn.BatchNorm1d(c),
        )

    def forward(self, x):
        return F.relu(x + self.f(x))


class LineNetClean(nn.Module):
    """2px-stride CTC line reader with multi-dilation temporal context (1, 2, 4) for O/0 & homoglyph context."""
    def __init__(self, w=2.0, emb=192, nc=None, dilations=(1, 2, 4)):
        super().__init__()
        c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c(16), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32)),
            ds(c(32), c(64), (2, 1)),
            ds(c(64), c(64)),
            ds(c(64), c(128), (2, 1)),
            ds(c(128), c(128)),
            ds(c(128), c(192), (2, 1)),
            nn.Conv2d(c(192), c(192), (2, 1), bias=False),
            nn.BatchNorm2d(c(192)),
            nn.ReLU(inplace=True),
        )
        self.seq = nn.Sequential(*[T1d(c(192), k=7, d=d) for d in dilations])
        self.emb = nn.Sequential(nn.Conv1d(c(192), emb, 1, bias=False), nn.BatchNorm1d(emb), nn.ReLU(inplace=True))
        self.out = nn.Conv1d(emb, nc, 1)

    def feat(self, x):
        return self.emb(self.seq(self.cnn(x).squeeze(2)))

    def forward(self, x):
        return self.out(self.feat(x))


class LineNetCleanV2(nn.Module):
    """Full-res 32px stem + wider width + 7-layer dilated T1d context (g4_clean), using only Conv/BN/ReLU/Add/Squeeze."""
    def __init__(self, w=2.25, emb=224, nc=None, dilations=(1, 2, 4, 8, 12, 16, 1)):
        super().__init__()
        c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c(16), 3, 1, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32), (2, 2)),
            ds(c(32), c(64), (2, 1)),
            ds(c(64), c(64)),
            ds(c(64), c(128), (2, 1)),
            ds(c(128), c(128)),
            ds(c(128), c(192), (2, 1)),
            nn.Conv2d(c(192), c(192), (2, 1), bias=False),
            nn.BatchNorm2d(c(192)),
            nn.ReLU(inplace=True),
        )
        self.seq = nn.Sequential(*[T1d(c(192), k=7, d=d) for d in dilations])
        self.emb = nn.Sequential(nn.Conv1d(c(192), emb, 1, bias=False), nn.BatchNorm1d(emb), nn.ReLU(inplace=True))
        self.out = nn.Conv1d(emb, nc, 1)

    def feat(self, x):
        return self.emb(self.seq(self.cnn(x).squeeze(2)))

    def forward(self, x):
        return self.out(self.feat(x))


class LineNetSecondClean(nn.Module):
    """4px-stride CTC line reader (g1_clean) for second-opinion diversity."""
    def __init__(self, w=2.5, nc=None):
        super().__init__()
        c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c(16), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32)),
            ds(c(32), c(64), (2, 2)),
            ds(c(64), c(64)),
            ds(c(64), c(64)),
            ds(c(64), c(128), (2, 1)),
            ds(c(128), c(128)),
            ds(c(128), c(128)),
            ds(c(128), c(192), (2, 1)),
            nn.Conv2d(c(192), c(192), (2, 1), bias=False),
            nn.BatchNorm2d(c(192)),
            nn.ReLU(inplace=True),
        )
        self.seq = nn.Sequential(T1d(c(192), k=5, d=1), T1d(c(192), k=5, d=2))
        self.out = nn.Conv1d(c(192), nc, 1)

    def feat(self, x):
        return self.seq(self.cnn(x).squeeze(2))

    def forward(self, x):
        return self.out(self.feat(x))


class FastWrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        conf, idx = self.net(x).softmax(1).max(1)
        return idx, conf


class BodyWrap(nn.Module):
    def __init__(self, net, gate):
        super().__init__()
        self.net = net
        self.gate = gate

    def forward(self, x):
        f = self.net.feat(x)
        return f, self.gate(f)[:, 0]


def load_teach_clean(prep_pkl):
    if not prep_pkl or not os.path.exists(prep_pkl):
        return {}, []
    teach = pickle.load(open(prep_pkl, "rb"))
    CS.assert_clean_keys(teach.keys())
    return teach, sorted(teach)


def real_lines_clean(rng, teach, key, data_root, stride=2, n=24, aug=True, ts=0.95, max_w=640):
    v = teach[key]
    tm = v.get("tm")
    ok = [
        k for k, (s, t) in enumerate(zip(v["s"], v["t"]))
        if t.strip() and (s >= ts if tm is None else (s >= 0.6 and S.to_label(t) == S.to_label(tm[k])))
    ]
    if not ok:
        return []
    g = cv2.imdecode(np.fromfile(os.path.join(data_root, key[0], key[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return []
    out = []
    sel = rng.choice(ok, min(n, len(ok)), replace=False) if aug else ok[:n]
    for k in sel:
        lab = S.to_label(v["t"][k])
        if not lab or S.OTHER in lab:
            continue
        r_ = v["raw"][k]
        if aug and rng.random() < 0.4 and np.linalg.norm(r_[3] - r_[0]) <= 1.5 * np.linalg.norm(r_[1] - r_[0]):
            q = r_.copy()
        else:
            q = v["q"][k].copy()
            e1 = (q[1] - q[0] + q[2] - q[3]) / 2
            e2 = (q[3] - q[0] + q[2] - q[1]) / 2
            L = np.linalg.norm(e1) + 1e-6
            h = np.linalg.norm(e2) + 1e-6
            u = e1 / L
            w = e2 / h
            py = h * (rng.uniform(0.02, 0.3) if aug else 0.12)
            px = h * (rng.uniform(0.1, 0.5) if aug else 0.25)
            q = q + np.array([-px * u - py * w, px * u - py * w, px * u + py * w, -px * u + py * w], np.float32)
        if aug:
            q = q + rng.normal(0, 0.02, (4, 2)).astype(np.float32) * np.linalg.norm(q[3] - q[0])
        a = pipe_crop(g, q)
        if a is None or a.shape[1] > max_w or S.ctc_len(lab) * stride > a.shape[1] - 2:
            continue
        if aug and rng.random() < 0.3:
            a = S.degrade(rng, a, 0.5)
        out.append((a, lab))
    return out


def collate(b):
    w = max(a.shape[1] for a, _ in b)
    w = (w + 63) // 64 * 64
    x = torch.ones(len(b), 1, 32, w)
    for i, (a, _) in enumerate(b):
        x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, [l for _, l in b], torch.tensor([a.shape[1] for a, _ in b])


class CleanLineStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs, data_root, prep_pkl, mode="clean", real_frac=0.30, hard_frac=0.0, stride=2, p_code=0.45, max_w=640, max_chars=38):
        self.seed = seed
        self.bs = bs
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.mode = mode
        self.real_frac = real_frac
        self.hard_frac = hard_frac
        self.stride = stride
        self.p_code = p_code
        self.max_w = max_w
        self.max_chars = max_chars

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        CS.set_clean_charset(self.mode)
        teach, keys = load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        # Upweight Japanese permissive pools (u_pol, u_invjp) so JP real lines are balanced
        jp_keys = [k for k in tr_keys if k[0] in ("u_pol", "u_invjp")]
        pool_keys = tr_keys + jp_keys * 2
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        buf = []
        bk = {}
        while True:
            r = rng.random()
            if r < self.hard_frac:
                a, lab = CV.hard_synth_line(rng)
                if a is None or S.ctc_len(lab) * self.stride > a.shape[1] - 2:
                    continue
                it = (a, lab)
            elif pool_keys and r < self.hard_frac + self.real_frac:
                while not buf:
                    buf = real_lines_clean(rng, teach, pool_keys[int(rng.integers(len(pool_keys)))], self.data_root, stride=self.stride, max_w=self.max_w)
                it = buf.pop()
            else:
                mc = int(rng.choice([self.max_chars, 38, 48])) if self.max_chars > 38 else self.max_chars
                it = CS.line_sample_clean(rng, max_w=self.max_w, p_code=self.p_code, max_chars=mc)
                if S.ctc_len(it[1]) * self.stride > it[0].shape[1] - 2:
                    continue
            k = (it[0].shape[1] + 63) // 64
            bk.setdefault(k, []).append(it)
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)):
                yield collate(bk.pop(k))


def decode(lg, ws, chars, stride=2):
    out = []
    for row, w in zip(lg.argmax(1).tolist(), ws.tolist()):
        s = []
        p = 0
        lim = (w + stride - 1) // stride + 1
        for k in row[:lim]:
            if k != p and k:
                s.append(chars[k - 1])
            p = k
        out.append("".join(s))
    return out


@torch.no_grad()
def evaluate(net, val, dev, chars, stride=2):
    net.eval()
    ok = n = ed = nch = 0
    for i in range(0, len(val), 150):
        x, labs, ws = collate(val[i:i + 150])
        pr = decode(net(x.to(dev)).float(), ws, chars, stride=stride)
        for p, l in zip(pr, labs):
            ok += p == l
            n += 1
            ed += Levenshtein.distance(p, l)
            nch += len(l)
    net.train()
    return ok / max(n, 1), ed / max(nch, 1)


def export_sparse_model(net, chars, out_dir, data_root, prep_pkl, stride=2, mode="clean"):
    CS.verify_clean_lineage()
    CS.set_clean_charset(mode)
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net.eval()
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)

    teach, keys = load_teach_clean(prep_pkl)
    rng = np.random.default_rng(0)
    real = []
    for k in keys[3::max(1, len(keys) // 300)][:300]:
        real += [a for a, _ in real_lines_clean(rng, teach, k, data_root, stride=stride, n=25, aug=bool(len(real) % 2))]
    n_syn = max(800, len(real) // 2)
    crops = real + [CS.line_sample_clean(rng)[0] for _ in range(n_syn)]
    crops = [crops[i] for i in rng.permutation(len(crops))]
    nva = max(200, len(crops) // 5)

    def get_feats(cs):
        X = []
        Y = []
        net.to(dev)
        with torch.no_grad():
            for i in range(0, len(cs), 64):
                x, _, ws = collate([(a, "") for a in cs[i:i + 64]])
                f = net.feat(x.to(dev))
                nb = net.out(f).argmax(1) > 0
                Tn = f.shape[2]
                for k, wd in enumerate(ws.tolist()):
                    n = min(Tn, (wd + stride - 1) // stride + 1)
                    X.append(f[k, :, :n].T.cpu())
                    Y.append(nb[k, :n].cpu())
        net.cpu()
        return torch.cat(X), torch.cat(Y).float()

    Xt, Yt = get_feats(crops[nva:])
    Xv, Yv = get_feats(crops[:nva])
    E = net.out.weight.shape[1]
    gate = nn.Sequential(nn.Conv1d(E, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1)).to(dev)
    opt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4)
    Xt, Yt = Xt.to(dev), Yt.to(dev)
    gsteps = 4000
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=gsteps)
    for _ in range(gsteps):
        idx = torch.randint(0, len(Xt), (min(8192, len(Xt)),), device=dev)
        lg = gate(Xt[idx].T[None])[0, 0]
        loss = F.binary_cross_entropy_with_logits(lg, Yt[idx], pos_weight=torch.tensor(8.0, device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    gate.cpu().eval()
    with torch.no_grad():
        zv = gate(Xv.T[None])[0, 0].numpy()
    yv = Yv.numpy() > 0
    tau = float(np.quantile(zv[yv], 0.0001)) - 0.5 if yv.any() else 0.0
    print(f"gate: tau={tau:.2f} pass_frac={(zv > tau).mean():.3f} missed={((zv <= tau) & yv).sum()}/{int(yv.sum())}", flush=True)

    dyn = {"image": {0: "b", 3: "w"}}
    torch.onnx.export(
        BodyWrap(net, gate),
        torch.ones(1, 1, 32, 320),
        os.path.join(out_dir, "line_body.onnx"),
        input_names=["image"],
        output_names=["emb", "zb"],
        dynamic_axes={**dyn, "emb": {0: "b", 2: "t"}, "zb": {0: "b", 1: "t"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        FastWrap(net),
        torch.ones(1, 1, 32, 320),
        os.path.join(out_dir, "line_fast.onnx"),
        input_names=["image"],
        output_names=["idx", "conf"],
        dynamic_axes={**dyn, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}},
        opset_version=17,
        dynamo=False,
    )
    np.savez(
        os.path.join(out_dir, "line_head.npz"),
        W=net.out.weight[:, :, 0].detach().numpy().astype(np.float32),
        b=net.out.bias.detach().numpy().astype(np.float32),
        tau=np.float32(tau),
    )
    # Self-check sparse vs fast equivalence
    test_cs = crops[:min(len(crops), nva)]
    ra = LineReader(os.path.join(out_dir, "line_fast.onnx"), threads=2)
    rb = LineReader(os.path.join(out_dir, "line_body.onnx"), threads=2)
    ta, _ = ra(test_cs)
    tb, _ = rb(test_cs)
    agree = float(np.mean([x == y for x, y in zip(ta, tb)]))
    print(f"sparse_vs_fast agree={agree:.4f} head_frac={rb.frac:.3f}", flush=True)


def train_ctc(
    arch,
    data_root,
    prep_pkl,
    out_dir,
    steps=40000,
    bs=160,
    lr=3e-3,
    workers=10,
    init_pt=None,
    hard_frac=0.0,
    real_frac=0.30,
    replay=2,
):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    mode = "full" if arch == "second" else ("clean_v2" if arch == "g4" else "clean")
    stride = 4 if arch == "second" else 2
    max_w = 960 if arch == "g4" else 640
    max_chars = 52 if arch == "g4" else 38
    chars = CS.set_clean_charset(mode)
    nc = len(chars) + 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = (dev == "cuda")

    if arch == "second":
        net = LineNetSecondClean(2.5, nc=nc).to(dev)
    elif arch == "g4":
        net = LineNetCleanV2(2.25, 224, nc=nc, dilations=(1, 2, 4, 8, 12, 16, 1)).to(dev)
    else:
        net = LineNetClean(2.0, 192, nc=nc, dilations=(1, 2, 4)).to(dev)

    if init_pt:
        net.load_state_dict(torch.load(init_pt, map_location=dev))
        print(f"Initialized from {init_pt}", flush=True)

    teach, keys = load_teach_clean(prep_pkl)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(12345)
    val_s = [CS.line_sample_clean(rng, p_code=0.50) for _ in range(min(2000, max(200, steps)))]
    if stride > 2:
        val_s = [x for x in val_s if S.ctc_len(x[1]) * stride <= x[0].shape[1] - 2]
    val_o0 = [CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8) for _ in range(min(800, max(100, steps // 2)))]
    val_r = [x for k in val_keys[:120] for x in real_lines_clean(rng, teach, k, data_root, stride=stride, n=25, aug=False, max_w=max_w)][:2500]
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    print(f"train_ctc({arch}): classes={nc} params={sum(p.numel() for p in net.parameters())} real_val={len(val_r)} steps={steps} replay={replay}", flush=True)

    dl = torch.utils.data.DataLoader(
        CleanLineStream(1 if arch != "hard" else 11, bs, data_root, prep_pkl, mode=mode, real_frac=real_frac, hard_frac=hard_frac, stride=stride, max_w=max_w, max_chars=max_chars),
        batch_size=None,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    it = iter(dl)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 4), pct_start=max(0.05, 2.0 / max(steps, 4)))
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    ema = copy.deepcopy(net).eval()
    t0 = time.time()
    tl = 0.0
    pool = []
    rngp = np.random.default_rng(9)
    eval_every = min(5000, max(500, steps // 4))
    for step in range(1, steps + 1):
        if step % replay == 1 or replay <= 1 or not pool:
            x_, labs_, ws_ = next(it)
            b = (x_.clone(), labs_, ws_.clone())
            pool.append(b)
            pool[:] = pool[-48:]
        else:
            b = pool[int(rngp.integers(len(pool)))]
        x, labs, ws = b
        x = x.to(dev, non_blocking=True)
        tgt = torch.tensor([S.C2I[c] for l in labs for c in l], dtype=torch.long)
        tlen = torch.tensor([len(l) for l in labs], dtype=torch.long)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            lg = net(x)
        lp = lg.float().log_softmax(1).permute(2, 0, 1)
        in_len = torch.clamp((ws + stride - 1) // stride, max=lp.shape[0])
        loss = F.ctc_loss(lp, tgt, in_len, tlen, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        d_ema = min(0.9995, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for a, b_p in zip(ema.parameters(), net.parameters()):
                if a.is_floating_point():
                    a.lerp_(b_p, 1.0 - d_ema)
            for a, b_buf in zip(ema.buffers(), net.buffers()):
                a.copy_(b_buf)
        tl += loss.item()
        if step % 500 == 0 or step == steps:
            n_ = 500 if step % 500 == 0 else (step % 500)
            print(f"step {step} loss {tl / n_:.4f} {step / (time.time() - t0):.1f} it/s", flush=True)
            tl = 0.0
        if step % eval_every == 0 or step == steps:
            a1, c1 = evaluate(net, val_s, dev, chars, stride=stride)
            a_o0, c_o0 = evaluate(net, val_o0, dev, chars, stride=stride)
            a2, c2 = evaluate(net, val_r, dev, chars, stride=stride) if val_r else (0.0, 0.0)
            e1, _ = evaluate(ema, val_s, dev, chars, stride=stride)
            eo0, _ = evaluate(ema, val_o0, dev, chars, stride=stride)
            e2, _ = evaluate(ema, val_r, dev, chars, stride=stride) if val_r else (0.0, 0.0)
            print(f"  val raw syn={a1:.4f} o0={a_o0:.4f} real={a2:.4f} | ema syn={e1:.4f} o0={eo0:.4f} real={e2:.4f}", flush=True)
            best = ema if (e1 + eo0 + e2) >= (a1 + a_o0 + a2) else net
            torch.save(best.state_dict(), os.path.join(out_dir, "line.pt"))
    best_sd = torch.load(os.path.join(out_dir, "line.pt"), map_location=dev)
    net.load_state_dict(best_sd)
    export_sparse_model(net, chars, out_dir, data_root, prep_pkl, stride=stride, mode=mode)
    return os.path.join(out_dir, "line_body.onnx")


class AblationStream(torch.utils.data.IterableDataset):
    """Picklable top-level stream for ablate_o0_g3f (Windows spawn-safe)."""

    def __init__(self, bs, data_root, prep_pkl, chars):
        self.bs = bs
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.chars = chars

    def __iter__(self):
        CS.verify_clean_lineage()
        S.MODE = "v3"
        S.CHARS = self.chars
        S.C2I = {c: i + 1 for i, c in enumerate(self.chars)}
        S.KEEPSET = set(self.chars) - {S.OTHER}
        teach, keys = load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(777 + (wi.id if wi else 0))
        buf = []
        bk = {}
        while True:
            r = rng.random()
            if r < 0.45:
                s = " ".join(CS.ident_o0(rng) for _ in range(int(rng.integers(1, 4))))[:36]
                it = CS.line_sample_clean(rng, text=s, p_lowres=0.25, p_o0_font=0.80)
                tag = 1
            elif r < 0.70:
                it = CS.line_sample_clean(rng, p_code=0.50, p_lowres=0.22, p_o0_font=0.55)
                tag = 1
            else:
                while not buf:
                    buf = real_lines_clean(rng, teach, tr_keys[int(rng.integers(len(tr_keys)))], self.data_root, stride=2)
                it = buf.pop()
                tag = 0
            if it[1] == S.OTHER or S.ctc_len(it[1]) * 2 > it[0].shape[1] - 2:
                continue
            k = (it[0].shape[1] + 63) // 64
            bk.setdefault(k, []).append((it[0], it[1], tag))
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)):
                b = bk.pop(k)
                x, labs, ws = collate([(u, v) for u, v, _ in b])
                yield x, labs, ws, torch.tensor([t for _, _, t in b], dtype=torch.bool)


def ablate_o0_g3f(data_root, prep_pkl, out_dir, steps=8000, bs=160, lr=1.5e-4, workers=10):
    """Checkpoint-initialized ablation starting from models/g3f_sp/line_body.onnx + line_head.npz.

    Explicitly NOT 100% commercial-clean (inherits g3f_sp initial weights).
    Measures contextual O/0 & homoglyph gain via CTC on commercial_synth O/0 + homoglyph curriculum
    + KL anchor to frozen g3f_sp on real permissive lines.
    """
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    chars = open(os.path.join(HERE, "models", "g3f_sp", "chars.txt"), encoding="utf-8").read().rstrip("\n")
    S.MODE = "v3"
    S.CHARS = chars
    S.C2I = {c: i + 1 for i, c in enumerate(chars)}
    S.KEEPSET = set(chars) - {S.OTHER}

    body_path = os.path.join(HERE, "models", "g3f_sp", "line_body.onnx")
    T = D.Teacher(body_path).to(dev).eval()
    for p in T.parameters():
        p.requires_grad_(False)

    # Load full unpruned g3f_sp into trainable PrunedNet(ratio=1.0)
    rng0 = np.random.default_rng(0)
    stat_x, _, _ = collate([(CS.line_sample_clean(rng0)[0], "") for _ in range(32)])
    net, _ = D.prune_teacher(body_path, 1.0, [stat_x.to(dev)], head_W=None, device=dev)
    net = net.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()

    dec = [p for n, p in net.named_parameters() if p.dim() > 1 and not n.startswith("gate")]
    nod = [p for n, p in net.named_parameters() if p.dim() <= 1 and not n.startswith("gate")]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": 1e-5}, {"params": nod, "weight_decay": 0.0}], lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)

    dl = torch.utils.data.DataLoader(AblationStream(bs, data_root, prep_pkl, chars), batch_size=None, num_workers=workers, persistent_workers=workers > 0)
    it = iter(dl)
    rng_ev = np.random.default_rng(999)
    val_o0 = [CS.line_sample_clean(rng_ev, text=CS.ident_o0(rng_ev), p_lowres=0.25, p_o0_font=0.85) for _ in range(600)]

    def eval_o0(m):
        m.eval()
        ok = 0
        with torch.no_grad():
            for i in range(0, len(val_o0), 128):
                x, labs, ws = collate(val_o0[i:i + 128])
                lg = T.logits(m(x.to(dev).to(memory_format=torch.channels_last))[0].float()).transpose(1, 2)
                for p, l in zip(decode(lg, ws, chars, stride=2), labs):
                    ok += p == l
        m.train()
        return ok / len(val_o0)

    print(f"ablate-o0 baseline O/0 exact={eval_o0(ema):.4f}", flush=True)
    t0 = time.time()
    tl = [0.0, 0.0]
    for step in range(1, steps + 1):
        x, labs, ws, is_syn = next(it)
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        ws = ws.to(dev)
        is_syn = is_syn.to(dev)
        with torch.no_grad(), torch.autocast(dev, enabled=(dev == "cuda")):
            fT, lgT = T(x)
        pT = lgT.float().softmax(-1)
        fS, _ = net(x)
        fS = fS.float()
        lgS = T.logits(fS)
        m_valid = torch.arange(fS.shape[2], device=dev)[None] < torch.clamp((ws + 1) // 2 + 1, max=fS.shape[2])[:, None]
        # KL anchor on real lines + correctly-read lines; CTC on synthetic O/0 & homoglyph lines
        sel_anch = (~is_syn)[:, None] & m_valid
        kl = F.kl_div(F.log_softmax(lgS[sel_anch], -1), pT[sel_anch], reduction="none").sum(-1).mean() if sel_anch.any() else fS.sum() * 0
        mse = ((fS - fT.float()) ** 2).mean(1)[sel_anch].mean() if sel_anch.any() else fS.sum() * 0
        tgt = torch.tensor([S.C2I[c] for l, syn in zip(labs, is_syn.tolist()) if syn for c in l], dtype=torch.long)
        tlen = torch.tensor([len(l) for l, syn in zip(labs, is_syn.tolist()) if syn], dtype=torch.long)
        ctc = F.ctc_loss(F.log_softmax(lgS[is_syn], -1).transpose(0, 1), tgt, torch.clamp((ws[is_syn] + 1) // 2, max=lgS.shape[1]), tlen, blank=0, zero_infinity=True) if is_syn.any() else fS.sum() * 0
        loss = ctc + 0.5 * kl + 0.5 * mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), net.parameters()):
                if a.is_floating_point():
                    a.lerp_(b, 0.002)
        tl[0] += float(ctc)
        tl[1] += float(kl)
        if step % 500 == 0 or step == steps:
            print(f"step {step} ctc={tl[0]/500:.4f} kl={tl[1]/500:.4f} o0_exact={eval_o0(ema):.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
            tl = [0.0, 0.0]

    # Retrain sparse gate on ema
    X = []
    Y = []
    with torch.no_grad():
        for _ in range(150):
            x, _, ws, _ = next(it)
            x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev)
            f = ema(x)[0].float()
            m_valid = torch.arange(f.shape[2], device=dev)[None] < torch.clamp((ws + 1) // 2 + 1, max=f.shape[2])[:, None]
            nb = T.logits(f).argmax(-1) > 0
            X.append(f.transpose(1, 2)[m_valid].half().cpu())
            Y.append(nb[m_valid].cpu())
    X = torch.cat(X)
    Y = torch.cat(Y).float()
    nva = len(X) // 5
    Xv, Yv, Xt, Yt = X[:nva].float().to(dev), Y[:nva], X[nva:].to(dev), Y[nva:].to(dev)
    gate = ema.gate
    gopt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4)
    gsch = torch.optim.lr_scheduler.OneCycleLR(gopt, 2e-3, total_steps=3000)
    for _ in range(3000):
        idx = torch.randint(0, len(Xt), (min(8192, len(Xt)),), device=dev)
        l = F.binary_cross_entropy_with_logits(gate(Xt[idx].float().T[None])[0, 0], Yt[idx], pos_weight=torch.tensor(8.0, device=dev))
        gopt.zero_grad()
        l.backward()
        gopt.step()
        gsch.step()
    with torch.no_grad():
        zv = gate(Xv.T[None])[0, 0].cpu().numpy()
    yv = Yv.numpy() > 0
    tau = float(np.quantile(zv[yv], 0.0001)) - 0.5 if yv.any() else 0.0
    torch.save(ema.state_dict(), os.path.join(out_dir, "g3f_o0_ablation.pt"))
    D.export_body(
        copy.deepcopy(ema).cpu().float(),
        os.path.join(out_dir, "line_body.onnx"),
        {"tau": tau, "head": "line_head.npz", "lineage": "ablation_from_g3f_sp"},
    )
    np.savez(
        os.path.join(out_dir, "line_head.npz"),
        W=T.W.cpu().numpy().astype(np.float32),
        b=T.b.cpu().numpy().astype(np.float32),
        tau=np.float32(tau),
    )
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    print("ABLATION_DONE", out_dir, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm, def_steps in [("train-main", 40000), ("train-g4", 60000), ("train-second", 30000)]:
        p = sub.add_parser(nm)
        p.add_argument("data_root")
        p.add_argument("prep_pkl")
        p.add_argument("out_dir")
        p.add_argument("--steps", type=int, default=def_steps)
        p.add_argument("--batch", type=int, default=160)
        p.add_argument("--lr", type=float, default=3e-3)
        p.add_argument("--workers", type=int, default=10)
        p.add_argument("--replay", type=int, default=2)

    ph = sub.add_parser("train-hard")
    ph.add_argument("init_pt")
    ph.add_argument("data_root")
    ph.add_argument("prep_pkl")
    ph.add_argument("out_dir")
    ph.add_argument("--steps", type=int, default=10000)
    ph.add_argument("--batch", type=int, default=160)
    ph.add_argument("--lr", type=float, default=5e-4)
    ph.add_argument("--workers", type=int, default=10)
    ph.add_argument("--replay", type=int, default=2)

    pe = sub.add_parser("export-sparse")
    pe.add_argument("line_pt")
    pe.add_argument("out_dir")
    pe.add_argument("data_root")
    pe.add_argument("prep_pkl")
    pe.add_argument("--arch", choices=("main", "g4", "second"), default="main")

    pa = sub.add_parser("ablate-o0")
    pa.add_argument("data_root")
    pa.add_argument("prep_pkl")
    pa.add_argument("out_dir")
    pa.add_argument("--steps", type=int, default=8000)
    pa.add_argument("--batch", type=int, default=160)
    pa.add_argument("--lr", type=float, default=1.5e-4)
    pa.add_argument("--workers", type=int, default=10)

    args = ap.parse_args()
    if args.cmd == "train-main":
        train_ctc("main", args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers, hard_frac=0.12, replay=args.replay)
    elif args.cmd == "train-g4":
        train_ctc("g4", args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers, hard_frac=0.16, replay=args.replay)
    elif args.cmd == "train-second":
        train_ctc("second", args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers, hard_frac=0.10, replay=args.replay)
    elif args.cmd == "train-hard":
        train_ctc("hard", args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers, init_pt=args.init_pt, hard_frac=0.55, real_frac=0.20, replay=args.replay)
    elif args.cmd == "export-sparse":
        mode = "full" if args.arch == "second" else ("clean_v2" if args.arch == "g4" else "clean")
        chars = CS.set_clean_charset(mode)
        if args.arch == "second":
            net = LineNetSecondClean(2.5, len(chars) + 1)
        elif args.arch == "g4":
            net = LineNetCleanV2(2.25, 224, len(chars) + 1, dilations=(1, 2, 4, 8, 12, 16, 1))
        else:
            net = LineNetClean(2.0, 192, len(chars) + 1, dilations=(1, 2, 4))
        net.load_state_dict(torch.load(args.line_pt, map_location="cpu"))
        export_sparse_model(net, chars, args.out_dir, args.data_root, args.prep_pkl, stride=4 if args.arch == "second" else 2, mode=mode)
    elif args.cmd == "ablate-o0":
        ablate_o0_g3f(args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers)
