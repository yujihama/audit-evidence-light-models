"""100% commercial-clean channel-pruned Knowledge Distillation (g3f_clean & g1_clean -> p70 / p60 students).

Strictly commercial-clean lineage:
- Teachers: trained commercial-clean g3f_clean and g1_clean (line_body.onnx + line_head.npz + chars.txt)
- Data: ONLY prep_clean.pkl permissive real pools + commercial_synth.py + commercial_ver.hard_synth_line
  (zero u_ir/u_rvl/u_jdoc, zero wordfreq, zero Windows fonts, zero editj).
- Output directories are self-contained (line_body.onnx, line_head.npz, chars.txt) so LineReader loads
  them directly without external ../g3f_sp/ relative paths.

Usage:
  python commercial_distill.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR --g3f-teacher DIR_OR_ONNX --g1-teacher DIR_OR_ONNX [--ratios p70,p60] [--steps 24000] [--batch 192] [--workers 4] [--replay 2]
"""
import argparse
import copy
import os
import shutil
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
import commercial_line as CL
import commercial_ver as CV
import distill_net as D
from ocr_pipe import LineReader

S = CS.S


def _resolve_body(p):
    if os.path.isdir(p):
        return os.path.join(p, "line_body.onnx")
    return p


class CleanDistillStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs, data_root, prep_pkl, real_frac=0.35, hard_frac=0.15, p_code=0.45, charset_mode="clean"):
        self.seed = seed
        self.bs = bs
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.real_frac = real_frac
        self.hard_frac = hard_frac
        self.p_code = p_code
        self.charset_mode = charset_mode

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        CS.set_clean_charset(self.charset_mode)
        teach, keys = CL.load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        jp_keys = [k for k in tr_keys if k[0] in ("u_pol", "u_invjp")]
        pool_keys = tr_keys + jp_keys * 2
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        buf = []
        bk = {}
        while True:
            r = rng.random()
            if pool_keys and r < self.real_frac:
                while not buf:
                    buf = CL.real_lines_clean(rng, teach, pool_keys[int(rng.integers(len(pool_keys)))], self.data_root, stride=2)
                a, _ = buf.pop()
            elif r < self.real_frac + self.hard_frac:
                a, _ = CV.hard_synth_line(rng)
                if a is None:
                    continue
            else:
                a, _ = CS.line_sample_clean(rng, p_code=self.p_code)
            k = (a.shape[1] + 31) // 32
            bk.setdefault(k, []).append(a)
            if len(bk[k]) >= min(384, max(24, self.bs * 8 // k)):
                yield _collate_img(bk.pop(k))


def _collate_img(imgs):
    w = (max(a.shape[1] for a in imgs) + 15) // 16 * 16
    x = torch.ones(len(imgs), 1, 32, w)
    for i, a in enumerate(imgs):
        x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, torch.tensor([a.shape[1] for a in imgs], dtype=torch.long)


def _valid_mask(ws, W, T):
    n = torch.clamp((ws * T + W - 1) // W + 1, max=T)
    return torch.arange(T, device=ws.device)[None] < n[:, None]


def _greedy_seqs(idx, m):
    out = []
    for r, k in zip(idx.cpu().numpy(), m.cpu().numpy()):
        r = r[k]
        f = r > 0
        f[1:] &= r[1:] != r[:-1]
        out.append(tuple(r[f].tolist()))
    return out


class StudentPair:
    def __init__(self, tname, shape, T, stat, dev, lr=5e-4, mse_w=1.0, steps=24000, out_prefix=None):
        self.t = tname
        self.shape = shape
        pref = out_prefix or tname
        self.name = f"{pref}_clean_lite_{shape}"
        ratio = int(shape[1:]) / 100.0
        hW = T.W if tname == "g1" else None
        self.net, self.ke = D.prune_teacher(T.body_path, ratio, stat, head_W=hW, device=dev)
        self.net = self.net.to(memory_format=torch.channels_last)
        self.W = T.W if self.ke is None else T.W[:, self.ke].contiguous()
        self.b = T.b
        self.ema = copy.deepcopy(self.net).eval()
        self.mse_w = mse_w
        self.bad = 0
        dec = [p for n, p in self.net.named_parameters() if p.dim() > 1 and not n.startswith("gate")]
        nod = [p for n, p in self.net.named_parameters() if p.dim() <= 1 and not n.startswith("gate")]
        self.opt = torch.optim.AdamW([
            {"params": dec, "weight_decay": 1e-5},
            {"params": nod, "weight_decay": 0.0},
            {"params": list(self.net.gate.parameters()), "weight_decay": 0.0},
        ], lr=lr)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, lr, total_steps=max(steps, 4), pct_start=max(0.04, 2.0 / max(steps, 4)), final_div_factor=200)
        self.log = [0.0, 0.0, 0]
        self.score = (0.0, 0.0)

    def head(self, v):
        return v @ self.W.T + self.b

    def logits(self, f):
        return self.head(f.transpose(1, 2))

    def step(self, x, fT, pT, sel, m, nbT, dev, use_bf16, step_idx):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
            fS, zb = self.net(x)
        if self.ke is not None:
            fT = fT[:, self.ke]
        fS = fS.float()
        lgS = self.head(fS.transpose(1, 2)[sel])
        kl = F.kl_div(F.log_softmax(lgS, -1), pT[sel], reduction="none").sum(-1).mean() if sel.any() else fS.sum() * 0.0
        denom = (fT ** 2).mean(1)[m].mean().clamp(min=1e-6)
        mse = ((fS - fT) ** 2).mean(1)[m].mean() / denom
        gl = F.binary_cross_entropy_with_logits(zb.float()[m], nbT[m], pos_weight=torch.tensor(8.0, device=dev))
        loss = kl + self.mse_w * mse + 0.2 * gl
        self.opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            self.bad += 1
            self.sched.step()
            return
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.opt.step()
        self.sched.step()
        d_ema = min(0.999, (1.0 + step_idx) / (10.0 + step_idx))
        with torch.no_grad():
            for a, b_p in zip(self.ema.parameters(), self.net.parameters()):
                if a.is_floating_point():
                    a.lerp_(b_p, 1.0 - d_ema)
            for a, b_buf in zip(self.ema.buffers(), self.net.buffers()):
                a.copy_(b_buf)
        self.log[0] += float(kl.item())
        self.log[1] += float(mse.item())
        self.log[2] += 1


def distill_clean(
    data_root,
    prep_pkl,
    out_dir,
    g3f_teacher,
    g1_teacher="none",
    ratios=("p70", "p60"),
    steps=24000,
    bs=192,
    workers=4,
    replay=2,
    lr=5e-4,
    out_prefix="g3f",
):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (dev == "cuda") and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = (dev == "cuda")

    t_paths = {"g3f": _resolve_body(g3f_teacher)}
    if g1_teacher and str(g1_teacher).lower() != "none":
        t_paths["g1"] = _resolve_body(g1_teacher)
    T_ = {}
    t_chars = {}
    for k, bp in t_paths.items():
        t = D.Teacher(bp).to(dev).eval()
        t.body_path = bp
        T_[k] = t
        t_chars[k] = open(os.path.join(os.path.dirname(os.path.abspath(bp)), "chars.txt"), encoding="utf-8").read().rstrip("\n")
    charset_mode = "clean_v2" if len(t_chars["g3f"]) > 3620 else "clean"
    CS.set_clean_charset(charset_mode)

    teach, keys = CL.load_teach_clean(prep_pkl)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(5)
    val_sets = {
        "real": [a for k in val_keys[:120] for a, _ in CL.real_lines_clean(rng, teach, k, data_root, stride=2, n=20, aug=False)][:2000],
        "syn": [CS.line_sample_clean(rng, p_code=0.5)[0] for _ in range(min(1200, max(120, steps)))],
        "o0": [CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8)[0] for _ in range(min(600, max(80, steps // 2)))],
    }

    dl = torch.utils.data.DataLoader(
        CleanDistillStream(7, bs, data_root, prep_pkl, charset_mode=charset_mode),
        batch_size=None,
        num_workers=workers,
        prefetch_factor=4 if workers > 0 else None,
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    it = iter(dl)
    stat_batches = min(16, max(4, steps // 10))
    stat = [next(it)[0] for _ in range(stat_batches)]

    pairs = []
    for tn in tuple(T_.keys()):
        pref = out_prefix if tn == "g3f" else tn
        for sh in ratios:
            pairs.append(StudentPair(tn, sh, T_[tn], stat, dev, lr=lr, mse_w=1.0, steps=steps, out_prefix=pref))
    for p in pairs:
        print(f"{p.name}: params={sum(v.numel() for v in p.net.parameters()) / 1e6:.2f}M emb={p.W.shape[1]}", flush=True)

    @torch.no_grad()
    def teach_fwd(tn, x, ws):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
            fT = T_[tn].body(x)[0]
        fT = fT.float()
        lg = T_[tn].logits(fT)
        m = _valid_mask(ws, x.shape[3], fT.shape[2])
        return fT, lg, m

    @torch.no_grad()
    def evaluate(step):
        for vname, cs in val_sets.items():
            if not cs:
                continue
            order_ = np.argsort([c.shape[1] for c in cs], kind="stable")
            res_ema = {p.name: [] for p in pairs}
            res_raw = {p.name: [] for p in pairs}
            rt = {k: [] for k in T_}
            cdiff = {p.name: [] for p in pairs}
            for s in range(0, len(order_), 128):
                x, ws = _collate_img([cs[i] for i in order_[s:s + 128]])
                x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev)
                tt = {}
                for tn in T_:
                    fT, lg, m = teach_fwd(tn, x, ws)
                    pr, idx = lg.softmax(-1).max(-1)
                    tt[tn] = (pr, idx, m)
                    rt[tn] += _greedy_seqs(idx, m)
                for p in pairs:
                    fS = p.ema(x)[0].float()
                    prS, idS = p.logits(fS).softmax(-1).max(-1)
                    pr, idx, m = tt[p.t]
                    res_ema[p.name] += _greedy_seqs(idS, m)
                    nb = m & (idx > 0)
                    cdiff[p.name].append(float((prS[nb] - pr[nb]).abs().mean()) if nb.any() else 0.0)
                    p.net.eval()
                    res_raw[p.name] += _greedy_seqs(p.logits(p.net(x)[0].float()).argmax(-1), m)
                    p.net.train()
            inv = np.argsort(order_)
            parts = []
            for p in pairs:
                a = [res_ema[p.name][i] for i in inv]
                b = [rt[p.t][i] for i in inv]
                r_ = float(np.mean([res_raw[p.name][i] == v for i, v in zip(inv, b)]))
                e_ = float(np.mean([u == v for u, v in zip(a, b)]))
                parts.append(f"{p.name}={e_:.4f}(raw {r_:.4f} cd {np.mean(cdiff[p.name]):.3f})")
                if vname == "real" or not val_sets["real"]:
                    p.score = (e_, r_)
            print(f"  [eval@{step} {vname} {len(cs)}] " + " | ".join(parts), flush=True)

    t0 = time.time()
    gen = torch.Generator(device=dev).manual_seed(0)
    pool = []
    rngp = np.random.default_rng(9)
    eval_every = min(5000, max(500, steps // 4))
    nl = 0
    for step in range(1, steps + 1):
        if step % replay == 1 or replay <= 1 or not pool:
            x, ws = next(it)
            x, ws = x.clone(), ws.clone()
            pool.append((x, ws))
            pool[:] = pool[-64:]
        else:
            x, ws = pool[int(rngp.integers(len(pool)))]
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        ws = ws.to(dev)
        nl += len(ws)
        for tn in T_:
            fT, lg, m = teach_fwd(tn, x, ws)
            pT = lg.softmax(-1)
            nbT = (lg.argmax(-1) > 0).float()
            sel = m & ((pT[..., 0] < 0.999) | (torch.rand(m.shape, device=dev, generator=gen) < 0.15))
            for p in pairs:
                if p.t == tn:
                    p.step(x, fT, pT, sel, m, nbT, dev, use_bf16, step)
        if step % 250 == 0 or step == steps:
            print(
                f"step {step}/{steps} | " + " | ".join(
                    f"{p.name}: kl={p.log[0]/max(p.log[2],1):.4f} mse={p.log[1]/max(p.log[2],1):.4f}" + (f" bad={p.bad}" if p.bad else "")
                    for p in pairs
                ) + f" | {nl / max(time.time() - t0, 1e-6):.0f} lines/s",
                flush=True,
            )
            for p in pairs:
                p.log = [0.0, 0.0, 0]
        if step % eval_every == 0 or step == steps:
            evaluate(step)

    # Gate recalibration + self-contained ONNX export
    gate_batches = min(350, max(12, steps // 8))
    gate_steps = 4000 if steps >= 1000 else 300
    for p in pairs:
        e_, r_ = p.score
        net = p.ema if e_ >= r_ else p.net.eval()
        print(f"Exporting {p.name} ({'ema' if e_ >= r_ else 'raw'}, match={max(e_, r_):.4f})", flush=True)
        X, Y = [], []
        with torch.no_grad():
            for _ in range(gate_batches):
                x, ws = next(it)
                x = x.to(dev).to(memory_format=torch.channels_last)
                ws = ws.to(dev)
                f = net.feat(x).float()
                m = _valid_mask(ws, x.shape[3], f.shape[2])
                nb = p.logits(f).argmax(-1) > 0
                X.append(f.transpose(1, 2)[m].half().cpu())
                Y.append(nb[m].cpu())
        X = torch.cat(X)
        Y = torch.cat(Y).float()
        nva = max(16, len(X) // 5)
        Xv, Yv = X[:nva].float().to(dev), Y[:nva]
        Xt, Yt = X[nva:].to(dev), Y[nva:].to(dev)
        gate = net.gate
        gopt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4)
        gsch = torch.optim.lr_scheduler.OneCycleLR(gopt, 2e-3, total_steps=gate_steps)
        for _ in range(gate_steps):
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
        print(f"  {p.name} gate: tau={tau:.2f} pass={(zv > tau).mean():.3f} missed={((zv <= tau) & yv).sum()}/{int(yv.sum())}", flush=True)

        pdir = os.path.join(out_dir, p.name)
        os.makedirs(pdir, exist_ok=True)
        torch.save(net.state_dict(), os.path.join(pdir, "line.pt"))
        D.export_body(
            copy.deepcopy(net).cpu().float(),
            os.path.join(pdir, "line_body.onnx"),
            {"tau": tau, "head": "line_head.npz", "teacher": p.t, "shape": p.shape, "lineage": "commercial_clean"},
        )
        np.savez(
            os.path.join(pdir, "line_head.npz"),
            W=p.W.cpu().numpy().astype(np.float32),
            b=p.b.cpu().numpy().astype(np.float32),
            tau=np.float32(tau),
        )
        open(os.path.join(pdir, "chars.txt"), "w", encoding="utf-8").write(t_chars[p.t])
        lr_test = LineReader(os.path.join(pdir, "line_body.onnx"), threads=2)
        lr_test.run([np.full((32, 160), 255, np.uint8)])
    print("DISTILL_CLEAN_DONE", out_dir, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--g3f-teacher", required=True)
    ap.add_argument("--g1-teacher", default="none")
    ap.add_argument("--out-prefix", default="g3f")
    ap.add_argument("--ratios", default="p70,p60")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replay", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    ratios = tuple(s.strip() for s in args.ratios.split(",") if s.strip())
    distill_clean(args.data_root, args.prep_pkl, args.out_dir, args.g3f_teacher, args.g1_teacher, ratios, args.steps, args.batch, args.workers, args.replay, args.lr, out_prefix=args.out_prefix)
