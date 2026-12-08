"""100% commercial-clean ASCII/Number/Code/Symbol Specialist Reader (code_clean).

Trains a compact LineNetCleanV2 dedicated exclusively to ~110 alphanumeric, numeric,
punctuation, unit, and audit-code characters (no 3,500+ Kanji softmax competition),
dramatically sharpening 0/O, B/8, 1/I/T, =/-, _ , ,/. , and protocol/IP codes.

Usage:
  python commercial_code.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--steps 28000] [--batch 192] [--workers 6]
"""
import argparse
import copy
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
import commercial_line as CL
import commercial_ver as CV
import ocrsynth as S
from ocr_pipe import LineReader

_CODE_RAW = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "-_=+.,:;/%$#@&*()[]{}<>~|!?'\"¥→○×△▲〒・※年月日第号件個式台名回度分秒円"
)
CODE_CHARS = "".join(dict.fromkeys(_CODE_RAW)) + S.OTHER


def set_code_charset():
    S.MODE = "v3"
    S.CHARS = CODE_CHARS
    S.C2I = {c: i + 1 for i, c in enumerate(CODE_CHARS)}
    S.KEEPSET = set(CODE_CHARS) - {S.OTHER}
    return CODE_CHARS


def code_synth_text(rng, max_chars=48):
    k = rng.random()
    if k < 0.25:
        s = " ".join(CS.ident_o0(rng) for _ in range(int(rng.integers(1, 4))))
    elif k < 0.45:
        s = str(rng.choice(CS._CONF_CODE))
        if rng.random() < 0.45:
            s = s + str(rng.choice([" ", " / ", ", ", ":"])) + str(rng.choice(CS._CONF_CODE))
    elif k < 0.65:
        cset = list("0123456789OBITXKMNPDB800-_=/.,:()")
        p1 = "".join(rng.choice(list("ABCDFGHIKMNOPRSTVWXYZ018"), int(rng.integers(2, 6))))
        sep = str(rng.choice(["_", "-", "=", ":", "/", "."]))
        p2 = "".join(rng.choice(cset, int(rng.integers(2, 10))))
        s = f"{p1}{sep}{p2}"
    elif k < 0.80:
        m = rng.random()
        if m < 0.30:
            s = f"{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}:{int(rng.integers(0, 60)):02d}"
        elif m < 0.55:
            s = f"{int(rng.choice([10, 172, 192]))}.{int(rng.integers(0, 256))}.{int(rng.integers(0, 256))}.{int(rng.integers(0, 256))}/{int(rng.choice([8, 16, 24, 32]))}"
        elif m < 0.80:
            v = int(rng.integers(0, 999999))
            s = str(rng.choice(["¥{:,}", "{:,}円", "{:,}", "{:,}.00", "-{:,}"])).format(v)
        else:
            s = f"{int(rng.integers(1, 999))}" if rng.random() < 0.6 else str(rng.choice(["-", "--", "0", "0.0", "1/3", "100%", "OK", "NG"]))
    else:
        s = CS.code_clean(rng)
    lab = S.to_label(s)
    if S.OTHER in lab or not lab:
        s = CS.ident_o0(rng)
    return s[:max_chars]


class CodeLineStream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs, data_root, prep_pkl, real_frac=0.22, hard_frac=0.14):
        self.seed = seed
        self.bs = bs
        self.data_root = data_root
        self.prep_pkl = prep_pkl
        self.real_frac = real_frac
        self.hard_frac = hard_frac

    def __iter__(self):
        CS.verify_clean_lineage()
        set_code_charset()
        teach, keys = CL.load_teach_clean(self.prep_pkl)
        tr_keys = [k for i, k in enumerate(keys) if i % 40 != 0]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        buf = []
        bk = {}
        while True:
            r = rng.random()
            if tr_keys and r < self.real_frac:
                tries = 0
                while not buf and tries < 10:
                    buf = CL.real_lines_clean(rng, teach, tr_keys[int(rng.integers(len(tr_keys)))], self.data_root, stride=2, max_w=768)
                    tries += 1
                if buf:
                    it = buf.pop()
                else:
                    txt = code_synth_text(rng)
                    it = CS.line_sample_clean(rng, text=txt, max_w=768, p_lowres=0.25, p_o0_font=0.75)
            elif r < self.real_frac + self.hard_frac:
                txt = code_synth_text(rng)
                a, lab = CS.line_sample_clean(rng, text=txt, max_w=768, p_lowres=0.25, p_o0_font=0.75)
                if lab and S.OTHER not in lab:
                    f = cv2.GaussianBlur(a.astype(np.float32), (0, 0), rng.uniform(0.5, 1.3))
                    it = (np.clip(f, 0, 255).astype(np.uint8), lab)
                else:
                    continue
            else:
                txt = code_synth_text(rng)
                it = CS.line_sample_clean(rng, text=txt, max_w=768, p_lowres=0.25, p_o0_font=0.75)
            if not it[1] or S.OTHER in it[1] or S.ctc_len(it[1]) * 2 > it[0].shape[1] - 2:
                continue
            k = (it[0].shape[1] + 63) // 64
            bk.setdefault(k, []).append(it)
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)):
                yield CL.collate(bk.pop(k))


def train_code(data_root, prep_pkl, out_dir, steps=28000, bs=192, lr=3e-3, workers=6, replay=2):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    chars = set_code_charset()
    nc = len(chars) + 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = (dev == "cuda")

    net = CL.LineNetCleanV2(1.5, emb=128, nc=nc, dilations=(1, 2, 4, 8, 1)).to(dev)
    rng = np.random.default_rng(77)
    val = [CS.line_sample_clean(rng, text=code_synth_text(rng), max_w=768, p_lowres=0.25, p_o0_font=0.75) for _ in range(min(1000, max(120, steps)))]
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    print(f"train_code: classes={nc} params={sum(p.numel() for p in net.parameters())} steps={steps}", flush=True)

    dl = torch.utils.data.DataLoader(
        CodeLineStream(3, bs, data_root, prep_pkl),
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
    pool = []
    rngp = np.random.default_rng(19)
    tl = 0.0
    eval_every = min(4000, max(400, steps // 4))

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
        in_len = torch.clamp((ws + 1) // 2, max=lp.shape[0])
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
            print(f"step {step} loss {tl / max(n_, 1):.4f} {step / max(time.time() - t0, 1e-6):.1f} it/s", flush=True)
            tl = 0.0
        if step % eval_every == 0 or step == steps:
            acc, cer = CL.evaluate(ema, val, dev, chars, stride=2)
            print(f"  val_code_ema={acc:.4f} cer={cer:.4f}", flush=True)

    torch.save(ema.state_dict(), os.path.join(out_dir, "line.pt"))
    export_net = copy.deepcopy(ema).cpu().float().eval()
    # Export small code model directly using sparse BodyWrap (with pass-through gate trained on val/syn)
    crops = [a for a, _ in val[:min(len(val), 400)]]
    X, Y = [], []
    export_net.to(dev)
    with torch.no_grad():
        for i in range(0, len(crops), 64):
            x, _, ws = CL.collate([(a, "") for a in crops[i:i + 64]])
            f = export_net.feat(x.to(dev))
            nb = export_net.out(f).argmax(1) > 0
            Tn = f.shape[2]
            for k, wd in enumerate(ws.tolist()):
                n = min(Tn, (wd + 1) // 2 + 1)
                X.append(f[k, :, :n].T.cpu())
                Y.append(nb[k, :n].cpu())
    export_net.cpu()
    X = torch.cat(X); Y = torch.cat(Y).float()
    gate = nn.Sequential(nn.Conv1d(128, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1)).to(dev)
    gopt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4)
    Xt, Yt = X.to(dev), Y.to(dev)
    gsteps = 1500 if steps >= 1000 else 150
    for _ in range(gsteps):
        idx = torch.randint(0, len(Xt), (min(4096, len(Xt)),), device=dev)
        l = F.binary_cross_entropy_with_logits(gate(Xt[idx].T[None])[0, 0], Yt[idx], pos_weight=torch.tensor(8.0, device=dev))
        gopt.zero_grad(); l.backward(); gopt.step()
    gate.cpu().eval()
    with torch.no_grad():
        zv = gate(X.T[None])[0, 0].numpy()
    yv = Y.numpy() > 0
    tau = float(np.quantile(zv[yv], 0.0001)) - 0.5 if yv.any() else 0.0
    torch.onnx.export(
        CL.BodyWrap(export_net, gate),
        torch.ones(1, 1, 32, 320),
        os.path.join(out_dir, "line_body.onnx"),
        input_names=["image"],
        output_names=["emb", "zb"],
        dynamic_axes={"image": {0: "b", 3: "w"}, "emb": {0: "b", 2: "t"}, "zb": {0: "b", 1: "t"}},
        opset_version=17,
        dynamo=False,
    )
    np.savez(
        os.path.join(out_dir, "line_head.npz"),
        W=export_net.out.weight[:, :, 0].detach().numpy().astype(np.float32),
        b=export_net.out.bias.detach().numpy().astype(np.float32),
        tau=np.float32(tau),
    )
    lr_chk = LineReader(os.path.join(out_dir, "line_body.onnx"), threads=2)
    lr_chk.run([np.full((32, 160), 255, np.uint8)])
    print("CODE_CLEAN_DONE", out_dir, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--steps", type=int, default=28000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--replay", type=int, default=2)
    args = ap.parse_args()
    train_code(args.data_root, args.prep_pkl, args.out_dir, args.steps, args.batch, args.lr, args.workers, args.replay)
