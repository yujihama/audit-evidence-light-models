"""100% commercial-clean INT8 Quantized Character-Level Bidirectional Transformer Rescorer (rescore_clean).

Designed for safe CPU CTC Top-K candidate rescoring (zero hallucination: selects only among
visually grounded CTC candidates using bidirectional character context).

Usage:
  python commercial_rescore.py OUT_DIR [--chars-from DIR_OR_TXT] [--steps 30000] [--batch 256]
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import ocrsynth as S

_CONF_GROUPS = [
    list("閉開関附団門"),
    list("遮進遊返通道"),
    list("元完冗充先光"),
    list("番書審"),
    list("備御復"),
    list("区画価"),
    list("未末本木"),
    list("低信"),
    list("按接"),
    list("0Oo○"),
    list("B8"),
    list("1IlT7"),
    list("=-ー~"),
    list(",."),
    list("バパハ"),
    list("XK"),
    list("MN"),
    list("PDR"),
]
_CONF_MAP = {}
for grp in _CONF_GROUPS:
    for ch in grp:
        _CONF_MAP[ch] = [c for c in grp if c != ch]


class SelfAttnBlock(nn.Module):
    def __init__(self, d_model=256, nhead=4, dim_ff=768, drop=0.1):
        super().__init__()
        self.nhead = nhead
        self.dhead = d_model // nhead
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x, pad_bias):
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.nhead, self.dhead).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) * (self.dhead ** -0.5)
        att = (att + pad_bias).softmax(dim=-1)
        out = self.drop((att @ v).transpose(1, 2).reshape(B, L, D))
        x = x + self.proj(out)
        return x + self.ff(self.ln2(x))


class CharContextTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([SelfAttnBlock(d_model, nhead, dim_ff) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        B, L = ids.shape
        pos_ids = torch.arange(L, device=ids.device, dtype=torch.long).unsqueeze(0)
        h = self.emb(ids) + self.pos(pos_ids)
        pad_bias = (ids == 0).to(h.dtype)[:, None, None, :] * (-1e4)
        for blk in self.blocks:
            h = blk(h, pad_bias)
        return self.head(self.ln_f(h))


def _synth_text_clean(rng):
    k = rng.random()
    if k < 0.25:
        s = CS.hard_confusion_line(rng, max_chars=72)
    elif k < 0.55:
        s = CS.sentence_clean(rng)
    elif k < 0.80:
        s = CS.rand_line_clean(rng, max_chars=64, p_code=0.40)
    else:
        parts = [CS.jp_word_clean(rng), str(rng.choice(["", ":", "(", " "])), CS.code_clean(rng)]
        if rng.random() < 0.5:
            parts.append(CS.jp_word_clean(rng))
        s = "".join(parts)
    return S.to_label(s)[:112]


def _make_batch(rng, bs, chars, c2i, mask_id, max_len=112):
    seqs = []
    n_c = len(chars)
    while len(seqs) < bs:
        t = _synth_text_clean(rng)
        if len(t) < 4 or S.OTHER in t:
            continue
        ids = [c2i[c] for c in t if c in c2i][:max_len]
        if len(ids) >= 4:
            seqs.append((t[:len(ids)], ids))
    L = max(len(x[1]) for x in seqs)
    inp = np.zeros((bs, L), dtype=np.int64)
    tgt = np.full((bs, L), -100, dtype=np.int64)
    for bi, (txt, ids) in enumerate(seqs):
        n = len(ids)
        inp[bi, :n] = ids
        k_corrupt = max(1, int(round(0.20 * n)))
        pos = rng.choice(n, size=min(n, k_corrupt), replace=False)
        for p in pos:
            tgt[bi, p] = ids[p]
            r = rng.random()
            if r < 0.65:
                inp[bi, p] = mask_id
            elif r < 0.90:
                ch = txt[p]
                nb = [c for c in _CONF_MAP.get(ch, []) if c in c2i]
                inp[bi, p] = c2i[str(rng.choice(nb))] if nb else mask_id
            elif r < 0.95:
                inp[bi, p] = int(rng.integers(1, n_c + 1))
    return torch.from_numpy(inp), torch.from_numpy(tgt)


def train_rescore(out_dir, chars_from=None, steps=30000, bs=256, lr=1e-3):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    if chars_from:
        cpath = os.path.join(chars_from, "chars.txt") if os.path.isdir(chars_from) else chars_from
        chars = open(cpath, encoding="utf-8").read().rstrip("\n")
        S.MODE = "v3"
        S.CHARS = chars
        S.C2I = {c: i + 1 for i, c in enumerate(chars)}
        S.KEEPSET = set(chars) - {S.OTHER}
    else:
        chars = CS.set_clean_charset("clean_v2")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    mask_id = len(chars) + 1
    vocab_size = len(chars) + 2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = CharContextTransformer(vocab_size=vocab_size, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128).to(dev)
    print(f"train_rescore: vocab={vocab_size} params={sum(p.numel() for p in net.parameters())/1e6:.2f}M steps={steps}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 4), pct_start=0.06)
    rng = np.random.default_rng(42)
    rng_val = np.random.default_rng(999)
    val_batches = [_make_batch(rng_val, min(128, bs), chars, c2i, mask_id) for _ in range(min(10, max(2, steps // 100)))]

    t0 = time.time()
    tl = 0.0
    eval_every = min(5000, max(500, steps // 4))
    for step in range(1, steps + 1):
        inp, tgt = _make_batch(rng, bs, chars, c2i, mask_id)
        inp, tgt = inp.to(dev), tgt.to(dev)
        with torch.amp.autocast(dev, dtype=torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16, enabled=(dev == "cuda")):
            lg = net(inp)
            loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        tl += float(loss.item())
        if step % 500 == 0 or step == steps:
            n_ = 500 if step % 500 == 0 else (step % 500)
            print(f"step {step}/{steps} loss={tl / max(n_, 1):.4f} {step / max(time.time() - t0, 1e-6):.1f} it/s", flush=True)
            tl = 0.0
        if step % eval_every == 0 or step == steps:
            net.eval()
            hit = tot = 0
            with torch.no_grad():
                for vx, vy in val_batches:
                    pred = net(vx.to(dev)).argmax(-1).cpu()
                    m = vy != -100
                    hit += int((pred[m] == vy[m]).sum())
                    tot += int(m.sum())
            net.train()
            print(f"  val_mlm_acc={hit / max(tot, 1):.4f} ({hit}/{tot})", flush=True)

    net.cpu().eval()
    fp32_path = os.path.join(out_dir, "rescore_fp32.onnx")
    int8_path = os.path.join(out_dir, "rescore.onnx")
    dummy = torch.randint(1, vocab_size, (2, 24), dtype=torch.long)
    torch.onnx.export(
        net,
        (dummy,),
        fp32_path,
        input_names=["ids"],
        output_names=["logits"],
        dynamic_axes={"ids": {0: "b", 1: "l"}, "logits": {0: "b", 1: "l"}},
        opset_version=17,
        dynamo=False,
    )
    tmp_int8 = os.path.join(out_dir, "rescore.onnx.tmp")
    quantize_dynamic(fp32_path, tmp_int8, weight_type=QuantType.QUInt8)
    os.remove(fp32_path)
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    sess = ort.InferenceSession(tmp_int8, providers=["CPUExecutionProvider"])
    for b_, l_ in ((1, 4), (3, 37)):
        out = sess.run(None, {"ids": np.full((b_, l_), mask_id, dtype=np.int64)})[0]
        assert out.shape == (b_, l_, vocab_size)
    os.replace(tmp_int8, int8_path)
    sz = os.path.getsize(int8_path) / (1024 * 1024)
    print(f"RESCORE_CLEAN_DONE {out_dir} size={sz:.2f}MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--chars-from", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train_rescore(args.out_dir, args.chars_from, args.steps, args.batch, args.lr)
