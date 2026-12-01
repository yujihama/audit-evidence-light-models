"""領域特化の読み手 e1(英数字・記号の専門)を学習する。番号・コード・金額・日付など、英数字と記号だけの部分を読む。漢字・かなは □ 1 個にまとめる(読まない)。
  汎用の読み手 g3f から始めて、英数字の行を多く見せて鍛え直す。字種が約 100 に減るので、「1 を ノ と読む」「0 を 。 と読む」のような、日本語の字との取り違えが起きない。
  検証データは使わない。 usage: python train_spec.py OUT_DIR [STEPS=12000] [BATCH=160]"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import train_line3 as T
from rapidfuzz.distance import Levenshtein
S = T.S; V3 = S.CHARS; ASC = "".join(c for c in V3 if (33 <= ord(c) < 127) or c == "¥"); CH = ASC + S.OTHER; C2I = {c: i + 1 for i, c in enumerate(CH)}; NC = len(CH) + 1; AS = set(ASC)


def spec(lab):
    """汎用の正解 → 専門の正解(英数字・記号以外は、続いていても □ 1 個)。"""
    out = []
    for c in lab:
        if c in AS: out.append(c)
        elif not out or out[-1] != S.OTHER: out.append(S.OTHER)
    return "".join(out)


def amount(rng):
    n = int(10 ** rng.uniform(0, 8.5)); k = rng.random(); s = "{:,}".format(n) if rng.random() < 0.8 else str(n)
    if k < 0.2: s = "¥" + s
    elif k < 0.3: s = s + ".{:02d}".format(int(rng.integers(100)))
    elif k < 0.38: s = "-" + s
    elif k < 0.44: s = "(" + s + ")"
    elif k < 0.52: s = "{:.{}f}%".format(rng.uniform(0, 100), int(rng.integers(0, 3)))
    elif k < 0.62: s = "{:.{}f}".format(rng.uniform(0, 1000), int(rng.integers(1, 4)))
    elif k < 0.68: s = "¥" + s + "-"
    return s


def ascii_text(rng):
    k = rng.random()
    if k < 0.40: s = S.ident(rng)
    elif k < 0.60: s = S.code_v3(rng)
    elif k < 0.85: s = amount(rng)
    else: s = " ".join([S.ident(rng) if rng.random() < 0.5 else amount(rng) for _ in range(int(rng.integers(2, 4)))])
    return s[:30]


def sample(rng, buf):
    k = rng.random()
    if T.TR_KEYS and k < 0.35:
        while not buf: buf.extend(T.real_lines(rng, T.TR_KEYS[int(rng.integers(len(T.TR_KEYS)))]))
        a, l = buf.pop()
    elif k < 0.55: a, l = S.line_sample_v3(rng)
    else: a, l = S.line_sample_v3(rng, text=ascii_text(rng))
    return a, spec(l)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs): self.seed = seed; self.bs = bs
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); buf = []; bk = {}
        while True:
            it = sample(rng, buf)
            if not it[1] or S.ctc_len(it[1]) * 2 > it[0].shape[1] - 2: continue
            k = (it[0].shape[1] + 63) // 64; bk.setdefault(k, []).append(it)
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)): yield T.collate(bk.pop(k))


def decode(lg, ws, chars):
    out = []
    for row, w in zip(lg.argmax(1).tolist(), ws.tolist()):
        s = []; p = 0
        for k in row[:(w + 1) // 2 + 1]:
            if k != p and k: s.append(chars[k - 1])
            p = k
        out.append("".join(s))
    return out


def evaluate(net, val, dev, chars, post=lambda s: s):
    net.eval(); ok = n = ed = nch = 0
    with torch.no_grad():
        for i in range(0, len(val), 150):
            x, labs, ws = T.collate(val[i:i + 150])
            for p, l in zip(decode(net(x.to(dev)).float(), ws, chars), labs): p = post(p); ok += p == l; n += 1; ed += Levenshtein.distance(p, l); nch += len(l)
    net.train(); return round(ok / max(n, 1), 4), round(ed / max(nch, 1), 4)


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 160; os.makedirs(out, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(999)
    val_a = [(a, spec(l)) for a, l in (S.line_sample_v3(rng, text=ascii_text(rng)) for _ in range(3000))]; val_r = [(a, spec(l)) for k in T.VAL_KEYS for a, l in T.real_lines(rng, k, 30, aug=False)][:4000]; val_ra = [v for v in val_r if S.OTHER not in v[1]]   # 実物のうち英数字だけの行
    open(f"{out}/chars.txt", "w", encoding="utf-8").write(CH); net = T.LineNet3(2.0, 192, NC).to(dev); sd = torch.load("models/g3f/line.pt", map_location=dev); o2i = {c: i + 1 for i, c in enumerate(V3)}; ix = [0] + [o2i[c] for c in CH]; g3f = T.LineNet3(2.0, 192, len(V3) + 1).to(dev); g3f.load_state_dict(sd)
    print("字種", NC, "確認用: 合成の英数字", len(val_a), "実物", len(val_r), "うち英数字だけ", len(val_ra), flush=True); print("  汎用 g3f(同じ採点): 合成の英数字", evaluate(g3f, val_a, dev, V3, spec), "実物", evaluate(g3f, val_r, dev, V3, spec), "実物の英数字だけ", evaluate(g3f, val_ra, dev, V3, spec), flush=True); del g3f
    sd["out.weight"] = sd["out.weight"][ix].clone(); sd["out.bias"] = sd["out.bias"][ix].clone(); net.load_state_dict(sd)
    dl = torch.utils.data.DataLoader(Stream(7, bs), batch_size=None, num_workers=10, persistent_workers=True, prefetch_factor=3); lr = float(os.environ.get("LR", 1e-3)); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, labs, ws) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True); tgt = torch.tensor([C2I[c] for l in labs for c in l]); tlen = torch.tensor([len(l) for l in labs])
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        lp = lg.float().log_softmax(1).permute(2, 0, 1); loss = F.ctc_loss(lp, tgt, torch.clamp((ws + 1) // 2, max=lp.shape[0]), tlen, zero_infinity=True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 2000 == 0 or step == steps: print("  専門 e1: 合成の英数字", evaluate(net, val_a, dev, CH), "実物", evaluate(net, val_r, dev, CH), "実物の英数字だけ", evaluate(net, val_ra, dev, CH), flush=True); torch.save(net.state_dict(), f"{out}/line.pt")
        if step >= steps: break
    net.eval().cpu(); dyn = {"image": {0: "b", 3: "w"}}
    torch.onnx.export(T.Fast(net), torch.ones(1, 1, 32, 320), f"{out}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={**dyn, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    print("SPECDONE", flush=True); os._exit(0)
