"""領域特化モデル k1(前後の文脈で読み誤りを直す)を学習する。入力は、読み手 g3f が字ごとに出した候補の上位 4 つと確率。出力は、字ごとの「正しい字」。
  字の入れ替わりだけを直す(字を足したり消したりはしない)。 usage: python train_fix.py DATA_PREFIX OUT_DIR [EPOCHS=6]"""
import glob, os, pickle, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
K = 4


class FixNet(nn.Module):
    def __init__(self, nc, d=256, layers=4):
        super().__init__(); self.emb = nn.Embedding(nc, d); self.inp = nn.Linear(d + K, d); self.pos = nn.Embedding(96, d); self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, d * 2, 0.1, batch_first=True, norm_first=True), layers); self.norm = nn.LayerNorm(d); self.out = nn.Linear(d, nc)

    def forward(self, cand, prob, mask):   # cand [B, L, K] long、prob [B, L, K] 0〜1、mask [B, L] bool(字のある所)→ [B, L, nc]
        h = self.inp(torch.cat([(self.emb(cand) * prob[..., None]).sum(2), prob], 2)) + self.pos(torch.arange(cand.shape[1], device=cand.device).clamp(max=95))[None]
        return self.out(self.norm(self.enc(h, src_key_padding_mask=~mask)))


def collate(rows):
    L = max(len(r[2]) for r in rows); B = len(rows); c = np.zeros((B, L, K), np.int64); p = np.zeros((B, L, K), np.float32); y = np.zeros((B, L), np.int64); m = np.zeros((B, L), bool)
    for i, r in enumerate(rows): n = len(r[2]); c[i, :n] = r[0]; p[i, :n] = r[1].astype(np.float32) / 255; y[i, :n] = r[2]; m[i, :n] = True
    return torch.from_numpy(c), torch.from_numpy(p), torch.from_numpy(y), torch.from_numpy(m)


def batches(rows, bs, rng):
    o = rng.permutation(len(rows)) if rng is not None else np.arange(len(rows)); out = []
    for s in range(0, len(o), bs * 50):
        c = sorted(o[s:s + bs * 50], key=lambda i: len(rows[i][2])); out += [c[k:k + bs] for k in range(0, len(c), bs)]
    return [out[i] for i in rng.permutation(len(out))] if rng is not None else out


@torch.no_grad()
def evaluate(net, rows, dev, ths=(0.5, 0.7, 0.9)):
    """→ 元の字の誤り率、行の誤り率、しきい値ごとの(字の誤り率、行の誤り率、直した数、壊した数)"""
    net.eval(); n = 0; e0 = 0; l0 = 0; nl = 0; st = {t: [0, 0, 0, 0] for t in ths}
    for b in batches(rows, 512, None):
        c, p, y, m = [v.to(dev) for v in collate([rows[i] for i in b])]; pr = net(c, p, m).float().softmax(2); q, a = pr.max(2); base = c[..., 0]; n += int(m.sum()); w0 = (base != y) & m; e0 += int(w0.sum()); l0 += int(w0.any(1).sum()); nl += len(b)
        for t in ths: z = torch.where((q > t) & (a != base), a, base); w = (z != y) & m; s = st[t]; s[0] += int(w.sum()); s[1] += int(w.any(1).sum()); s[2] += int((w0 & ~w).sum()); s[3] += int((~w0 & w).sum())
    net.train(); return f"元: 字の誤り {e0 / n:.4%} 行の誤り {l0 / nl:.2%} | " + " | ".join(f"しきい値 {t}: 字 {s[0] / n:.4%} 行 {s[1] / nl:.2%} 直した {s[2]} 壊した {s[3]}" for t, s in st.items())


if __name__ == "__main__":
    pre, out = sys.argv[1], sys.argv[2]; ep = int(sys.argv[3]) if len(sys.argv) > 3 else 6; os.makedirs(out, exist_ok=True); rows = []
    for f in sorted(glob.glob(pre + ".*.pkl")): rows += [r for r in pickle.load(open(f, "rb")) if 0 < len(r[2]) <= 96]
    chars = open("models/g3f/chars.txt", encoding="utf-8").read().rstrip("\n"); nc = len(chars) + 1; va = rows[-20000:]; tr = rows[:-20000]; va_s = [r for r in va if r[3] == 0]; va_r = [r for r in va if r[3] == 1]; dev = "cuda"; net = FixNet(nc).to(dev); bs = 256; steps = ep * (len(tr) // bs); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps + 10, pct_start=0.05); rng = np.random.default_rng(1)
    print("学習", len(tr), "取り置き 合成", len(va_s), "実物", len(va_r), "パラメータ", sum(p.numel() for p in net.parameters()), flush=True)
    for e in range(ep):
        tot = 0; n = 0
        for b in batches(tr, bs, rng):
            c, p, y, m = [v.to(dev) for v in collate([tr[i] for i in b])]
            with torch.autocast("cuda", dtype=torch.bfloat16): lg = net(c, p, m)
            wrong = (c[..., 0] != y) & m; loss = (F.cross_entropy(lg.float()[m], y[m], reduction="none") * (1 + 4 * wrong[m].float())).mean()   # 読み誤りのある字を重めに
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += float(loss); n += 1
        print(f"ep {e + 1} loss {tot / n:.4f}\n  合成: {evaluate(net, va_s, dev)}\n  実物: {evaluate(net, va_r, dev)}", flush=True); torch.save({"sd": net.state_dict(), "nc": nc}, f"{out}/fix.pt")
    print("FIXTRAIN DONE", flush=True)
