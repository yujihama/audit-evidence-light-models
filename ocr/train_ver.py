"""「読めたかどうかを当てるモデル」(v1)を学習する。入力は 行の画像 + 主の読み手(g3f)が出した字種の番号と自信(コマごと)。出力は「この行は正しく読めた」確率。
  データは build_ver.py が作った ver/tr.*.pkl(検証データは入っていない)。最後の 1 かたまりを取り置きにして、読み手の自信だけで決める場合と比べる。
usage: python train_ver.py DATA_PREFIX OUT_DIR [EPOCHS]"""
import glob, os, pickle, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def cb(i, o, k=3, s=1): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
def c1(i, o, k=5, d=1): return nn.Sequential(nn.Conv1d(i, o, k, padding=d * (k // 2), dilation=d, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True))


class VerNet(nn.Module):
    def __init__(self, nc, mode="full", two=False):   # mode: full = 画像 + 読み、tok = 読みだけ、img = 画像だけ
        super().__init__(); self.mode = mode; self.two = two
        self.cnn = nn.Sequential(cb(1, 24, 3, 2), cb(24, 48, 3, (2, 1)), cb(48, 64, 3, (2, 1)), cb(64, 96, 3, (2, 1)), nn.Conv2d(96, 96, (2, 1), bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True))   # [B, 1, 32, W] → [B, 96, 1, W/2]
        self.emb = nn.Embedding(nc + 1, 48); d = (96 if mode != "tok" else 0) + (48 + 2 if mode != "img" else 0) + (48 + 3 if two else 0)
        self.seq = nn.Sequential(c1(d, 128), c1(128, 128, 5, 2), c1(128, 128, 5, 4), c1(128, 128)); self.step = nn.Conv1d(128, 1, 1); self.head = nn.Sequential(nn.Linear(128 * 2 + 3 + (2 if two else 0), 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, x, idx, conf, mask, idx2=None, conf2=None, ex=None):   # x [B, 1, 32, W]、idx [B, T] long、conf [B, T] 0〜1、mask [B, T](行のあるコマ = 1)→ 正しく読めた の点数 [B]
        f = []
        if self.mode != "tok": f.append(self.cnn(x).squeeze(2))
        if self.mode != "img": f += [self.emb(idx).transpose(1, 2), conf[:, None], (idx > 0).float()[:, None]]
        if self.two: f += [self.emb(idx2).transpose(1, 2), conf2[:, None], (idx2 > 0).float()[:, None], (idx2 == idx).float()[:, None]]   # 2 人目の読み手の読み(字種の番号は主の読み手のものに合わせてある)
        h = self.seq(torch.cat(f, 1) * mask[:, None]); m = mask[:, None]; n = m.sum(2).clamp(min=1); mean = (h * m).sum(2) / n; mx = (h - (1 - m) * 1e4).max(2)[0]
        s = self.step(h).squeeze(1); smin = (s + (1 - mask) * 1e4).min(1)[0]   # コマごとの「ここは怪しい」点数の最小
        nb = ((idx > 0).float() * mask); cm = (conf * nb).sum(1) / nb.sum(1).clamp(min=1); cmin = (conf + (1 - nb) * 9).min(1)[0].clamp(max=1)
        return self.head(torch.cat([mean, mx, smin[:, None], cm[:, None], cmin[:, None]] + ([ex] if self.two else []), 1)).squeeze(1)


def collate(rows):
    W = (max(r[0].shape[1] for r in rows) + 15) // 16 * 16; T = W // 2; B = len(rows); x = np.ones((B, 1, 32, W), np.float32); idx = np.zeros((B, T), np.int64); cf = np.zeros((B, T), np.float32); mk = np.zeros((B, T), np.float32)
    for i, r in enumerate(rows): a = r[0]; n = min(T, len(r[1])); x[i, 0, :, :a.shape[1]] = a.astype(np.float32) / 255.0; idx[i, :n] = r[1][:n]; cf[i, :n] = r[2][:n].astype(np.float32) / 255.0; mk[i, :n] = 1
    out = [torch.from_numpy(x), torch.from_numpy(idx), torch.from_numpy(cf), torch.from_numpy(mk), torch.tensor([r[3] for r in rows], dtype=torch.float32), torch.tensor([r[4] for r in rows])]
    if len(rows[0]) > 5:   # 2 人目の読み(4 画素に 1 コマ)を、主の読み手のコマ(2 画素に 1 コマ)に合わせて 2 倍に引き伸ばす
        i2 = np.zeros((B, T), np.int64); c2 = np.zeros((B, T), np.float32)
        for i, r in enumerate(rows): a = np.repeat(r[5], 2)[:T]; i2[i, :len(a)] = a; c2[i, :len(a)] = np.repeat(r[6], 2)[:T].astype(np.float32) / 255.0
        out += [torch.from_numpy(i2), torch.from_numpy(c2), torch.tensor([[r[7], r[8]] for r in rows], dtype=torch.float32)]
    return out


class Two:
    """2 人目の読み手の出力を、主の読み手の字種の番号に直し、読みが一致するか・どれだけ似ているかも付ける。"""
    def __init__(self, chars, chars2):
        import wordeval as W
        from rapidfuzz import fuzz
        from ocr_pipe import fix_kana, fix_o0
        self.W = W; self.fuzz = fuzz; self.fix = lambda t: fix_o0(fix_kana(t)); self.chars = chars; self.chars2 = chars2; pos = {c: i + 1 for i, c in enumerate(chars)}; self.map = np.array([0] + [pos.get(c, len(chars) + 1) for c in chars2], np.int16)

    def text(self, idx, chars):
        t = []; p = 0
        for c in idx:
            if c != p and c: t.append(chars[c - 1])
            p = c
        return self.W.norm(self.fix("".join(t)))

    def __call__(self, idx, idx2, cf2):
        a = self.text(idx, self.chars); b = self.text(idx2, self.chars2); return self.map[idx2], cf2, float(a == b), self.fuzz.ratio(a, b) / 100 if (a or b) else 1.0


def batches(rows, bs, rng):
    o = rng.permutation(len(rows)) if rng is not None else np.arange(len(rows)); out = []
    for s in range(0, len(o), bs * 40):
        c = sorted(o[s:s + bs * 40], key=lambda i: rows[i][0].shape[1]); out += [c[k:k + bs] for k in range(0, len(c), bs)]
    if rng is not None: out = [out[i] for i in rng.permutation(len(out))]
    return out


def auc(y, s):   # 正しく読めた行の点数が、誤った行より高い確率
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); p = y.sum(); n = len(y) - p
    return float((r[y > 0].sum() - p * (p + 1) / 2) / max(p * n, 1))


def catch(y, s, rate):   # 点数の低い方から rate の割合を「要確認」にしたとき: (誤りのうち拾えた割合, 残りの行の誤り率)
    k = int(len(s) * rate); o = np.argsort(s, kind="stable"); f = np.zeros(len(s), bool); f[o[:k]] = True; e = y == 0
    return float((f & e).sum() / max(e.sum(), 1)), float(e[~f].mean())


def conf_mean(r): nb = r[1] > 0; return float(r[2][nb].mean()) / 255 if nb.any() else 0.0


@torch.no_grad()
def predict(net, rows, dev, bs=256):
    net.eval(); out = np.zeros(len(rows), np.float32)
    for b in batches(rows, bs, None):
        t = collate([rows[i] for i in b]); out[b] = torch.sigmoid(net(*[v.to(dev) for v in t[:4] + t[6:]])).float().cpu().numpy()
    return out


if __name__ == "__main__":
    pre, out = sys.argv[1], sys.argv[2]; ep = int(sys.argv[3]) if len(sys.argv) > 3 else 8; mode = os.environ.get("MODE", "full"); os.makedirs(out, exist_ok=True); fs = sorted(glob.glob(pre + ".*.pkl"), key=lambda f: int(f.split(".")[-2])); rows = []
    two = os.environ.get("TWO") == "1"; HERE = os.path.dirname(os.path.abspath(__file__)); rc = lambda m: open(os.path.join(HERE, "models", m, "chars.txt"), encoding="utf-8").read().rstrip("\n"); tw = Two(rc("g3f"), rc("g1")) if two else None
    for f in fs:
        part = pickle.load(open(f, "rb"))
        if two: g = pickle.load(open(f.replace("tr.", "g1."), "rb")); part = [r + tw(r[1], i2, c2) for r, (i2, c2) in zip(part, g)]
        rows += part
    nv = 20000; va = rows[-nv:]; tr = rows[:-nv]; nc = len(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "g3f", "chars.txt"), encoding="utf-8").read().rstrip("\n")) + 1
    print("学習", len(tr), "取り置き", len(va), "正しく読めた割合", round(float(np.mean([r[3] for r in tr])), 3), flush=True)
    dev = "cuda"; net = VerNet(nc, mode, two).to(dev); bs = 128; steps = ep * (len(tr) // bs); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 10, pct_start=0.05); rng = np.random.default_rng(1); it = 0
    yv = np.array([r[3] for r in va]); sv = np.array([r[4] for r in va]); print("2 人目と食い違い(取り置き): 要確認", round(float(np.mean([r[7] == 0 for r in va])), 3), "誤りのうち拾える", round(float(np.mean([r[7] == 0 for r in va if r[3] == 0])), 3), flush=True) if two else None; base = np.array([conf_mean(r) for r in va]); print("基準(読み手の自信の平均): AUC", round(auc(yv, base), 4), "| 要確認 10%:", [round(v, 4) for v in catch(yv, base, 0.1)], "| 20%:", [round(v, 4) for v in catch(yv, base, 0.2)], flush=True)
    for e in range(ep):
        net.train(); tot = 0; n = 0
        for b in batches(tr, bs, rng):
            if len(b) < 2: continue
            t = collate([tr[i] for i in b]); y = t[4]
            with torch.autocast("cuda", dtype=torch.bfloat16): lg = net(*[v.to(dev) for v in t[:4] + t[6:]])
            loss = F.binary_cross_entropy_with_logits(lg.float(), y.to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step(); tot += float(loss); n += 1; it += 1
        p = predict(net, va, dev); m = lambda k: (sv == k) if k >= 0 else np.ones(len(sv), bool)
        print(f"ep {e + 1} loss {tot / n:.4f} | 取り置き AUC {auc(yv, p):.4f} (基準 {auc(yv, base):.4f}) | 要確認 10%: {[round(v, 4) for v in catch(yv, p, 0.1)]} 20%: {[round(v, 4) for v in catch(yv, p, 0.2)]} | 種類ごとの AUC(印字, 手書き風, 実物): {[(round(auc(yv[m(k)], p[m(k)]), 4), round(auc(yv[m(k)], base[m(k)]), 4)) for k in (0, 1, 4)]}", flush=True)
        torch.save({"sd": net.state_dict(), "nc": nc, "mode": mode, "two": two}, f"{out}/ver.pt")
    print("VERTRAIN DONE", flush=True)
