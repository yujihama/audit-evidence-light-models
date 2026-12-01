"""第3世代の行読み取りモデルを学習する(GPU)。 usage: python train_line3.py OUT_DIR [STEPS=90000] [BATCH=160] [WIDTH=2.0] [EMB=192]
  第2世代からの変更:
   - 横 2 画素ごとに 1 コマ出す(従来は 4 画素)。細い字が続くと CTC が同じ字を1つに潰していた(366,000 → 36,000)ため。
   - 字種の判定の手前で次元を絞る(約 3600 字種の出力層が計算の半分近くを占めていたため)。
   - 大文字と小文字を区別。番号に O・I・Q を含める。実在の語の出やすさを反映した文字列。細長い書体、白抜き文字。
   - 未ラベルの実物ページの行を、教師(PP-OCRv5 server)の読みを正解代わりにして混ぜる(REAL=0.35。検証データのページは含まない。教師の自信 0.9 以上で、字種の外の字を含まない行だけ)。
  入力 = 高さ 32 の白黒の行画像。ONNX は line.onnx(確率の元)と line_fast.onnx(字種の番号と自信だけ)の2つを書く。"""
import os, pickle, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import ocrsynth as S
from rapidfuzz.distance import Levenshtein
S.set_charset("v3"); NC = len(S.CHARS) + 1; R = os.environ.get("DATA_ROOT", "../data"); REAL = float(os.environ.get("REAL", 0.35)); TS = float(os.environ.get("TS", 0.95)); CONS = os.environ.get("CONS", "1") == "1"   # TS: 教師の読みの自信の下限
from ocr_pipe import crop as pipe_crop, fix_kana
TEACH = pickle.load(open("teach/prep.pkl", "rb")) if os.path.exists("teach/prep.pkl") and REAL > 0 else {}
KEYS = sorted(TEACH); VAL_KEYS = [k for i, k in enumerate(KEYS) if i % 40 == 0]; TR_KEYS = [k for i, k in enumerate(KEYS) if i % 40 != 0]


def ds(i, o, s=(1, 1)): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class T1d(nn.Module):
    def __init__(self, c, k=7): super().__init__(); self.f = nn.Sequential(nn.Conv1d(c, c, k, padding=k // 2, groups=c, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))
    def forward(self, x): return F.relu(x + self.f(x))


class LineNet3(nn.Module):
    def __init__(self, w=2.0, emb=192, nc=None):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(nn.Conv2d(1, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32)), ds(c(32), c(64), (2, 1)), ds(c(64), c(64)), ds(c(64), c(128), (2, 1)), ds(c(128), c(128)), ds(c(128), c(192), (2, 1)),
                                 nn.Conv2d(c(192), c(192), (2, 1), bias=False), nn.BatchNorm2d(c(192)), nn.ReLU(inplace=True))
        self.seq = nn.Sequential(T1d(c(192)), T1d(c(192)), T1d(c(192))); self.emb = nn.Sequential(nn.Conv1d(c(192), emb, 1, bias=False), nn.BatchNorm1d(emb), nn.ReLU(inplace=True)); self.out = nn.Conv1d(emb, nc or NC, 1)

    def forward(self, x):   # x: [B, 1, 32, W](0〜1、白 = 1)→ [B, NC, W/2]
        return self.out(self.emb(self.seq(self.cnn(x).squeeze(2))))


class Fast(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): conf, idx = self.net(x).softmax(1).max(1); return idx, conf


def real_lines(rng, key, n=24, aug=True):
    """実物ページ1枚から、教師の読みが付いた行をいくつか切り出す → [(画像 [32, w], 正解文字列)]"""
    v = TEACH[key]; tm = v.get("tm") if CONS else None; lab_ = lambda t: S.to_label(fix_kana(t))
    ok = [k for k, (s, t) in enumerate(zip(v["s"], v["t"])) if t.strip() and (s >= TS if tm is None else (s >= 0.6 and lab_(t) == lab_(tm[k])))]
    if not ok: return []
    g = cv2.imdecode(np.fromfile(f"{R}/{key[0]}/{key[1]}", np.uint8), cv2.IMREAD_GRAYSCALE); out = []
    for k in (rng.choice(ok, min(n, len(ok)), replace=False) if aug else ok[:n]):
        lab = S.to_label(fix_kana(v["t"][k]))
        if not lab or S.OTHER in lab: continue
        r_ = v["raw"][k]
        if aug and rng.random() < 0.4 and np.linalg.norm(r_[3] - r_[0]) <= 1.5 * np.linalg.norm(r_[1] - r_[0]): q = r_.copy()   # 教師の箱そのまま(緩い)
        else:   # 自作の検出が出す箱の形: インクの外接四角形 + 余白(高さの 0.12、左右は 0.25)
            q = v["q"][k].copy(); e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = np.linalg.norm(e1) + 1e-6; h = np.linalg.norm(e2) + 1e-6; u = e1 / L; w = e2 / h; py = h * (rng.uniform(0.02, 0.3) if aug else 0.12); px = h * (rng.uniform(0.1, 0.5) if aug else 0.25); q = q + np.array([-px * u - py * w, px * u - py * w, px * u + py * w, -px * u + py * w], np.float32)
        if aug: q = q + rng.normal(0, 0.02, (4, 2)).astype(np.float32) * np.linalg.norm(q[3] - q[0])
        a = pipe_crop(g, q)
        if a is None or a.shape[1] > 640 or S.ctc_len(lab) * 2 > a.shape[1] - 2: continue
        if aug and rng.random() < 0.3: a = S.degrade(rng, a, 0.5)
        out.append((a, lab))
    return out


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs=128): self.seed = seed; self.bs = bs
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); buf = []; bk = {}
        while True:
            if TR_KEYS and rng.random() < REAL:
                while not buf: buf = real_lines(rng, TR_KEYS[int(rng.integers(len(TR_KEYS)))])
                it = buf.pop()
            else: it = S.line_sample_v3(rng)
            k = (it[0].shape[1] + 63) // 64; bk.setdefault(k, []).append(it)
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)): yield collate(bk.pop(k))


def collate(b):
    w = max(a.shape[1] for a, _ in b); w = (w + 63) // 64 * 64; x = torch.ones(len(b), 1, 32, w)
    for i, (a, _) in enumerate(b): x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, [l for _, l in b], torch.tensor([a.shape[1] for a, _ in b])


def decode(lg, ws):
    out = []
    for row, w in zip(lg.argmax(1).tolist(), ws.tolist()):
        s = []; p = 0
        for k in row[:(w + 1) // 2 + 1]:
            if k != p and k: s.append(S.CHARS[k - 1])
            p = k
        out.append("".join(s))
    return out


def evaluate(net, val, dev):
    net.eval(); ok = n = ed = nch = 0
    with torch.no_grad():
        for i in range(0, len(val), 150):
            x, labs, ws = collate(val[i:i + 150]); pr = decode(net(x.to(dev)).float(), ws)
            for p, l in zip(pr, labs): ok += p == l; n += 1; ed += Levenshtein.distance(p, l); nch += len(l)
    net.train(); return ok / max(n, 1), ed / max(nch, 1)


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 90000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 160; width = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0; emb = int(sys.argv[5]) if len(sys.argv) > 5 else 192; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(12345); val_s = [S.line_sample_v3(rng) for _ in range(3000)]; val_r = [x for k in VAL_KEYS for x in real_lines(rng, k, 30, aug=False)][:4000]
    open(f"{out}/chars.txt", "w", encoding="utf-8").write(S.CHARS); net = LineNet3(width, emb).to(dev); print("classes", NC, "params", sum(p.numel() for p in net.parameters()), "実物ページ 学習", len(TR_KEYS), "確認用の実物の行", len(val_r), "実物の割合", REAL if TR_KEYS else 0, flush=True)
    if os.environ.get("INIT"):
        sd = torch.load(os.environ["INIT"], map_location=dev)
        if os.environ.get("INIT_CHARS"):
            old = open(os.environ["INIT_CHARS"], encoding="utf-8").read().rstrip("\n"); o2i = {c: i + 1 for i, c in enumerate(old)}; W = net.out.weight.data.clone(); B = net.out.bias.data.clone(); hit = 0
            for j, c in enumerate([None] + list(S.CHARS)):
                i = 0 if j == 0 else o2i.get(c, -1)
                if i >= 0: W[j] = sd["out.weight"][i]; B[j] = sd["out.bias"][i]; hit += 1
            sd["out.weight"] = W; sd["out.bias"] = B; print("字種の対応づけ", hit, "/", NC, flush=True)
        net.load_state_dict(sd); print("init from", os.environ["INIT"], flush=True)
    dl = torch.utils.data.DataLoader(Stream(int(os.environ.get("SEED", 1)), bs), batch_size=None, num_workers=int(os.environ.get("WORKERS", 10)), persistent_workers=True, prefetch_factor=3); torch.backends.cudnn.benchmark = True
    lr = float(os.environ.get("LR", 3e-3)); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, labs, ws) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True); tgt = torch.tensor([S.C2I[c] for l in labs for c in l]); tlen = torch.tensor([len(l) for l in labs])
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        lp = lg.float().log_softmax(1).permute(2, 0, 1); loss = F.ctc_loss(lp, tgt, torch.clamp((ws + 1) // 2, max=lp.shape[0]), tlen, zero_infinity=True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 5000 == 0 or step == steps:
            a1, c1 = evaluate(net, val_s, dev); a2, c2 = evaluate(net, val_r, dev) if val_r else (0, 0); print(f"  合成: 完全一致 {a1:.4f} 字の誤り率 {c1:.4f} | 実物(教師の読みとの一致): 完全一致 {a2:.4f} 字の誤り率 {c2:.4f}", flush=True); torch.save(net.state_dict(), f"{out}/line.pt")
        if step >= steps: break
    net.eval().cpu(); dyn = {"image": {0: "b", 3: "w"}}
    torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{out}/line.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={**dyn, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False)
    torch.onnx.export(Fast(net), torch.ones(1, 1, 32, 320), f"{out}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={**dyn, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    print("LINEDONE", flush=True)
