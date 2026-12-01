"""行の「真偽」と「向き」を見る専用の小さなモデル(LineCheck)。読み取りモデルとは別に、行の切り抜きを 3 つに分ける:
    0 = 字(正しい向き) / 1 = 字(上下逆さま) / 2 = 字ではない(裏写りだけ、模様、罫線、ノイズ、2 行にまたがった切り抜き など)
  使いみち: (a) ページの向きを行の多数決で決める (b) 字ではない行を落とす(文字の誤検知を防ぐ) (c) 抽出漏れの候補が本当に字かを確かめる。
usage: python linecheck.py OUT_DIR [STEPS=20000] [BATCH=192] [WIDTH=0.75]   学習データは合成の行 + 未ラベルの実物ページ(検証データは使わない)。ONNX は横 4 画素ごとの 3 分類の点数を返す(行ごとの平均は使う側で取る)。"""
import os, pickle, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import ocrsynth as S, detsynth as D
S.set_charset("v3")
from ocr_pipe import crop as pipe_crop
R = os.environ.get("DATA_ROOT", "../data"); TEACH = pickle.load(open("teach/prep.pkl", "rb")) if os.path.exists("teach/prep.pkl") else {}; KEYS = sorted(TEACH); VAL_KEYS = [k for i, k in enumerate(KEYS) if i % 40 == 0]; TR_KEYS = [k for i, k in enumerate(KEYS) if i % 40 != 0]
SYM = set("0oO8xXzZsSHINl-.,:=+|/\\~ー一・…〃○●□■◇*×")   # 上下を返しても同じに見える字(これだけの行は「逆さま」の例にしない)
SHORT = list("-ー〃○×△●1234567890.,:") + ["--", "---", "〃", "同上", "済", "無", "有", "レ", "✓", "OK", "NG", "0", "00", "1", "10", "11", "12", "円", "個", "式", "本"]


def fit32(a, max_w=512):
    w = int(np.clip(round(a.shape[1] * 32 / max(a.shape[0], 1)), 16, max_w)); return cv2.resize(a, (w, 32), interpolation=cv2.INTER_AREA)


def neg_synth(rng):
    """字ではない切り抜きを合成する。"""
    k = rng.random()
    if k < 0.34:   # 裏写りだけ: 行を左右反転して薄くする
        a, _ = S.line_sample_v3(rng); bg = float(np.median(a)); f = a[:, ::-1].astype(np.float32); f = bg - (bg - f) * rng.uniform(0.08, 0.4); f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.2)) + rng.normal(0, rng.uniform(0, 5), f.shape); return np.clip(f, 0, 255).astype(np.uint8)
    if k < 0.52:   # 2 行にまたがった切り抜き(上の行の下半分と下の行の上半分)
        a, _ = S.line_sample_v3(rng); b, _ = S.line_sample_v3(rng); w = min(a.shape[1], b.shape[1]); c = int(rng.integers(10, 22)); return np.concatenate([a[32 - c:, :w], b[:32 - c, :w]], 0)
    W, H = int(rng.integers(60, 420)), int(rng.integers(14, 60))
    if k < 0.80:   # 写真・図形・署名・バーコード・点線など
        from PIL import Image, ImageDraw
        im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); D.picture(rng, d, (0, 0, W, H), [], None, im)
        if rng.random() < 0.5: S.clutter(rng, d, W, H, 14)
        return fit32(S.degrade(rng, np.asarray(im), 0.8, th=20))
    a = np.full((H, W), 255, np.uint8)   # 白紙・罫線だけ・ノイズ・網点だけ
    if rng.random() < 0.6:
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.6: y = int(rng.integers(0, H)); cv2.line(a, (0, y), (W, y), int(rng.integers(0, 150)), int(rng.integers(1, 3)))
            else: x = int(rng.integers(0, W)); cv2.line(a, (x, 0), (x, H), int(rng.integers(0, 150)), int(rng.integers(1, 3)))
    return fit32(S.degrade(rng, a, 1.0, th=20))


def neg_real(rng):
    """実物ページの、教師がどの行も付けなかった場所の切り抜き。"""
    for _ in range(20):
        key = TR_KEYS[int(rng.integers(len(TR_KEYS)))]; v = TEACH[key]; w, h = v["wh"]; bh = int(rng.integers(14, 44)); bw = int(bh * rng.uniform(1.0, 9)); x = int(rng.integers(0, max(1, w - bw))); y = int(rng.integers(0, max(1, h - bh))); Q = v["raw"]
        if len(Q) and ((Q[:, :, 0].max(1) > x - 4) & (Q[:, :, 0].min(1) < x + bw + 4) & (Q[:, :, 1].max(1) > y - 4) & (Q[:, :, 1].min(1) < y + bh + 4)).any(): continue
        g = cv2.imdecode(np.fromfile(f"{R}/{key[0]}/{key[1]}", np.uint8), cv2.IMREAD_GRAYSCALE); a = pipe_crop(g, [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])
        if a is not None: return a[:, :512]
    return neg_synth(rng)


def pos_real(rng, buf):
    while not buf:
        key = TR_KEYS[int(rng.integers(len(TR_KEYS)))]; v = TEACH[key]; tm = v.get("tm"); ok = [k for k, (s, t) in enumerate(zip(v["s"], v["t"])) if t.strip() and s >= 0.9 and (tm is None or tm[k] == t)]
        if not ok: continue
        g = cv2.imdecode(np.fromfile(f"{R}/{key[0]}/{key[1]}", np.uint8), cv2.IMREAD_GRAYSCALE)
        for k in rng.choice(ok, min(16, len(ok)), replace=False):
            q = v["q"][k].copy(); e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = np.linalg.norm(e1) + 1e-6; h = np.linalg.norm(e2) + 1e-6; u = e1 / L; w = e2 / h; py = h * rng.uniform(0.02, 0.25); px = h * rng.uniform(0.05, 0.4); a = pipe_crop(g, q + np.array([-px * u - py * w, px * u - py * w, px * u + py * w, -px * u + py * w], np.float32))
            if a is not None and a.shape[1] <= 512: buf.append((a, v["t"][k]))
    return buf.pop()


def sample(rng, buf):
    """→ (画像 uint8 [32, w], 0 = 字 / 1 = 逆さまの字 / 2 = 字ではない)"""
    k = rng.random()
    if k < 0.36: a, t = S.line_sample_v3(rng, max_w=512); y = 0
    elif k < 0.44: t = str(rng.choice(SHORT)); a, _ = S.line_sample_v3(rng, max_w=512, text=t); y = 0
    elif k < 0.62 and TR_KEYS: a, t = pos_real(rng, buf); y = 0
    elif k < 0.82 or not TR_KEYS: a = neg_synth(rng); t = ""; y = 2
    else: a = neg_real(rng); t = ""; y = 2
    if a.shape[0] != 32: a = fit32(a)
    if rng.random() < 0.5:
        a = np.ascontiguousarray(a[::-1, ::-1])
        if y == 0 and not all(c in SYM or c.isspace() for c in t): y = 1
    return a[:, :512], y


def ds(i, o, s=(1, 1)): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class LineCheck(nn.Module):
    def __init__(self, w=0.75):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(nn.Conv2d(1, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32), (2, 2)), ds(c(32), c(64)), ds(c(64), c(96), (2, 1)), ds(c(96), c(96)), ds(c(96), c(128), (2, 1)), nn.Conv2d(c(128), c(128), (2, 1), bias=False), nn.BatchNorm2d(c(128)), nn.ReLU(inplace=True))
        self.seq = nn.Sequential(nn.Conv1d(c(128), c(128), 7, padding=3, groups=c(128), bias=False), nn.BatchNorm1d(c(128)), nn.ReLU(inplace=True), nn.Conv1d(c(128), c(128), 1, bias=False), nn.BatchNorm1d(c(128)), nn.ReLU(inplace=True)); self.out = nn.Conv1d(c(128), 3, 1)

    def forward(self, x): return self.out(self.seq(self.cnn(x).squeeze(2)))   # [B, 3, W/4]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); buf = []
        while True: yield sample(rng, buf)


def collate(b):
    w = (max(a.shape[1] for a, _ in b) + 15) // 16 * 16; x = torch.ones(len(b), 1, 32, w)
    for i, (a, _) in enumerate(b): x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, torch.tensor([y for _, y in b]), torch.tensor([a.shape[1] for a, _ in b])


def pooled(lg, ws):   # 行の幅の範囲だけで平均する
    T = lg.shape[2]; m = (torch.arange(T, device=lg.device)[None] < ((ws.to(lg.device) + 3) // 4).clamp(min=1)[:, None]).float(); return (lg * m[:, None]).sum(2) / m.sum(1, keepdim=True)


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 192; width = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(4242); vb = []; val = [sample(rng, vb) for _ in range(4000)]; net = LineCheck(width).to(dev); print("params", sum(p.numel() for p in net.parameters()), "取り置きの内訳", np.bincount([y for _, y in val]).tolist(), flush=True)
    dl = torch.utils.data.DataLoader(Stream(7), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 10)), collate_fn=collate, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, y, ws) in enumerate(dl, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev)
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        loss = F.cross_entropy(pooled(lg.float(), ws), y, label_smoothing=0.03); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 4000 == 0 or step == steps:
            net.eval(); P = []
            with torch.no_grad():
                for i in range(0, len(val), 200): xv, yv, wv = collate(val[i:i + 200]); P.append(pooled(net(xv.to(dev)).float(), wv).argmax(1).cpu())
            P = torch.cat(P).numpy(); Y = np.array([y_ for _, y_ in val]); net.train(); print("  取り置き: 全体の正解率 %.4f | 字を字と判定 %.4f | 字の向きの正解率 %.4f | 字でないものを字でないと判定 %.4f" % ((P == Y).mean(), (P[Y < 2] < 2).mean(), (P[Y < 2] == Y[Y < 2])[P[Y < 2] < 2].mean(), (P[Y == 2] == 2).mean()), flush=True); torch.save(net.state_dict(), f"{out}/check.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{out}/check.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "b", 3: "w"}, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False); print("CHECKDONE", flush=True)
