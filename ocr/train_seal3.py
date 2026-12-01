"""押印の真偽を見るモデル(S3)を学習する(GPU)。 usage: python train_seal3.py OUT_DIR NEG.npy [STEPS=12000] [BATCH=128]
  入力 = 探すモデルが切り出した候補(128×128、カラー)。出力 = 「印影が写っている」確率。探すモデル(S1)・きれいにするモデル(S2)とは別の目で確かめる役。
  学習データ = 合成の切り抜き(印影あり / 印影なし: 赤い文字、赤い丸や下線、罫線など)+ 実物ページで S1 が誤って拾った候補(seal_neg.py。印影なしとして使う)。
  印影あり = 切り抜きの中に印影のインクが一定以上ある(端に少しかかっただけのものは「なし」)。"""
import os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import sealsynth as Z
import ocrsynth   # 高性能コアへの固定
GRAY = os.environ.get("GRAY") == "1"; PASTE = float(os.environ.get("PASTE", 0.5))   # 4 回目(s3d): 実物の切り抜き(印影を押したものも、押していないものも)を白黒・二値・暗い写りにする。白黒でスキャンされたページの押印を落とさないため


def to_gray(rng, a):
    g = a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32); k = rng.random()
    if k < 0.25: g = cv2.GaussianBlur(np.where(g > rng.uniform(110, 190), 255.0, 0.0).astype(np.float32), (0, 0), rng.uniform(0.3, 0.8))   # 二値(FAX・白黒コピー)
    elif k < 0.45: g = g * rng.uniform(0.55, 0.9) + rng.normal(0, rng.uniform(1, 6), g.shape)   # 暗い写り
    elif k < 0.6: g = 255 - (255 - g) * rng.uniform(0.45, 0.8)   # 薄い
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


PALE = os.environ.get("PALE") == "1"   # 3 回目(s3c): 薄い印影と色つきの紙を「印影あり」の例に足す


def ds(i, o, s=1): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


RES = int(os.environ.get("RES", 128)); WIDTH = int(os.environ.get("WIDTH", 1))   # 5 回目(s3e、見極め用): RES=160、WIDTH=3


ROT = float(os.environ.get("ROT", 0)); CLEAN = float(os.environ.get("CLEAN", 0)); SPECK = float(os.environ.get("SPECK", 0))   # 6 回目(s3f)


def _make_clean():
    """sealsynth.render_seal から、かすれ・むらを付ける部分だけを外した版を作る。"""
    import inspect
    src = inspect.getsource(Z.render_seal); i = src.index("    # かすれ・むら"); j = src.index("    return a, (r > 0.5), ink_color(rng)")
    src = src[:i] + "    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.7)) * rng.uniform(0.8, 1.0)\n" + src[j:]; ns = dict(vars(Z)); exec(src.replace("def render_seal(", "def render_clean("), ns); return ns["render_clean"]


render_clean = _make_clean()


def speckle(rng, S):
    """ごみの点が散った白黒スキャンの紙(何も無い、または罫線や字が少しある)。uint8 [S, S, 3]"""
    g = np.full((S, S), rng.uniform(205, 250), np.float32)
    for _ in range(int(rng.choice([0, 0, 1, 1, 2, 3]))):   # 罫線
        v = float(rng.uniform(0, 90)); k = int(rng.integers(0, S)); w = int(rng.integers(1, 4))
        if rng.random() < 0.6: g[k:k + w, int(rng.integers(0, S // 2)):] = v
        else: g[:, k:k + w] = v
    if rng.random() < 0.35: a = Z._text_alpha(rng, Z.S.rand_line(rng, int(rng.integers(2, 8))), rng.uniform(10, 34)); x, y = int(rng.integers(-20, S - 20)), int(rng.integers(0, S - 10)); h, w = a.shape; xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, S), min(y + h, S); g[ya:yb, xa:xb] *= (1 - a[ya - y:yb - y, xa - x:xb - x]) if xa < xb and ya < yb else 1
    for _ in range(int(rng.integers(5, 70))): cv2.circle(g, (int(rng.integers(0, S)), int(rng.integers(0, S))), int(rng.choice([0, 0, 1, 1, 2, 3])), float(rng.uniform(40, 215)), -1, cv2.LINE_AA)   # ごみの点
    g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.6)) + rng.normal(0, rng.uniform(0.5, 4), g.shape)
    if rng.random() < 0.25: g = np.where(g > rng.uniform(140, 200), 255.0, 0.0)   # 二値
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


class SealCheck(nn.Module):
    def __init__(self, w=1):
        super().__init__(); c = lambda n: n * w; deep = [ds(c(128), c(128)), ds(c(128), c(128))] if w > 1 else []
        self.f = nn.Sequential(nn.Conv2d(3, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32), 2), ds(c(32), c(48)), ds(c(48), c(64), 2), ds(c(64), c(64)), ds(c(64), c(96), 2), ds(c(96), c(96)), ds(c(96), c(128), 2), *deep); self.out = nn.Linear(c(128), 1)
    def forward(self, x): return self.out(self.f(x).mean((2, 3)))[:, 0]   # x: [B, 3, 128, 128](0〜1)→ ロジット


class Sig(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(x).sigmoid()


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, neg): self.seed = seed; self.neg = neg
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); neg = np.load(self.neg, mmap_mode="r"); n = len(neg) - len(neg) // 10
        while True:
            real = rng.random() < 0.7
            if real:
                a = speckle(rng, RES) if rng.random() < SPECK else np.array(neg[int(rng.integers(n))]); y = 0.0
                if rng.random() < ROT: a = np.ascontiguousarray(np.rot90(a, int(rng.integers(1, 4))))   # 上下逆・横倒しのページ
                if rng.random() < 0.5: a = a[:, ::-1]
                if rng.random() < 0.5: s = rng.uniform(0.8, 1.0); k = int(RES * s); x0, y0 = int(rng.integers(0, RES + 1 - k)), int(rng.integers(0, RES + 1 - k)); a = cv2.resize(np.ascontiguousarray(a[y0:y0 + k, x0:x0 + k]), (RES, RES), interpolation=cv2.INTER_LINEAR)
                if rng.random() < PASTE:   # 実物の切り抜きに合成の印影を押す → 印影あり
                    sd = int(rng.uniform(140, 320)); page = cv2.resize(np.ascontiguousarray(a), (sd, sd), interpolation=cv2.INTER_LINEAR).astype(np.float32); cl = rng.random() < CLEAN; im, _, col = (render_clean if cl else Z.render_seal)(rng, scale=rng.uniform(0.8, 1.2)); col = (float(rng.uniform(5, 60)),) * 3 if cl and rng.random() < 0.3 else col; im = im * (rng.uniform(0.3, 0.65) if PALE and rng.random() < 0.35 else 1.0); page = page * ((np.array([[255, 250, 232], [252, 236, 236], [222, 214, 196]][int(rng.integers(0, 3))], np.float32) / 255.0) * rng.uniform(0.75, 1.0) if PALE and rng.random() < 0.3 else 1.0); x = (sd - im.shape[1]) // 2 + int(rng.uniform(-0.2, 0.2) * sd); y_ = (sd - im.shape[0]) // 2 + int(rng.uniform(-0.2, 0.2) * sd); Z.stamp(page, im, col, x, y_)
                    xa, ya, xb, yb = max(x, 0), max(y_, 0), min(x + im.shape[1], sd), min(y_ + im.shape[0], sd); vis = float(im[ya - y_:yb - y_, xa - x:xb - x].sum()) / max(float(im.sum()), 1e-6) if xa < xb and ya < yb else 0.0
                    if vis < 0.5: continue   # ほとんど枠の外に出た印影は使わない
                    a = cv2.resize(np.clip(page, 0, 255).astype(np.uint8), (RES, RES), interpolation=cv2.INTER_AREA); y = 1.0
            else: a, t = Z.crop_sample(rng, RES); m = float((t > 0.3).mean()); y = 1.0 if m >= 0.012 else 0.0 if m < 0.002 else -1.0   # 中間(端に少しかかっただけ)は学習に使わない
            if y < 0: continue
            if GRAY and real and rng.random() < 0.55: a = to_gray(rng, a)
            yield torch.from_numpy(np.ascontiguousarray(a).astype(np.float32).transpose(2, 0, 1) / 255.0), torch.tensor(y)


if __name__ == "__main__":
    out, negf = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12000; bs = int(sys.argv[4]) if len(sys.argv) > 4 else 128; os.makedirs(out, exist_ok=True); dev = "cuda"; neg = np.load(negf, mmap_mode="r"); nv = len(neg) // 10
    rng = np.random.default_rng(99); vs = [Z.crop_sample(rng, RES) for _ in range(1200)]; vs = [(a, float((t > 0.3).mean())) for a, t in vs]; vx = torch.from_numpy(np.stack([a for a, m in vs if m >= 0.012 or m < 0.002] + [np.array(neg[len(neg) - nv + i]) for i in range(nv)]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0); vy = np.array([1 if m >= 0.012 else 0 for a, m in vs if m >= 0.012 or m < 0.002] + [0] * nv); vr = np.array([0] * (len(vy) - nv) + [1] * nv)
    net = SealCheck(WIDTH).to(dev); print("params", sum(p.numel() for p in net.parameters()), "実物の誤検出の例", len(neg), "取り置き: 合成の印影あり", int(vy.sum()), "合成のなし", int(((vy == 0) & (vr == 0)).sum()), "実物のなし", nv, flush=True)
    dl = torch.utils.data.DataLoader(Stream(5, negf), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 10)), persistent_workers=True, prefetch_factor=4); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05); t0 = time.time(); tl = 0.0
    for step, (x, y) in enumerate(dl, 1):
        loss = F.binary_cross_entropy_with_logits(net(x.to(dev)), y.to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 3000 == 0 or step == steps:
            net.eval()
            with torch.no_grad(): p = torch.cat([net(vx[i:i + 256].to(dev)).sigmoid().cpu() for i in range(0, len(vx), 256)]).numpy()
            net.train(); print("  取り置き(しきい値 0.5): 合成の印影ありを通す %.4f | 合成の印影なしを落とす %.4f | 実物の誤検出を落とす %.4f" % ((p[vy == 1] >= 0.5).mean(), (p[(vy == 0) & (vr == 0)] < 0.5).mean(), (p[vr == 1] < 0.5).mean()), flush=True); torch.save(net.state_dict(), f"{out}/s3.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(Sig(net), torch.ones(1, 3, RES, RES), f"{out}/s3.onnx", input_names=["image"], output_names=["p"], dynamic_axes={"image": {0: "b"}, "p": {0: "b"}}, opset_version=17, dynamo=False); print("S3DONE", flush=True)
