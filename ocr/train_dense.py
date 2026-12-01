"""B: ページ画像をそのまま入れて、「どこに・どの字があるか」の地図を1回の計算で出すモデルを、合成のページ片で学習する(GPU)。
usage: python train_dense.py OUT_DIR [STEPS=20000] [BATCH=48] [WIDTH=1.0]
  行の位置を探す処理も、行ごとの読み取りも無い。出力 = 4画素ごとのマスに、字種(59 種 + 背景)と字の大きさ。
  問いの文字列との照合は、この地図に対して行う(dense_decode.py)。ONNX に書き出す(入力の縦横は可変、16 の倍数)。"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import ocrsynth as S
from dense_decode import decode_map, lines_text

NC = len(S.CHARS) + 1


def ds(i, o, s=1): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c): super().__init__(); self.f = ds(c, c)
    def forward(self, x): return x + self.f(x)


class PageNet(nn.Module):
    def __init__(self, w=1.0):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8)
        self.s4 = nn.Sequential(nn.Conv2d(1, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32), 2), Res(c(32)))
        self.s8 = nn.Sequential(ds(c(32), c(96), 2), Res(c(96)), Res(c(96)), Res(c(96)), Res(c(96)))
        self.s16 = nn.Sequential(ds(c(96), c(128), 2), Res(c(128)), Res(c(128)), nn.Conv2d(c(128), c(96), 1, bias=False), nn.BatchNorm2d(c(96)))
        self.m8 = Res(c(96)); self.up = nn.Sequential(ds(c(96) + c(32), c(64)), Res(c(64))); self.cls = nn.Conv2d(c(64), NC, 1); self.size = nn.Conv2d(c(64), 1, 1)

    def forward(self, x):   # x: [B, 1, H, W](0〜1)→ 字種 [B, NC, H/4, W/4]、大きさ [B, 1, H/4, W/4]
        f4 = self.s4(x); f8 = self.s8(f4); f8 = self.m8(f8 + F.interpolate(self.s16(f8), scale_factor=2.0, mode="nearest")); u = self.up(torch.cat([F.interpolate(f8, scale_factor=2.0, mode="nearest"), f4], 1))
        return self.cls(u), self.size(u)


class Export(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): lg, sz = self.net(x); return torch.cat([lg.softmax(1), sz], 1)   # [B, NC + 1, H/4, W/4]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True: a, c, s = S.patch_sample(rng); yield torch.from_numpy(a.astype(np.float32) / 255.0)[None], torch.from_numpy(c), torch.from_numpy(s)


def evaluate(net, val, dev):
    """合成の取り置き: パッチに完全に入っている「読ませたい文字列」が、復元した文字に含まれる割合。"""
    net.eval(); ok = n = 0; ex = Export(net)
    with torch.no_grad():
        for a, _, _, texts in val:
            m = ex(torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(dev))[0].float().cpu().numpy(); t = "".join(lines_text(decode_map(m))).replace(" ", "")
            for s, inside in texts:
                lab = S.to_label(s).strip(S.OTHER)
                if inside and len(lab) >= 4 and S.OTHER not in lab: n += 1; ok += lab in t
    net.train(); return ok / max(n, 1), n


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 48; width = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(54321); val = [S.patch_sample(rng, with_text=True) for _ in range(300)]
    net = PageNet(width).to(dev); print("params", sum(p.numel() for p in net.parameters()), flush=True)
    dl = torch.utils.data.DataLoader(Stream(2), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 12)), persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, c, s) in enumerate(dl, 1):
        x, c, s = x.to(dev, non_blocking=True), c.to(dev, non_blocking=True), s.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): lg, sz = net(x)
        ce = F.cross_entropy(lg.float(), c, ignore_index=-1, reduction="none"); pos = c > 0; bg = c == 0
        loss = ce[pos].mean() + ce[bg].mean() * 4 + F.l1_loss(sz.float()[:, 0][pos], s[pos])   # 字のあるマスと背景のマスを別々に平均する(背景が大多数なので)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 2500 == 0 or step == steps: acc, n = evaluate(net, val, dev); print(f"  val strings found {acc:.4f} (n={n})", flush=True); torch.save(net.state_dict(), f"{out}/dense.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(Export(net), torch.ones(1, 1, 384, 512), f"{out}/dense.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h4", 3: "w4"}}, opset_version=17, dynamo=False)
    print("DENSEDONE", flush=True)
