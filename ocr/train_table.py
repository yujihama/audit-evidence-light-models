"""表の構造のモデル t1 を学習する(GPU)。入力 = 白黒のページ(長辺 1024 前後、0〜1)。出力 = 縦横 1/2 の地図 3 枚: 表の領域 / 行の区切り / 列の区切り(ロジット)。
  学習データは tablesynth.py の合成だけ(検証データなし)。区切りは 1 画素の線なので、線のすぐ隣の画素は損失から外す(1 画素のずれを罰しない)。ONNX に書き出す。
usage: python train_table.py OUT_DIR [STEPS=12000] [BATCH=8]"""
import os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F


def ds(i, o, s=1): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c, d=1): super().__init__(); self.f = nn.Sequential(nn.Conv2d(c, c, 3, 1, d, dilation=d, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
    def forward(self, x): return F.relu(x + self.f(x))


class Strip(nn.Module):
    """行ごと・列ごとに特徴を平均して足し戻す(罫線のない表で、離れた行どうしの字の並びを見るため)"""
    def __init__(self, c): super().__init__(); self.h = nn.Conv2d(c, c, (1, 9), padding=(0, 4), groups=c, bias=False); self.v = nn.Conv2d(c, c, (9, 1), padding=(4, 0), groups=c, bias=False); self.o = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
    def forward(self, x): return F.relu(x + self.o(self.h(x.mean(2, keepdim=True)).expand_as(x) + self.v(x.mean(3, keepdim=True)).expand_as(x)))


def up(x, ref): return F.interpolate(x, size=ref.shape[2:], mode="nearest")


class TableNet(nn.Module):
    def __init__(self):
        super().__init__(); self.s2 = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), ds(16, 24)); self.s4 = nn.Sequential(ds(24, 32, 2), Res(32)); self.s8 = nn.Sequential(ds(32, 64, 2), Res(64), Res(64, 2), Strip(64))
        self.s16 = nn.Sequential(ds(64, 96, 2), Res(96), Res(96, 2), Strip(96)); self.s32 = nn.Sequential(ds(96, 128, 2), Res(128), Res(128, 2), Strip(128))
        self.l32 = nn.Conv2d(128, 96, 1); self.m16 = Res(96); self.l16 = nn.Conv2d(96, 64, 1); self.m8 = nn.Sequential(Res(64), Strip(64)); self.l8 = nn.Conv2d(64, 32, 1); self.m4 = Res(32); self.l4 = nn.Conv2d(32, 24, 1); self.m2 = Res(24); self.out = nn.Conv2d(24, 3, 1)

    def forward(self, x):   # [B, 1, H, W] → [B, 3, H/2, W/2]
        a = self.s2(x); b = self.s4(a); c = self.s8(b); d = self.s16(c); e = self.s32(d)
        u = self.m16(d + up(self.l32(e), d)); u = self.m8(c + up(self.l16(u), c)); u = self.m4(b + up(self.l8(u), b)); u = self.m2(a + up(self.l4(u), a)); return self.out(u)


class Sig(nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return self.n(x).sigmoid()


SZ = 1024


def pad(g, lab):
    """白で 1024 × 1024 に広げる(縦長・横長を同じ大きさにまとめるため)"""
    H, W = g.shape; G = np.full((SZ, SZ), 255, np.uint8); G[:H, :W] = g; L = np.zeros((3, SZ // 2, SZ // 2), np.uint8); L[:, :H // 2, :W // 2] = lab; return G, L


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        import tablesynth as TS
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            try: g, lab, _ = TS.page_sample(rng, int(rng.choice([896, 960, 1024])))
            except Exception: continue   # 描けなかったページは飛ばす
            g, lab = pad(g, lab); yield torch.from_numpy(g)[None].float() / 255.0, torch.from_numpy(lab)


def loss_fn(lg, t):
    t = t.float(); reg = F.binary_cross_entropy_with_logits(lg[:, 0], t[:, 0]); out = reg
    for ch in (1, 2):
        near = F.max_pool2d(t[:, ch:ch + 1], 3, 1, 1)[:, 0]; w = torch.where((near > 0) & (t[:, ch] == 0), 0.0, 1.0); out = out + (F.binary_cross_entropy_with_logits(lg[:, ch], t[:, ch], pos_weight=torch.tensor(6.0, device=lg.device), reduction="none") * w).sum() / w.sum()
    return out


if __name__ == "__main__":
    import tablesynth as TS
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 8; os.makedirs(out, exist_ok=True); dev = "cuda"
    net = TableNet().to(dev); net.load_state_dict(torch.load(os.environ["INIT"], map_location=dev)) if os.environ.get("INIT") else None; LR = float(os.environ.get("LR", 3e-3)); print("params", sum(p.numel() for p in net.parameters()), flush=True); rng = np.random.default_rng(99); val = [pad(*TS.page_sample(rng)[:2]) for _ in range(48)]
    vx = torch.stack([torch.from_numpy(g)[None].float() / 255.0 for g, _ in val]); vt = torch.stack([torch.from_numpy(l) for _, l in val])
    dl = torch.utils.data.DataLoader(Stream(7), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 12)), persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, t) in enumerate(dl, 1):
        x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        loss = loss_fn(lg.float(), t); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sch.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 2000 == 0 or step == steps:
            net.eval()
            with torch.no_grad(): p = torch.cat([net(vx[i:i + 8].to(dev)).sigmoid().cpu() for i in range(0, len(vx), 8)])
            net.train(); r = []
            for ch in range(3):
                pp = p[:, ch] > 0.5; tt = vt[:, ch] > 0
                if ch: tt = F.max_pool2d(tt.float()[:, None], 3, 1, 1)[:, 0] > 0; ppn = F.max_pool2d(pp.float()[:, None], 3, 1, 1)[:, 0] > 0; r.append(((pp & tt).sum().item() / max(pp.sum().item(), 1), (ppn & (vt[:, ch] > 0)).sum().item() / max((vt[:, ch] > 0).sum().item(), 1)))
                else: r.append(((pp & tt).sum().item() / max((pp | tt).sum().item(), 1),))
            print(f"  取り置き: 表の領域 IoU {r[0][0]:.3f} | 行の区切り 適合率 {r[1][0]:.3f} 再現率 {r[1][1]:.3f} | 列の区切り 適合率 {r[2][0]:.3f} 再現率 {r[2][1]:.3f}(1 画素のずれは許す)", flush=True); torch.save(net.state_dict(), f"{out}/t1.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(Sig(net), torch.ones(1, 1, 1024, 704), f"{out}/t1.onnx", input_names=["image"], output_names=["prob"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "prob": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False); print("TABLEDONE", flush=True)
