"""押印の切り出し(S1)と、印影だけにするノイズ除去(S2)を、合成画像で学習する(GPU)。
usage: python train_seal.py s1|s2 OUT_DIR [STEPS] [BATCH]
  S1: ページ(75dpi 相当、カラー)→ 4画素ごとの「印影の領域」の確率。つながった領域を1つの印影として切り出す。
  S2: 印影のまわりの切り抜き(128x128、カラー)→ 印影のインクだけの濃淡画像(下の文字・罫線を消す)。
  どちらも ONNX に書き出す。"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sealsynth as Z
if os.environ.get("SEAL_SYNTH") == "4":   # S1 の 4 版目: 弱かった場面を足した合成ページ(sealsynth4.py)
    import sealsynth4; Z.page_sample = sealsynth4.page_sample


def ds(i, o, s=1): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c): super().__init__(); self.f = ds(c, c)
    def forward(self, x): return x + self.f(x)


def up(x): return F.interpolate(x, scale_factor=2.0, mode="nearest")


class FindNet(nn.Module):   # S1
    def __init__(self):
        super().__init__(); self.s4 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), ds(16, 32, 2), Res(32)); self.s8 = nn.Sequential(ds(32, 64, 2), Res(64), Res(64)); self.s16 = nn.Sequential(ds(64, 96, 2), Res(96), Res(96)); self.s32 = nn.Sequential(ds(96, 128, 2), Res(128))
        self.l32 = nn.Conv2d(128, 96, 1); self.m16 = Res(96); self.l16 = nn.Conv2d(96, 64, 1); self.m8 = Res(64); self.l8 = nn.Conv2d(64, 32, 1); self.m4 = Res(32); self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):   # [B, 3, H, W](0〜1)→ 領域のロジット [B, 1, H/4, W/4]
        f4 = self.s4(x); f8 = self.s8(f4); f16 = self.s16(f8); f32 = self.s32(f16); u = self.m16(f16 + up(self.l32(f32))); u = self.m8(f8 + up(self.l16(u))); u = self.m4(f4 + up(self.l8(u))); return self.out(u)


class CleanNet(nn.Module):   # S2
    def __init__(self):
        super().__init__(); self.e1 = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), Res(16)); self.e2 = nn.Sequential(ds(16, 32, 2), Res(32)); self.e3 = nn.Sequential(ds(32, 64, 2), Res(64), Res(64)); self.e4 = nn.Sequential(ds(64, 96, 2), Res(96), Res(96))
        self.d3 = nn.Sequential(ds(160, 64), Res(64)); self.d2 = nn.Sequential(ds(96, 32), Res(32)); self.d1 = nn.Sequential(ds(48, 16), Res(16)); self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):   # [B, 3, 128, 128] → インクのロジット [B, 1, 128, 128]
        a = self.e1(x); b = self.e2(a); c = self.e3(b); d = self.e4(c); u = self.d3(torch.cat([up(d), c], 1)); u = self.d2(torch.cat([up(u), b], 1)); u = self.d1(torch.cat([up(u), a], 1)); return self.out(u)


class Sig(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(x).sigmoid()


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, mode, seed): self.mode, self.seed = mode, seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            img, t = Z.page_sample(rng) if self.mode == "s1" else Z.crop_sample(rng); yield torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1), torch.from_numpy(t)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12000; bs = int(sys.argv[4]) if len(sys.argv) > 4 else (24 if mode == "s1" else 96); os.makedirs(out, exist_ok=True); dev = "cuda"
    net = (FindNet() if mode == "s1" else CleanNet()).to(dev); net.load_state_dict(torch.load(os.environ["INIT"], map_location=dev)) if os.environ.get("INIT") else None; LR = float(os.environ.get("LR", 3e-3)); print(mode, "params", sum(p.numel() for p in net.parameters()), flush=True); rng = np.random.default_rng(777); val = [(Z.page_sample(rng) if mode == "s1" else Z.crop_sample(rng)) for _ in range(200)]
    dl = torch.utils.data.DataLoader(Stream(mode, 3), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 12)), persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0

    def evaluate():
        net.eval(); inter = uni = 0.0; mae = 0.0
        with torch.no_grad():
            for i in range(0, len(val), 20):
                x = torch.stack([torch.from_numpy(v[0].astype(np.float32) / 255.0).permute(2, 0, 1) for v in val[i:i + 20]]).to(dev); t = torch.stack([torch.from_numpy(np.asarray(v[1])) for v in val[i:i + 20]]).to(dev); p = net(x).float().sigmoid()[:, 0]
                if mode == "s1": ok = t >= 0; inter += ((p > 0.5) & (t == 1) & ok).sum().item(); uni += (((p > 0.5) | (t == 1)) & ok).sum().item()
                else: inter += ((p > 0.5) & (t > 0.5)).sum().item(); uni += ((p > 0.5) | (t > 0.5)).sum().item(); mae += (p - t).abs().mean().item() * len(x)
        net.train(); return inter / max(uni, 1), mae / len(val)
    for step, (x, t) in enumerate(dl, 1):
        x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        lg = lg.float()[:, 0]
        if mode == "s1": ok = t >= 0; loss = F.binary_cross_entropy_with_logits(lg[ok], (t[ok] == 1).float(), pos_weight=torch.tensor(3.0, device=dev))
        else: loss = F.binary_cross_entropy_with_logits(lg, t) + (lg.sigmoid() - t).abs().mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 2000 == 0 or step == steps: iou, mae = evaluate(); print(f"  val IoU {iou:.4f} mae {mae:.4f}", flush=True); torch.save(net.state_dict(), f"{out}/{mode}.pt")
        if step >= steps: break
    net.eval().cpu(); ex = torch.rand(1, 3, 512, 512) if mode == "s1" else torch.rand(1, 3, 128, 128)
    torch.onnx.export(Sig(net), ex, f"{out}/{mode}.onnx", input_names=["image"], output_names=["prob"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "prob": {0: "b", 2: "h2", 3: "w2"}} if mode == "s1" else {"image": {0: "b"}, "prob": {0: "b"}}, opset_version=17, dynamo=False)
    print("SEALDONE", mode, flush=True)
