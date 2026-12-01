"""A: 数字・番号に特化した行の読み取りモデルを、合成の行画像で学習する(GPU)。
usage: python train_line.py OUT_DIR [STEPS=30000] [BATCH=192] [WIDTH=1.0]
  環境変数 CHARSET=full で汎用(かな・漢字・人名の字も読む。約 3300 字種)、DEEP=1 で層を足す。字種の一覧は OUT_DIR/chars.txt に書く。
  入力 = 高さ 32 の白黒の行画像(幅は可変)。出力 = 横4画素ごとの字種(59 種 + 空白)。CTC で学習。
  小さな分離畳み込みだけで作る(1行あたりの計算量を、ページ分類モデルの 1/10 程度に抑える)。ONNX に書き出す。"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import ocrsynth as S
from rapidfuzz.distance import Levenshtein

S.set_charset(os.environ.get("CHARSET", "digit")); NC = len(S.CHARS) + 1; DEEP = os.environ.get("DEEP") == "1"   # ワーカー側でも同じ字種になるよう、読み込み時に切り替える


def ds(i, o, s=(1, 1)): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class T1d(nn.Module):
    def __init__(self, c, k=5): super().__init__(); self.f = nn.Sequential(nn.Conv1d(c, c, k, padding=k // 2, groups=c, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))
    def forward(self, x): return F.relu(x + self.f(x))


class LineNet(nn.Module):
    def __init__(self, w=1.0):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(nn.Conv2d(1, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32)), ds(c(32), c(64), (2, 2)), ds(c(64), c(64)), *([ds(c(64), c(64))] if DEEP else []), ds(c(64), c(128), (2, 1)), ds(c(128), c(128)), *([ds(c(128), c(128))] if DEEP else []), ds(c(128), c(192), (2, 1)),
                                 nn.Conv2d(c(192), c(192), (2, 1), bias=False), nn.BatchNorm2d(c(192)), nn.ReLU(inplace=True))
        self.seq = nn.Sequential(T1d(c(192)), T1d(c(192)), *([T1d(c(192))] if DEEP else [])); self.out = nn.Conv1d(c(192), NC, 1)

    def forward(self, x):   # x: [B, 1, 32, W](0〜1、白 = 1)→ [B, NC, W/4]
        return self.out(self.seq(self.cnn(x).squeeze(2)))


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True: yield S.line_sample(rng)


def collate(b):
    w = max(a.shape[1] for a, _ in b); w = (w + 15) // 16 * 16; x = torch.ones(len(b), 1, 32, w)
    for i, (a, _) in enumerate(b): x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, [l for _, l in b], torch.tensor([a.shape[1] for a, _ in b])


def decode(lg):   # [B, NC, T] → 文字列の一覧
    out = []
    for row in lg.argmax(1).tolist():
        s = []; p = 0
        for k in row:
            if k != p and k: s.append(S.CHARS[k - 1])
            p = k
        out.append("".join(s))
    return out


def evaluate(net, val, dev):
    net.eval(); ok = n = ed = nch = 0
    with torch.no_grad():
        for i in range(0, len(val), 200):
            x, labs, _ = collate(val[i:i + 200]); pr = decode(net(x.to(dev)).float())
            for p, l in zip(pr, labs): ok += p == l; n += 1; ed += Levenshtein.distance(p, l); nch += len(l)
    net.train(); return ok / n, ed / nch


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 192; width = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(12345); val = [S.line_sample(rng) for _ in range(3000)]
    open(f"{out}/chars.txt", "w", encoding="utf-8").write(S.CHARS); net = LineNet(width).to(dev); print("classes", NC, "params", sum(p.numel() for p in net.parameters()), flush=True)
    dl = torch.utils.data.DataLoader(Stream(1), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 10)), collate_fn=collate, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, labs, ws) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True); tgt = torch.tensor([S.C2I[c] for l in labs for c in l]); tlen = torch.tensor([len(l) for l in labs])
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        lp = lg.float().log_softmax(1).permute(2, 0, 1); loss = F.ctc_loss(lp, tgt, torch.clamp((ws + 3) // 4, max=lp.shape[0]), tlen, zero_infinity=True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 3000 == 0 or step == steps: acc, cer = evaluate(net, val, dev); print(f"  val exact {acc:.4f} char-error {cer:.4f}", flush=True); torch.save(net.state_dict(), f"{out}/line.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{out}/line.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "b", 3: "w"}, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False)
    print("LINEDONE", flush=True)
