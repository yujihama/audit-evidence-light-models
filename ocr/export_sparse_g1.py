"""2 人目の読み手 g1(train_line.LineNet、幅 2.5、層を足した版、約 3,300 字種、横 4 画素に 1 コマ)を「空白のコマを飛ばす形」で書き出す。export_sparse.py の g1 版。
  line_body.onnx = 最後の層の手前まで(各コマの特徴 480 次元)+ 小さな門番(そのコマに字がありそうかの点数)、line_head.npz = 最後の層の重みと門番のしきい値。
  門番の学習としきい値決めには、未ラベルの実物ページの行と合成の行を使う(検証データは使わない)。最後に、全コマを計算する版と読みが一致するかを確かめる。
usage: python export_sparse_g1.py LINE.pt OUT_DIR"""
import os, sys, time
os.environ["CHARSET"] = "full"; os.environ["DEEP"] = "1"
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import train_line as G
import train_line3 as T
pt, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
net = G.LineNet(2.5); net.load_state_dict(torch.load(pt, map_location="cpu")); net.eval(); E = net.out.weight.shape[1]
import shutil; shutil.copy(os.path.join(os.path.dirname(os.path.abspath(pt)), "chars.txt"), f"{out}/chars.txt")
rng = np.random.default_rng(0); real = []
for k in T.KEYS[3::max(1, len(T.KEYS) // 400)][:400]: real += [a for a, _ in T.real_lines(rng, k, 30, aug=bool(len(real) % 2))]
crops = real + [T.S.line_sample_v3(rng)[0] for _ in range(len(real) // 2)]; crops = [crops[i] for i in rng.permutation(len(crops))]; nva = len(crops) // 5; print("行", len(crops), "(実物", len(real), ") うち取り置き", nva, flush=True)


def batch(cs):
    w = (max(c.shape[1] for c in cs) + 15) // 16 * 16; x = np.ones((len(cs), 1, 32, w), np.float32)
    for k, c in enumerate(cs): x[k, 0, :, :c.shape[1]] = c / 255.0
    return torch.from_numpy(x), w


def feats(cs):
    X = []; Y = []; net.to(dev)
    with torch.no_grad():
        for i in range(0, len(cs), 64):
            b = cs[i:i + 64]; x, w = batch(b); f = net.seq(net.cnn(x.to(dev)).squeeze(2)); nb = net.out(f).argmax(1) > 0; Tn = f.shape[2]
            for k, c in enumerate(b): n = min(Tn, (c.shape[1] * Tn + w - 1) // w + 1); X.append(f[k, :, :n].T.cpu()); Y.append(nb[k, :n].cpu())
    net.cpu(); return torch.cat(X), torch.cat(Y).float()


Xt, Yt = feats(crops[nva:]); Xv, Yv = feats(crops[:nva]); print("コマ 学習", len(Xt), "取り置き", len(Xv), "空白でない割合", round(float(Yt.mean()), 4), flush=True)
gate = nn.Sequential(nn.Conv1d(E, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1)).to(dev); opt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4); Xt, Yt = Xt.to(dev), Yt.to(dev); n = len(Xt); steps = 4000; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
for it in range(steps):
    idx = torch.randint(0, n, (8192,), device=dev); lg = gate(Xt[idx].T[None])[0, 0]; loss = F.binary_cross_entropy_with_logits(lg, Yt[idx], pos_weight=torch.tensor(8.0, device=dev)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
gate.cpu().eval()
with torch.no_grad(): zv = gate(Xv.T[None])[0, 0].numpy()
yv = Yv.numpy() > 0; tau = float(np.quantile(zv[yv], 0.0001)) - 0.5; print(f"門番: しきい値 {tau:.2f}、通すコマの割合 {(zv > tau).mean():.3f}、通し損ねる空白でないコマ {((zv <= tau) & yv).sum()} / {yv.sum()}", flush=True)


class Body(nn.Module):
    def __init__(self, net, gate): super().__init__(); self.net = net; self.gate = gate
    def forward(self, x): f = self.net.seq(self.net.cnn(x).squeeze(2)); return f, self.gate(f)[:, 0]


torch.onnx.export(Body(net, gate), torch.ones(1, 1, 32, 320), f"{out}/line_body.onnx", input_names=["image"], output_names=["emb", "zb"], dynamic_axes={"image": {0: "b", 3: "w"}, "emb": {0: "b", 2: "t"}, "zb": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
np.savez(f"{out}/line_head.npz", W=net.out.weight[:, :, 0].detach().numpy().astype(np.float32), b=net.out.bias.detach().numpy().astype(np.float32), tau=np.float32(tau))
from ocr_pipe import LineReader
test = crops[:nva]; a = LineReader(os.path.join(os.path.dirname(os.path.abspath(pt)), "line_fast.onnx"), threads=1); b = LineReader(f"{out}/line_body.onnx", threads=1); a(test[:64]); b(test[:64])
c = time.process_time(); ta, _ = a(test); t1 = time.process_time() - c; c = time.process_time(); tb, _ = b(test); t2 = time.process_time() - c
print(f"取り置きの行 {len(test)}: 全コマ計算 CPU {1000 * t1 / len(test):.2f} ms/行 | 空白を飛ばす CPU {1000 * t2 / len(test):.2f} ms/行 | 読みの一致 {np.mean([x == y for x, y in zip(ta, tb)]):.4f} | 最後の層を計算したコマの割合 {b.frac:.3f}")
for x, y in [(x, y) for x, y in zip(ta, tb) if x != y][:8]: print("   違い:", x, "|", y)
