"""第3世代の行読み取りモデルを「速い形」で書き出す。 usage: python export_sparse.py LINE.pt OUT_DIR [WIDTH=2.0] [EMB=192]
  約 3600 字種の判定(出力層)は計算の 3〜4 割を占めるが、CTC の出力は 9 割以上のコマが「空白」。そこで
    line_body.onnx = 出力層の手前まで(各コマの特徴 emb)+ 小さな「門番」(そのコマが空白でなさそうかの点数 zb。大きいほど字がありそう)
    line_head.npz  = 出力層の重み W・b と、門番のしきい値 tau
  に分け、門番の点数が tau を超えたコマだけ出力層を計算する(ocr_pipe.LineReader が対応)。それ以外のコマは空白とする。
  門番 = 特徴 192 次元 → 64 → 1 の小さな網。本体は固定し、「全部のコマを計算したときに空白でないか」を当てるように後から学習する。
  学習と tau 決めには、未ラベルの実物ページの行と合成の行を使う(検証データは使わない)。tau は、取り置きの行で「空白でないコマの 99.99% を通す」値。
  あわせて、全部のコマを計算する版(line_fast.onnx)と読みが一致するかを確かめる。"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import train_line3 as T
pt, out = sys.argv[1:3]; w = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0; e = int(sys.argv[4]) if len(sys.argv) > 4 else 192; os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
net = T.LineNet3(w, e); net.load_state_dict(torch.load(pt, map_location="cpu")); net.eval(); open(f"{out}/chars.txt", "w", encoding="utf-8").write(T.S.CHARS); S = T.S
rng = np.random.default_rng(0); real = []
for k in T.KEYS[3::max(1, len(T.KEYS) // 400)][:400]: real += [a for a, _ in T.real_lines(rng, k, 30, aug=bool(len(real) % 2))]
crops = real + [S.line_sample_v3(rng)[0] for _ in range(len(real) // 2)]; order = rng.permutation(len(crops)); crops = [crops[i] for i in order]; nva = len(crops) // 5; print("行", len(crops), "(実物", len(real), ") うち取り置き", nva, flush=True)


def feats(cs):
    """各コマの特徴と「空白でないか」。"""
    X = []; Y = []; net.to(dev)
    with torch.no_grad():
        for i in range(0, len(cs), 64):
            x, _, ws = T.collate([(a, "") for a in cs[i:i + 64]]); f = net.emb(net.seq(net.cnn(x.to(dev)).squeeze(2))); nb = (net.out(f).argmax(1) > 0)
            for k, wd in enumerate(ws.tolist()): n = (wd + 1) // 2 + 1; X.append(f[k, :, :n].T.cpu()); Y.append(nb[k, :n].cpu())
    net.cpu(); return torch.cat(X), torch.cat(Y).float()


Xt, Yt = feats(crops[nva:]); Xv, Yv = feats(crops[:nva]); print("コマ 学習", len(Xt), "取り置き", len(Xv), "空白でない割合", round(float(Yt.mean()), 4), flush=True)
gate = nn.Sequential(nn.Conv1d(e, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1)).to(dev); opt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4); Xt, Yt = Xt.to(dev), Yt.to(dev); n = len(Xt); steps = 4000; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
for it in range(steps):
    idx = torch.randint(0, n, (8192,), device=dev); lg = gate(Xt[idx].T[None])[0, 0]; loss = F.binary_cross_entropy_with_logits(lg, Yt[idx], pos_weight=torch.tensor(8.0, device=dev)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
gate.cpu().eval()
with torch.no_grad(): zv = gate(Xv.T[None])[0, 0].numpy()
yv = Yv.numpy() > 0; tau = float(np.quantile(zv[yv], 0.0001)) - 0.5; print(f"門番: しきい値 {tau:.2f}(空白でないコマの 99.99% が通る値から 0.5 の余裕)、通すコマの割合 {(zv > tau).mean():.3f}、通し損ねる空白でないコマ {((zv <= tau) & yv).sum()} / {yv.sum()}", flush=True)


class Body(nn.Module):
    def __init__(self, net, gate): super().__init__(); self.net = net; self.gate = gate
    def forward(self, x): f = self.net.emb(self.net.seq(self.net.cnn(x).squeeze(2))); return f, self.gate(f)[:, 0]


dyn = {"image": {0: "b", 3: "w"}}
torch.onnx.export(Body(net, gate), torch.ones(1, 1, 32, 320), f"{out}/line_body.onnx", input_names=["image"], output_names=["emb", "zb"], dynamic_axes={**dyn, "emb": {0: "b", 2: "t"}, "zb": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
torch.onnx.export(T.Fast(net), torch.ones(1, 1, 32, 320), f"{out}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={**dyn, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
np.savez(f"{out}/line_head.npz", W=net.out.weight[:, :, 0].detach().numpy().astype(np.float32), b=net.out.bias.detach().numpy().astype(np.float32), tau=np.float32(tau))
from ocr_pipe import LineReader
test = crops[:nva]; a = LineReader(f"{out}/line_fast.onnx"); b = LineReader(f"{out}/line_body.onnx"); a(test[:64]); b(test[:64]); t = time.time(); ta, ca = a(test); t1 = time.time() - t; t = time.time(); tb, cb = b(test); t2 = time.time() - t
print(f"取り置きの行 {len(test)}: 全コマ計算 {1000 * t1 / len(test):.2f} ms/行 | 空白を飛ばす {1000 * t2 / len(test):.2f} ms/行 | 読みの一致 {np.mean([x == y for x, y in zip(ta, tb)]):.4f} | 出力層を計算したコマの割合 {b.frac:.3f}")
for x, y in [(x, y) for x, y in zip(ta, tb) if x != y][:8]: print("   違い:", x, "|", y)
