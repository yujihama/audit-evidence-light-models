"""行読み取りモデルを「字種の番号と自信だけを返す」形で ONNX に書き出す(約 3300 字種の確率を Python 側で後処理すると、そこが一番重くなるため)。
usage: CHARSET=full [DEEP=1] python export_fast.py MODEL_DIR WIDTH   → MODEL_DIR/line_fast.onnx(出力 idx [B, T] int64、conf [B, T] float32)。あわせて元の line.onnx と結果が一致することと、時間を確かめる"""
import os, sys, time
import numpy as np, torch, torch.nn as nn, onnxruntime as ort
import train_line as T
d = sys.argv[1]; net = T.LineNet(float(sys.argv[2])); net.load_state_dict(torch.load(f"{d}/line.pt", map_location="cpu")); net.eval()


class Fast(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): conf, idx = self.net(x).softmax(1).max(1); return idx, conf


torch.onnx.export(Fast(net), torch.ones(1, 1, 32, 320), f"{d}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={"image": {0: "b", 3: "w"}, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
so = ort.SessionOptions(); so.intra_op_num_threads = 4; a = ort.InferenceSession(f"{d}/line.onnx", so, providers=["CPUExecutionProvider"]); b = ort.InferenceSession(f"{d}/line_fast.onnx", so, providers=["CPUExecutionProvider"]); x = np.random.default_rng(0).random((32, 1, 32, 320), np.float32)


def old(x): raw = a.run(None, {"image": x})[0]; e = np.exp(raw - raw.max(1, keepdims=True)); return raw.argmax(1), (e / e.sum(1, keepdims=True)).max(1)


for f in (old, lambda x: b.run(None, {"image": x})): f(x)
t = time.time(); [a.run(None, {"image": x}) for _ in range(5)]; t0 = (time.time() - t) / 5; t = time.time(); r1 = [old(x) for _ in range(5)][0]; t1 = (time.time() - t) / 5; t = time.time(); r2 = [b.run(None, {"image": x}) for _ in range(5)][0]; t2 = (time.time() - t) / 5
print(f"{d}: モデルだけ {t0 * 1000 / 32:.2f} ms/行 | モデル + Python の後処理 {t1 * 1000 / 32:.2f} ms/行 | 後処理をモデル内に入れた版 {t2 * 1000 / 32:.2f} ms/行 | 番号の一致 {(r1[0] == r2[0]).mean():.4f} 自信の差 {np.abs(r1[1] - r2[1]).max():.5f}")
