"""「読めたかを当てるモデル」(2 人目の読みも使う版)を ONNX に書き出し、元のモデルと同じ値が出るか確かめる。本体(checks.OcrPlus)は torch なしで動かすため。
usage: python export_ver.py VER.pt OUT.onnx"""
import sys
import numpy as np, torch, torch.nn as nn, onnxruntime as ort
from train_ver import VerNet


class Wrap(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, image, idx, conf, mask, idx2, conf2, ex): return torch.sigmoid(self.net(image, idx, conf, mask, idx2, conf2, ex))


ck = torch.load(sys.argv[1], map_location="cpu"); assert ck.get("two"); net = VerNet(ck["nc"], ck["mode"], True); net.load_state_dict(ck["sd"]); net.eval(); w = Wrap(net).eval(); nc = ck["nc"]


def sample(B, W, seed):
    r = np.random.default_rng(seed); T = W // 2; m = np.zeros((B, T), np.float32)
    for b in range(B): m[b, :int(r.integers(T // 2, T + 1))] = 1
    return [torch.from_numpy(a) for a in (r.random((B, 1, 32, W), np.float32), r.integers(0, nc, (B, T)) * (r.random((B, T)) < 0.3), r.random((B, T), np.float32), m, r.integers(0, nc + 1, (B, T)) * (r.random((B, T)) < 0.3), r.random((B, T), np.float32), r.random((B, 2), np.float32))]


names = ["image", "idx", "conf", "mask", "idx2", "conf2", "ex"]; dyn = {"image": {0: "b", 3: "w"}, "ex": {0: "b"}, "p": {0: "b"}, **{n: {0: "b", 1: "t"} for n in names[1:6]}}
torch.onnx.export(w, tuple(sample(2, 320, 0)), sys.argv[2], input_names=names, output_names=["p"], dynamic_axes=dyn, opset_version=17, dynamo=False)
sess = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]); worst = 0.0
for B, W, s in ((1, 16, 1), (3, 64, 2), (5, 320, 3), (7, 640, 4), (64, 208, 5)):
    t = sample(B, W, s)
    with torch.no_grad(): a = w(*t).numpy()
    b = sess.run(None, {n: v.numpy() for n, v in zip(names, t)})[0]; worst = max(worst, float(np.abs(a - b).max()))
print("書き出した。元のモデルとの差の最大:", worst)
