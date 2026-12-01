"""汎用の行読み取りモデルを、学習し直さずに軽くできるか確かめる(CPU)。出力層(480 → 約 3300 字種)が重いので、低ランク分解(SVD)で 2 段に分ける。
usage: CHARSET=full DEEP=1 python g1_slim.py MODEL_DIR WIDTH [RANK ...]   → 合成の検証行での一致率と時間。RANK を1つだけ渡すと MODEL_DIR/line_rN.onnx を書き出す"""
import os, sys, time
import numpy as np, torch, torch.nn as nn
import ocrsynth as S, train_line as T
torch.set_num_threads(4); d = sys.argv[1]; net = T.LineNet(float(sys.argv[2])); net.load_state_dict(torch.load(f"{d}/line.pt", map_location="cpu")); net.eval(); rng = np.random.default_rng(12345); val = [S.line_sample(rng) for _ in range(1500)]
x = torch.ones(32, 1, 32, 320)
with torch.no_grad():
    for _ in range(2): f = net.seq(net.cnn(x).squeeze(2)); net.out(f)
    t = time.time(); [net.seq(net.cnn(x).squeeze(2)) for _ in range(5)]; tb = (time.time() - t) / 5; t = time.time(); [net.out(f) for _ in range(5)]; to = (time.time() - t) / 5
print(f"本体 {tb * 1000 / 32:.2f} ms/行、出力層 {to * 1000 / 32:.2f} ms/行(幅 320 の行、32 行まとめて、4 スレッド)"); print("そのまま", T.evaluate(net, val, "cpu")); net.eval()
W = net.out.weight.data[:, :, 0].clone(); b = net.out.bias.data.clone(); U, Sg, Vh = torch.linalg.svd(W, full_matrices=False); full = net.out
for r in [int(v) for v in sys.argv[3:]]:
    a = nn.Conv1d(W.shape[1], r, 1, bias=False); c = nn.Conv1d(r, W.shape[0], 1); a.weight.data = (Sg[:r, None] * Vh[:r])[:, :, None].contiguous(); c.weight.data = U[:, :r, None].contiguous(); c.bias.data = b; net.out = nn.Sequential(a, c)
    with torch.no_grad():
        net.out(f); t = time.time(); [net.out(f) for _ in range(5)]; to = (time.time() - t) / 5
    print(f"rank {r}: 出力層 {to * 1000 / 32:.2f} ms/行", T.evaluate(net, val, "cpu"), flush=True); net.eval()
    if len(sys.argv) == 4:
        torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{d}/line_r{r}.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "b", 3: "w"}, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False); print("wrote", f"{d}/line_r{r}.onnx")
    net.out = full
