"""第3世代の行読み取りモデルの重み(学習途中のものでもよい)を ONNX に書き出す。 usage: python export_line3.py LINE.pt OUT_DIR [WIDTH=2.0] [EMB=192]   → OUT_DIR/line_fast.onnx と chars.txt"""
import os, sys
os.environ["REAL"] = "0"
import torch
import train_line3 as T
pt, out = sys.argv[1:3]; w = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0; e = int(sys.argv[4]) if len(sys.argv) > 4 else 192; os.makedirs(out, exist_ok=True)
net = T.LineNet3(w, e); net.load_state_dict(torch.load(pt, map_location="cpu")); net.eval(); open(f"{out}/chars.txt", "w", encoding="utf-8").write(T.S.CHARS)
torch.onnx.export(T.Fast(net), torch.ones(1, 1, 32, 320), f"{out}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={"image": {0: "b", 3: "w"}, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False); print("exported", out)
