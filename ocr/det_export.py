"""行検出の途中の重み(train_det2.py が書く det.pt)を ONNX にする。usage: python det_export.py DET.pt OUT.onnx [WIDTH=1.0]"""
import sys, torch
from detnet import DetNet, Export
net = DetNet(float(sys.argv[3]) if len(sys.argv) > 3 else 1.0); net.load_state_dict(torch.load(sys.argv[1], map_location="cpu")); net.eval()
torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), sys.argv[2], input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False); print("書き出し", sys.argv[2])
