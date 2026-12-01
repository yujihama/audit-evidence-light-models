"""読み手(line_fast.onnx)を、8 ビットの整数で計算する形に変換する(onnxruntime の静的な量子化)。値の範囲を決めるための行画像は、ver/tr.0.pkl(合成 + 未ラベルの実物。検証データは入っていない)から取る。
usage: python quant_line.py IN_DIR OUT_DIR [N=800] [METHOD=minmax|percentile|entropy]   OUT_DIR に line_fast.onnx と chars.txt を書く"""
import os, pickle, shutil, sys
import numpy as np, onnx
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
src, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 800; method = sys.argv[4] if len(sys.argv) > 4 else "minmax"; os.makedirs(out, exist_ok=True)
rows = pickle.load(open("ver/tr.0.pkl", "rb")); rng = np.random.default_rng(0); cs = [rows[i][0] for i in rng.permutation(len(rows))[:N]]; cs.sort(key=lambda c: c.shape[1])


class Reader(CalibrationDataReader):
    def __init__(self): self.i = 0
    def get_next(self):
        if self.i >= len(cs): return None
        b = cs[self.i:self.i + 16]; self.i += 16; w = (max(c.shape[1] for c in b) + 15) // 16 * 16; x = np.ones((len(b), 1, 32, w), np.float32)
        for k, c in enumerate(b): x[k, 0, :, :c.shape[1]] = c.astype(np.float32) / 255.0
        return {"image": x}


pre = os.path.join(out, "pre.onnx"); quant_pre_process(f"{src}/line_fast.onnx", pre, skip_symbolic_shape=True)
quantize_static(pre, f"{out}/line_fast.onnx", Reader(), quant_format=QuantFormat.QOperator if os.environ.get("QOP") == "1" else QuantFormat.QDQ, per_channel=os.environ.get("PERCH", "1") == "1", reduce_range=os.environ.get("RR") == "1", activation_type=QuantType.QInt8 if os.environ.get("ACT") == "s8" else QuantType.QUInt8, weight_type=QuantType.QUInt8 if os.environ.get("WT") == "u8" else QuantType.QInt8, op_types_to_quantize=["Conv"],
                calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile, "entropy": CalibrationMethod.Entropy}[method])
os.remove(pre); shutil.copy(f"{src}/chars.txt", f"{out}/chars.txt"); print("書き出した", out, round(os.path.getsize(f"{out}/line_fast.onnx") / 1e6, 2), "MB(元", round(os.path.getsize(f"{src}/line_fast.onnx") / 1e6, 2), "MB)")
