"""軽い読み手(生徒)の本体が、今の読み手(先生)の本体に比べてどれだけ速いかを、同じ行の束で測る(1 スレッドの CPU 時間)。重みは速さに関係しないので、学習前の生徒でも測れる。
  行は、ページ画像を d4 で検出して切り抜いたもの(本番と同じ束ね方: 幅の順に 32 本ずつ)。生徒の ONNX が無ければ、その場で(学習前の重みで)書き出して測る。
usage: python bench_lite.py "PAGES_GLOB" [生徒の置き場所=models]   例: python bench_lite.py "demo_samples/*.jpg" """
import glob, os, sys, tempfile, time
os.environ.setdefault("AFFINITY", "0")
import pin
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import LineDet, crop, ort_opts
fs = sorted(glob.glob(sys.argv[1])); root = sys.argv[2] if len(sys.argv) > 2 else "models"; det = LineDet("models/d4/det.onnx", 4); feeds = []; nl = 0
for f in fs:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); cs = [c for c in (crop(g, q) for q in det(g)) if c is not None]; o = np.argsort([c.shape[1] for c in cs], kind="stable"); nl += len(cs)
    for s in range(0, len(o), 32):
        ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        feeds.append(x)
print(f"ページ {len(fs)}、行 {nl}(1 ページ {nl / len(fs):.0f} 行)、束 {len(feeds)}")


def cpu(path):
    s = ort.InferenceSession(path, ort_opts(1), providers=["CPUExecutionProvider"]); [s.run(None, {"image": x}) for x in feeds[:4]]; best = 1e9
    for _ in range(3): c = time.process_time(); [s.run(None, {"image": x}) for x in feeds]; best = min(best, time.process_time() - c)
    return 1000 * best / len(fs)


base = {}
for t in ("g3f", "g1"): base[t] = cpu(f"models/{t}_sp/line_body.onnx"); print(f"先生 {t}: 本体 {base[t]:.0f} ms/ページ")
for t in ("g3f", "g1"):
    for sh in ("c", "a", "b"):
        p = f"{root}/{t}_lite_{sh}/line_body.onnx"; note = ""
        if not os.path.exists(p):
            import torch, distill_net as D
            p = os.path.join(tempfile.mkdtemp(), "line_body.onnx"); D.export_body(D.LiteNet(**D.SHAPES[t][sh]), p); note = "(学習前の重みで計測)"
        v = cpu(p); print(f"生徒 {t}_{sh}: 本体 {v:.0f} ms/ページ(先生の {base[t] / v:.2f} 倍速){note}")
