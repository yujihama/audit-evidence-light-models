"""軽い読み手(生徒)の本体が、今の読み手(先生)の本体に比べてどれだけ速いかを、同じ行の束で測る(1 スレッドの CPU 時間)。
  行は、ページ画像を d4 で検出して切り抜いたもの(本番と同じ束ね方: 幅の順に 32 本ずつ)。models/ にある g3f_lite_*・g1_lite_* をすべて測る。
usage: python bench_lite.py "PAGES_GLOB"   例: python bench_lite.py "demo_samples/*.jpg" """
import glob, os, sys, time
os.environ.setdefault("AFFINITY", "0")
import pin
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import LineDet, crop, ort_opts
fs = sorted(glob.glob(sys.argv[1])); det = LineDet("models/d4/det.onnx", 4); feeds = []; nl = 0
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


for t in ("g3f", "g1"):
    base = cpu(f"models/{t}_sp/line_body.onnx"); print(f"先生 {t}: 本体 {base:.0f} ms/ページ")
    for p in sorted(glob.glob(f"models/{t}_lite_*/line_body.onnx"), reverse=True): v = cpu(p); print(f"   生徒 {os.path.basename(os.path.dirname(p))}: 本体 {v:.0f} ms/ページ(先生の {base / v:.2f} 倍速)、大きさ {os.path.getsize(p) / 1e6:.1f}MB")
