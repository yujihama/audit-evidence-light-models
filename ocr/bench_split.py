"""CPU 時間の内訳を、「モデルの計算(onnxruntime)」と「それ以外(前後の処理)」に分けて測る(直列・1 スレッド、OCR と押印の通し)。どこにまだ時間が残っているかを見るためのもの。
usage: python bench_split.py "PAGES_GLOB"   例: python bench_split.py "cpages/*0.jpg" """
import collections, glob, os, sys, time
os.environ.setdefault("AFFINITY", "0")
import pin
import cv2, numpy as np, onnxruntime as ort
T = collections.defaultdict(float); N = collections.defaultdict(int); _run = ort.InferenceSession.run


def run(self, o, feeds, *a, **k): t = time.perf_counter(); r = _run(self, o, feeds, *a, **k); key = "/".join(self._model_path.replace("\\", "/").split("/")[-2:]); T[key] += time.perf_counter() - t; N[key] += 1; return r


ort.InferenceSession.run = run
import ocr_pipe, checks


def wrap(mod, name):
    f = getattr(mod, name)
    def g(*a, **k): t = time.perf_counter(); r = f(*a, **k); T["(モデル以外)" + name] += time.perf_counter() - t; N["(モデル以外)" + name] += 1; return r
    setattr(mod, name, g)


wrap(ocr_pipe, "boxes_from_map"); wrap(checks, "find_residual"); wrap(checks, "crop")
from checks import OcrPlus, SealPlus
ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in sorted(glob.glob(sys.argv[1]))]; n = len(ims)
P = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=1, second="models/g1_sp/line_body.onnx", route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), route_skip=0.99, par=False); S = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=1); P(ims[0], {}); S(ims[0])
T.clear(); N.clear(); P.t = [0.0] * 7; ts = 0.0; nl = 0
for im in ims: info = {}; nl += len(P(im, info)); t = time.perf_counter(); S.oriented(im, info["side"], info["up"]); ts += time.perf_counter() - t
tot = sum(P.t) + ts; m = sum(v for k, v in T.items() if not k.startswith("(")); print(f"ページ {n}、1 ページ {nl / n:.0f} 行、合計 {1000 * tot / n:.0f} ms/ページ(うちモデルの計算 {1000 * m / n:.0f} ms、{m / tot:.0%})")
print("段ごと(ms/ページ):", dict(zip(["行の検出", "切り抜き", "行の確認", "主の読み手", "抽出漏れの確認", "2 人目の読み手", "振り分けと読み直し"], [round(1000 * v / n) for v in P.t])), "押印", round(1000 * ts / n))
for k in sorted(T, key=lambda k: -T[k]): print(f"  {k}: {1000 * T[k] / n:.1f} ms/ページ({T[k] / tot:.0%})、呼び出し {N[k] / n:.1f} 回/ページ")
