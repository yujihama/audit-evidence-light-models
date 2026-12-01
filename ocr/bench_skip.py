"""振り分けの採点を省く設定(route_skip)が、読みにくくしたページの成績を落とさないかを確かめる。あわせて、最終候補の設定の時間を検証データ C で測る。 usage: python bench_skip.py SRC_DIR EDIT_DIR"""
import glob, json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
src, edit = sys.argv[1:3]; A = dict(second="models/g1/line_fast.onnx", route=("models/v3/ver.onnx", "models/h1/line_fast.onnx")); M = ("models/g3f/line_fast.onnx", "models/d4/det.onnx", "models/c2/check.onnx")
CFG = [("直列", dict(par=False)), ("並列 + まとまり同時", dict(par=True, read_threads=2, batch_par=True)), ("同 + 採点の省略 0.9", dict(par=True, read_threads=2, batch_par=True, route_skip=0.9)), ("同 + 採点の省略 0.8", dict(par=True, read_threads=2, batch_par=True, route_skip=0.8))]
P = [(n, OcrPlus(*M, **A, **kw)) for n, kw in CFG]; files = [f for f in sorted(glob.glob(f"{edit}/p*_*.jpg")) if int(os.path.basename(f)[1:5]) >= 300]; R = {n: [0, 0, 0, 0.0] for n, _ in P}
for f in files:
    pid = os.path.basename(f)[:5]; meta = json.load(open(f"{src}/{pid}.json", encoding="utf-8")); G = {W.norm(s) for s in meta["strings"] if W.norm(s)}; g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
    for n, p in P: t = time.time(); r = p(g); R[n][3] += time.time() - t; page = "\n".join(W.norm(o["text"]) for o in r); R[n][0] += sum(s in page for s in G); R[n][1] += len(G); R[n][2] += sum(o["reader"] == "hard" for o in r)
print(f"読みにくくしたページ {len(files)} 枚")
for n, p in P: v = R[n]; print(f"  {n}: 読めた文字列 {v[0] / v[1]:.2%}、h1 が読んだ行 {v[2]}、採点を省いた行 {getattr(p, 'nskip', 0)}/{p.nroute[1]}、{1000 * v[3] / len(files):.0f} ms/ページ")
ims = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in sorted(glob.glob("cpages/*.jpg"))[::7]]
print(f"検証データ C の {len(ims)} ページ")
for rep in range(2):
    for n, p in P: p.t = [0.0] * 7; t = time.time(); [p(im) for im in ims]; print(f"  {rep + 1} 回目 {n}: {1000 * (time.time() - t) / len(ims):.0f} ms/ページ", flush=True)
