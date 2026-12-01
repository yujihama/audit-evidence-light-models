"""本体(checks.OcrPlus)の時間を、設定ごとに測る(検証データ C から等間隔に取ったページ)。直列の結果と行ごとの読みが同じかも数える。 usage: python bench_par.py [STEP=10]"""
import glob, sys, time
import pin
import cv2
from checks import OcrPlus
A = dict(second="models/g1/line_fast.onnx", route=("models/v3/ver.onnx", "models/h1/line_fast.onnx")); M = ("models/g3f/line_fast.onnx", "models/d4/det.onnx", "models/c2/check.onnx")
CFG = [("直列", dict(par=False)), ("並列(段)", dict(par=True)), ("並列 + 読み手 6 スレッド", dict(par=True, read_threads=6)), ("並列 + 読み手 8 スレッド", dict(par=True, read_threads=8)),
       ("並列 + まとまり同時(読み手 2 スレッド)", dict(par=True, read_threads=2, batch_par=True)), ("並列 + まとまり同時(読み手 1 スレッド)", dict(par=True, read_threads=1, batch_par=True)), ("並列 + まとまり同時(読み手 4 スレッド)", dict(par=True, batch_par=True)),
       ("並列 + 採点の省略 0.9", dict(par=True, route_skip=0.9)), ("並列 + 採点の省略 0.8", dict(par=True, route_skip=0.8))]
fs = sorted(glob.glob("cpages/*.jpg"))[::int(sys.argv[1]) if len(sys.argv) > 1 else 10]; ims = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fs]; key = lambda r: sorted((o["text"], o["src"]) for o in r); base = None
for name, kw in CFG:
    p = OcrPlus(*M, **A, **kw); p(ims[0]); p.t = [0.0] * 7; p.nroute = [0, 0]; t = time.time(); r = [p(im) for im in ims]; dt = time.time() - t; base = base or r
    nl = sum(len(x) for x in base); same = sum(a == b for x, y in zip(base, r) for a, b in zip(key(x), key(y))) if all(len(x) == len(y) for x, y in zip(base, r)) else -1; hard = sum(o["reader"] == "hard" for x in r for o in x)
    print(f"{name}: {1000 * dt / len(ims):.0f} ms/ページ | 段ごと(検出, 切り抜き, 行の確認, 読み, 抽出漏れ, 2 人目, 振り分け) {[round(1000 * v / len(ims)) for v in p.t]} | 直列と同じ行 {same}/{nl} | h1 が読んだ行 {hard} | 採点を省いた行 {getattr(p, 'nskip', 0)}/{p.nroute[1]}", flush=True)
