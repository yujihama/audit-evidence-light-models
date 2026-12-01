"""CPU と待ち時間を突き詰めるための計測(その 3)。(1) 空白を飛ばす読み手での段ごとの CPU 時間 (2) スレッドの割り当て方の比較。検証データ C から等間隔のページ。
usage: python bench_cpu3.py [STEP=14] [G1=models/g1/line_fast.onnx]"""
import glob, os, sys, time, types
import pin
import cv2
import checks
from checks import OcrPlus, SealPlus
fs = sorted(glob.glob("cpages/*.jpg"))[::int(sys.argv[1]) if len(sys.argv) > 1 else 14]; ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fs]; G1 = sys.argv[2] if len(sys.argv) > 2 else "models/g1/line_fast.onnx"
L, H = "models/g3f_sp/line_body.onnx", "models/h1_sp/line_body.onnx"


def mk(th, **kw): return OcrPlus(L, "models/d4/det.onnx", "models/c2/check.onnx", threads=th, second=G1, route=("models/v3/ver.onnx", H), route_skip=float(os.environ.get("RSKIP", "0")) or None, **kw), SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=th)


if os.environ.get("STAGES", "1") == "1":
    checks.time = types.SimpleNamespace(time=time.process_time); P, S = mk(1, par=False); P(ims[0]); S(ims[0]); P.t = [0.0] * 7; s = 0.0
    for im in ims: P(im); t = time.process_time(); S(im); s += time.process_time() - t
    checks.time = time; tot = sum(P.t) + s; n = len(ims); print(f"段ごとの CPU 時間(直列・1 スレッド、合計 {1000 * tot / n:.0f} ms/ページ):")
    for nm, v in list(zip(["行の検出", "切り抜き", "行の確認", "主の読み手 g3f", "抽出漏れの確認", "2 人目の読み手 g1", "振り分け v3 + 読み直し h1"], P.t)) + [("押印(3 段)", s)]: print(f"  {nm}: {1000 * v / n:.0f} ms/ページ({v / tot:.0%})")
key = lambda r: [(o["text"], o["check"], o["reader"]) for o in sorted(r, key=lambda o: (o["box"][0][1], o["box"][0][0]))]; base = None
for name, th, kw in [("今のデモ: 段とまとまりを並列、読み手 2 スレッド、ほか 4", 4, dict(par=True, read_threads=2, batch_par=True)),
                     ("段とまとまりを並列、どれも 1 スレッド", 1, dict(par=True, read_threads=1, batch_par=True)),
                     ("段とまとまりを並列、読み手 1 スレッド、ほか 2", 2, dict(par=True, read_threads=1, batch_par=True)),
                     ("段だけ並列、どれも 1 スレッド", 1, dict(par=True))]:
    P, S = mk(th, **kw); P(ims[0], {}, seal=S); c0, w0 = time.process_time(), time.time(); res = []
    for im in ims: info = {}; res.append(key(P(im, info, seal=S)))
    c, w = time.process_time() - c0, time.time() - w0; base = base or res; n = sum(len(x) for x in base); same = sum(a == b for x, y in zip(base, res) for a, b in zip(x, y)) if all(len(x) == len(y) for x, y in zip(base, res)) else -1
    print(f"{name}: CPU {1000 * c / len(ims):.0f} ms/ページ、待ち {1000 * w / len(ims):.0f} ms/ページ | 同じ行 {same}/{n}", flush=True)
