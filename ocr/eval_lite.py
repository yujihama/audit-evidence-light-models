"""軽い読み手(生徒)に替えたときに、結果と時間がどう変わるかを、手元のページ画像で比べる(正解は要らない)。
  今の構成(g3f + g1)と、読み手を生徒に替えた構成で同じページを処理し、行ごとに 読み・要確認の印・読み直し(h1)に回ったか を突き合わせる。行の検出と行の確認は共通なので、行は 1 対 1 で対応する。
  正解つきの採点は、今までのスクリプトにモデルの場所を渡せばそのまま使える:
    ROUTE_SKIP=0.99 python eval_plus3.py lite models/g3f_lite_p60/line_body.onnx models/d4/det.onnx models/c2/check.onnx models/g1_lite_p60/line_body.onnx models/v3/ver.onnx models/h1_sp/line_body.onnx
usage: python eval_lite.py "PAGES_GLOB" [主の読み手の生徒=models/g3f_lite_p60/line_body.onnx] [2 人目の生徒=models/g1_lite_p60/line_body.onnx]   (生徒に - と書くと、その読み手は先生のまま)"""
import glob, os, sys, time
os.environ.setdefault("AFFINITY", "0")
import pin
import cv2
from checks import OcrPlus, _wn
fs = sorted(glob.glob(sys.argv[1])); s1 = sys.argv[2] if len(sys.argv) > 2 else "models/g3f_lite_p60/line_body.onnx"; s2 = sys.argv[3] if len(sys.argv) > 3 else "models/g1_lite_p60/line_body.onnx"
T1, T2 = "models/g3f_sp/line_body.onnx", "models/g1_sp/line_body.onnx"; s1 = T1 if s1 == "-" else s1; s2 = T2 if s2 == "-" else s2; ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fs]


def run(line, second):
    P = OcrPlus(line, "models/d4/det.onnx", "models/c2/check.onnx", threads=1, second=second, route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), route_skip=0.99, par=False); P(ims[0]); P.t = [0.0] * 7; P.nroute = [0, 0]; c = time.process_time(); out = [P(im) for im in ims]; c = time.process_time() - c
    return out, 1000 * c / len(ims), [1000 * v / len(ims) for v in P.t], P.nroute


(a, ca, ta, ra), (b, cb, tb, rb) = run(T1, T2), run(s1, s2); key = lambda o: tuple(map(tuple, o["box"])); n = same = chk = hard = same_ok = 0; ex = []
for x, y in zip(a, b):
    d = {key(o): o for o in y if o["src"] == "det"}
    for o in x:
        if o["src"] != "det": continue
        n += 1; q = d.get(key(o))
        if q is None: continue
        t = _wn(o["text"]) == _wn(q["text"]); same += t; chk += o["check"] == q["check"]; hard += (o["reader"] == "hard") == (q["reader"] == "hard"); same_ok += t and not o["check"] and not q["check"]
        if not t and len(ex) < 12: ex.append((o["text"], q["text"], o["check"], q["check"]))
print(f"ページ {len(fs)}、行 {n}(検出した行。読み足しは除く)")
print(f"読みが同じ行 {same / n:.2%} | 要確認の印が同じ行 {chk / n:.2%} | 読み直しに回るかどうかが同じ行 {hard / n:.2%} | 読み直しに回った行: 今 {ra[0]} → 生徒 {rb[0]}")
print(f"CPU 時間(OCR だけ、直列・1 スレッド): 今 {ca:.0f} ms/ページ → 生徒 {cb:.0f} ms/ページ({ca / cb:.2f} 倍速)| 主の読み手 {ta[3]:.0f} → {tb[3]:.0f}、2 人目 {ta[5]:.0f} → {tb[5]:.0f}、振り分けと読み直し {ta[6]:.0f} → {tb[6]:.0f}")
for u, v, c1, c2 in ex: print(f"   違い: {u!r}{'(要確認)' if c1 else ''} | {v!r}{'(要確認)' if c2 else ''}")
