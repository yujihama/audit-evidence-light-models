"""CPU を減らす案を組み合わせて、OCR と押印の通しで CPU 時間・待ち時間・結果の違いを測る(検証データ C から等間隔のページ)。空回りの待ちは止めた状態(ort_opts の既定)。
usage: python bench_cpu2.py [STEP=14]"""
import glob, sys, time
import pin
import cv2
from checks import OcrPlus, SealPlus
fs = sorted(glob.glob("cpages/*.jpg"))[::int(sys.argv[1]) if len(sys.argv) > 1 else 14]; ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fs]
FULL = dict(line="models/g3f/line_fast.onnx", hard="models/h1/line_fast.onnx"); SP = dict(line="models/g3f_sp/line_body.onnx", hard="models/h1_sp/line_body.onnx")
CFG = [("今の設定(段とまとまりを並列、読み手 2 スレッド、ほか 4)", FULL, dict(par=True, read_threads=2, batch_par=True), 4),
       ("+ 空白を飛ばす読み手", SP, dict(par=True, read_threads=2, batch_par=True), 4),
       ("空白を飛ばす読み手、段だけ並列、どれも 1 スレッド", SP, dict(par=True), 1),
       ("空白を飛ばす読み手、直列、1 スレッド", SP, dict(par=False), 1),
       ("空白を飛ばす読み手、段だけ並列、1 スレッド + g1 は自信 0.999 未満の行だけ", SP, dict(par=True, second_skip=0.999), 1),
       ("空白を飛ばす読み手、段だけ並列、1 スレッド + g1 は自信 0.98 未満の行だけ", SP, dict(par=True, second_skip=0.98), 1)]
key = lambda r: [(o["text"], o["check"], o["reader"]) for o in sorted(r, key=lambda o: (o["box"][0][1], o["box"][0][0]))]; base = None
for name, m, kw, th in CFG:
    P = OcrPlus(m["line"], "models/d4/det.onnx", "models/c2/check.onnx", threads=th, second="models/g1/line_fast.onnx", route=("models/v3/ver.onnx", m["hard"]), **kw); S = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=th); P(ims[0], {}, seal=S)
    c0, w0 = time.process_time(), time.time(); res = []; ns = 0
    for im in ims: info = {}; res.append(key(P(im, info, seal=S))); ns += len(info["seals"])
    c, w = time.process_time() - c0, time.time() - w0; base = base or res; n = sum(len(x) for x in base); same = sum(a == b for x, y in zip(base, res) for a, b in zip(x, y)) if all(len(x) == len(y) for x, y in zip(base, res)) else -1
    txt = sum(a[0] == b[0] for x, y in zip(base, res) for a, b in zip(x, y)) if same >= 0 else -1
    print(f"{name}: CPU {1000 * c / len(ims):.0f} ms/ページ、待ち {1000 * w / len(ims):.0f} ms/ページ({c / w:.1f} コアぶん)| 今の設定と同じ行(読み・要確認・読み手) {same}/{n}、読みだけ {txt}/{n} | 押印 {ns}", flush=True)
