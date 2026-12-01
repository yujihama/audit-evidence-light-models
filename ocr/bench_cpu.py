"""CPU の使用量(CPU 時間 = 全スレッドが計算に使った時間の合計)を、設定ごと・段ごとに測る。待ち時間(壁時計)も出す。検証データ C から等間隔に取ったページで測る。
  段ごとの内訳: 直列で動かし、各段の前後の CPU 時間(time.process_time)の差を取る。
  環境変数 SPIN=0 で、onnxruntime の「計算の合間にスレッドを空回りさせて待つ」動きを止める。
usage: python bench_cpu.py [STEP=10]"""
import glob, os, sys, time, types
import pin
import onnxruntime as ort
_SO = ort.SessionOptions


def _so():
    so = _SO()
    if os.environ.get("SPIN", "1") == "0": so.add_session_config_entry("session.intra_op.allow_spinning", "0"); so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


ort.SessionOptions = _so
import cv2
import checks
from checks import OcrPlus, SealPlus
M = ("models/g3f/line_fast.onnx", "models/d4/det.onnx", "models/c2/check.onnx"); A = dict(second="models/g1/line_fast.onnx", route=("models/v3/ver.onnx", "models/h1/line_fast.onnx"))
fs = sorted(glob.glob("cpages/*.jpg"))[::int(sys.argv[1]) if len(sys.argv) > 1 else 10]; ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fs]


def run(name, kw, threads=4):
    P = OcrPlus(*M, threads=threads, **A, **kw); S = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=threads); P(ims[0], {}, seal=S)
    c0, w0 = time.process_time(), time.time(); out = []
    for im in ims: info = {}; out.append(P(im, info, seal=S))
    c, w = time.process_time() - c0, time.time() - w0; print(f"{name}: CPU {1000 * c / len(ims):.0f} ms/ページ、待ち時間 {1000 * w / len(ims):.0f} ms/ページ、CPU ÷ 待ち = {c / w:.1f} コアぶん", flush=True); return out


def stages(threads=1):
    """直列・スレッド数 threads で、段ごとの CPU 時間"""
    checks.time = types.SimpleNamespace(time=time.process_time)   # OcrPlus の段ごとの計時を CPU 時間にする
    P = OcrPlus(*M, threads=threads, **A, par=False); S = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=threads); P(ims[0]); S(ims[0]); P.t = [0.0] * 7
    s1 = s2 = s3 = 0.0
    for im in ims:
        P(im)
        t = time.process_time(); S.pipe.t = [0.0, 0.0]; r = S.pipe(im); s1 += S.pipe.t[0]; s2 += S.pipe.t[1]; t1 = time.process_time(); S.chk(r); s3 += time.process_time() - t1
    checks.time = time; n = len(ims); names = ["行の検出", "切り抜き", "行の確認", "主の読み手 g3f", "抽出漏れの確認", "2 人目の読み手 g1", "振り分け v3 + 読み直し h1"]
    tot = sum(P.t) + s1 + s2 + s3; print(f"段ごとの CPU 時間(直列、1 段 {threads} スレッド。合計 {1000 * tot / n:.0f} ms/ページ):")
    for nm, v in list(zip(names, P.t)) + [("押印を探す s1", s1), ("印影だけにする s2", s2), ("押印を確かめる s3d + s3f", s3)]: print(f"  {nm}: {1000 * v / n:.0f} ms/ページ({v / tot:.0%})")


print(f"ページ {len(ims)}、SPIN={os.environ.get('SPIN', '1')}")
if os.environ.get("STAGES", "1") == "1": stages(1)
run("今のデモの設定(段を並列 + まとまり並列、読み手 2 スレッド、ほか 4 スレッド)", dict(par=True, read_threads=2, batch_par=True))
run("直列、1 段 4 スレッド", dict(par=False))
run("直列、1 段 1 スレッド", dict(par=False), threads=1)
