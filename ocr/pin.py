"""手元 PC(Windows)で、画面に出ない処理が高効率コアだけに寄せられて遅くなるのを防ぐ: 高性能コア(論理 0〜15)に固定する。別の PC では環境変数 AFFINITY=0 で無効にする。採点・計測用のスクリプトと簡易アプリの先頭で import する。あわせて numpy の行列計算を 1 スレッドにする。"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")   # numpy の行列計算は 1 スレッドで(小さな計算でスレッドを立てると、待ちの空回りで CPU を余計に使う)。numpy より先に import すること
try:   # OpenCV の画像処理も 1 スレッドに(小さな処理でスレッドを立てると、待ちで CPU を余計に使う)
    import cv2; cv2.setNumThreads(int(os.environ.get("CV_THREADS", 1)))
except Exception: pass
if os.name == "nt" and os.environ.get("AFFINITY", "FFFF") != "0":
    import ctypes
    _k = ctypes.WinDLL("kernel32"); _k.GetCurrentProcess.restype = ctypes.c_void_p; _k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; _k.SetProcessAffinityMask(_k.GetCurrentProcess(), int(os.environ.get("AFFINITY", "FFFF"), 16))
