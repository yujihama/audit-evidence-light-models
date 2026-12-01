"""手元 PC(Windows)で、画面に出ない処理が高効率コアだけに寄せられて遅くなるのを防ぐ: 高性能コア(論理 0〜15)に固定する。別の PC では環境変数 AFFINITY=0 で無効にする。採点・計測用のスクリプトの先頭で import する。"""
import os
if os.name == "nt" and os.environ.get("AFFINITY", "FFFF") != "0":
    import ctypes
    _k = ctypes.WinDLL("kernel32"); _k.GetCurrentProcess.restype = ctypes.c_void_p; _k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; _k.SetProcessAffinityMask(_k.GetCurrentProcess(), int(os.environ.get("AFFINITY", "FFFF"), 16))
