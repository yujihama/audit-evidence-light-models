"""行検出をノイズに強く学習し直すための手本(管理簿 7-29 節): 公開の実ページ(DATA_DIR/u_*)と、自分で描いたきれいなページ(imggen/src)に、
今の general の行検出(d5c_8k、長辺 2560・1.5 倍で 1 回)の枠を付ける。あわせて、ノイズ検知モデル n1 の見積もり(余計な行の本数)も測る(ノイズの多い実ページは、手本そのものに余計な枠が混じるので、学習から外すため)。
  → DATA_DIR/boxes3.pkl({"box": {ファイル: 枠 [N, 4, 2]}, "noise": {ファイル: 見積もり}, "size": {ファイル: (h, w)}})。検証データは使わない。 usage: python det_teach3.py DATA_DIR [プロセス数=12]"""
import glob, os, pickle, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 12


def init():
    global det, nm
    os.chdir(HERE); sys.path.insert(0, HERE); import pin, cv2; cv2.setNumThreads(1)
    from ocr_pipe import LineDet; import auto_profile as AP
    det = LineDet("models/d5c_8k/det.onnx", threads=1, limit=2560); nm = AP.NoiseModel(os.path.join(HERE, "models/n1/noise.onnx"), threads=1)


def one(f):
    import cv2, numpy as np
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); Q = det(g, up=1.5); return f, np.asarray(Q, np.float32).reshape(-1, 4, 2), float(nm(g)), g.shape


if __name__ == "__main__":
    fs = sorted(glob.glob(f"{out}/u_*/*.jpg")) + sorted(glob.glob(os.path.join(HERE, "..", "imggen", "src", "p*.png"))); t = time.time(); B = {"box": {}, "noise": {}, "size": {}}; n = 0
    with Pool(N, initializer=init) as p:
        for i, (f, q, s, hw) in enumerate(p.imap(one, fs, chunksize=4)):
            k = os.path.relpath(f, out).replace("\\", "/") if "imggen" not in f.replace("\\", "/").split("/")[-3:] else "src/" + os.path.basename(f); B["box"][k] = q; B["noise"][k] = s; B["size"][k] = hw; n += len(q)
            if i % 500 == 0: print("手本", i, "/", len(fs), round(time.time() - t), "秒 | 枠", n, flush=True)
    pickle.dump(B, open(f"{out}/boxes3.pkl", "wb")); import numpy as np; v = np.array([B["noise"][k] for k in B["box"] if not k.startswith("src/")])
    print("ページ", len(B["box"]), "枠", n, round(time.time() - t), "秒 | 実ページのノイズの見積もり: 10 本以上", int((v >= 10).sum()), "20 本以上", int((v >= 20).sum()), "40 本以上", int((v >= 40).sum()), "/", len(v))
