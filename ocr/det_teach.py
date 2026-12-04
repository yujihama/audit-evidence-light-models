"""行検出の作り直し用の手本: 公開の実ページに、今の general の検出(ふだんの大きさ + 2 倍の大きさの 2 回。ocr_pipe.merge_scales でまとめたもの)の枠を付ける。
  → DATA_DIR/boxes2.pkl({ファイル: 枠 [N, 4, 2]})。1 回の検出でこの枠を出せるように、生徒の行検出を学習する。 usage: python det_teach.py DATA_DIR [プロセス数=6]"""
import glob, os, pickle, sys, time
os.environ["AFFINITY"] = "0"
from multiprocessing import Pool
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
def init():
    global det, merge_scales
    import cv2; cv2.setNumThreads(1)
    from ocr_pipe import LineDet, merge_scales
    det = LineDet("models/d4/det.onnx", threads=1, limit=2560)
def one(f):
    import cv2, numpy as np
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); Q1 = det(g); Q = merge_scales(Q1, det(g, up=2.0)); return os.path.relpath(f, out), np.asarray(Q, np.float32).reshape(-1, 4, 2), len(Q1)
if __name__ == "__main__":
    fs = sorted(f for f in glob.glob(f"{out}/u_*/*.jpg")); t = time.time(); B = {}; n1 = n2 = 0
    with Pool(N, initializer=init) as p:
        for i, (k, q, m) in enumerate(p.imap(one, fs, chunksize=4)):
            B[k] = q; n1 += m; n2 += len(q)
            if i % 250 == 0: print("手本", i, "/", len(fs), round(time.time() - t), "秒 | 1 回目の枠", n1, "まとめた枠", n2, flush=True)
    pickle.dump(B, open(f"{out}/boxes2.pkl", "wb")); print("ページ", len(B), "1 回目の枠", n1, "まとめた枠", n2, round(time.time() - t), "秒")
