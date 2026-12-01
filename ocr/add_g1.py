"""ver/tr.K.pkl の各行を 2 人目の読み手(g1)にも読ませ、字種の番号と自信を ver/g1.K.pkl に保存する。 usage: python add_g1.py DATA_PREFIX G1_LINE_FAST.onnx"""
import glob, pickle, sys
import pin
import numpy as np, onnxruntime as ort
pre, onnx = sys.argv[1:3]; so = ort.SessionOptions(); so.intra_op_num_threads = 8; sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])


def read2(cs):
    """行画像の一覧 → [(字種の番号 int16 [T2], 自信 uint8 [T2])](T2 は 4 画素に 1 コマ)"""
    out = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
    for s in range(0, len(o), 64):
        ids = o[s:s + 64]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        idx, conf = sess.run(None, {"image": x}); T = idx.shape[1]
        for k, i in enumerate(ids): m = min(T, (cs[i].shape[1] * T + w - 1) // w + 1); out[i] = (idx[k, :m].astype(np.int16), np.round(conf[k, :m] * 255).astype(np.uint8))
    return out


if __name__ == "__main__":
    for f in sorted(glob.glob(pre + ".*.pkl")):
        rows = pickle.load(open(f, "rb")); pickle.dump(read2([r[0] for r in rows]), open(f.replace("tr.", "g1."), "wb")); print(f, len(rows), flush=True)
    print("G1 DONE", flush=True)
