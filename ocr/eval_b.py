"""B(画像のまま字の地図を出すモデル)を検証データ C のページで動かす(CPU、onnxruntime)。行の位置を探す処理は使わない。
usage: python eval_b.py DENSE.onnx PAGES_DIR c_state.pkl TAG [THREADS=4] [SCALE=1.0]
  c_state.pkl の TXT に TAG(地図から復元した文字)を足し、照合用の確率(行ごと)を TAG.lp.pkl に保存する。"""
import glob, os, pickle, sys, time
import numpy as np, cv2, onnxruntime as ort
import ocrsynth as S
from dense_decode import decode_map, group_lines, lines_text, pack

so = ort.SessionOptions(); so.intra_op_num_threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4; sess = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"]); scale = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
st = pickle.load(open(sys.argv[3], "rb")); tag = sys.argv[4]; T = {}; LP = {}; t_net = t_dec = 0.0; nch = 0; n = len(st["RC"])
for i in range(n):
    g = cv2.imread(f"{sys.argv[2]}/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE)
    if scale != 1.0: g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = g.shape; H, W = (h + 15) // 16 * 16, (w + 15) // 16 * 16; x = np.ones((1, 1, H, W), np.float32); x[0, 0, :h, :w] = g.astype(np.float32) / 255.0
    t = time.time(); m = sess.run(None, {"image": x})[0][0]; t_net += time.time() - t; t = time.time(); ch = decode_map(m); ln = group_lines(ch); T[i] = "\n".join(lines_text(ln)); LP[i] = pack(ln).astype(np.float16); t_dec += time.time() - t; nch += len(ch)
layer = st["TXT"]["layer"]; st["TXT"][tag] = {i: T[i] + "\n" + layer.get(i, "") for i in T}; pickle.dump(st, open(sys.argv[3], "wb")); pickle.dump(LP, open(os.path.join(os.path.dirname(sys.argv[3]) or ".", tag + ".lp.pkl"), "wb"))
print(f"pages {n} 字/page {nch / n:.0f} | モデル {1000 * t_net / n:.0f} ms/page, 復元 {1000 * t_dec / n:.0f} ms/page"); print(T[2][:400])
