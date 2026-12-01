"""読みにくくしたページ(正解つき)の行を、「読めたかを当てるモデル」の学習・採点に使える形で書き出す。
  行の正誤は eval_gen.py と同じ(読みが、そのページに書いた文字列を 4 個まで続けたものに一致すれば正しい)。
  編集モデルが字を書き換えた疑いのある行(2 人の読み手が高い自信で同じ読みをしたのに正解と違う)には印を付ける。
usage: python gen_rows.py SRC_DIR EDIT_DIR DET.onnx MAIN_LINE_FAST.onnx SECOND_LINE_FAST.onnx OUT.pkl"""
import glob, json, os, pickle, sys
import pin
import numpy as np, cv2, onnxruntime as ort
import wordeval as W
from ocr_pipe import LineDet, crop, fix_kana, fix_o0
src, edit = sys.argv[1:3]; det = LineDet(sys.argv[3])


def load(f): so = ort.SessionOptions(); so.intra_op_num_threads = 4; return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]), open(os.path.join(os.path.dirname(os.path.abspath(f)), "chars.txt"), encoding="utf-8").read().rstrip("\n")


R1 = load(sys.argv[4]); R2 = load(sys.argv[5])


def read_raw(cs, rd):
    sess, chars = rd; out = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
    for s in range(0, len(o), 32):
        ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        idx, conf = sess.run(None, {"image": x}); T = idx.shape[1]
        for k, i in enumerate(ids):
            m = min(T, (cs[i].shape[1] * T + w - 1) // w + 1); row = idx[k, :m]; t = []; p = 0
            for c in row:
                if c != p and c: t.append(chars[c - 1])
                p = c
            out[i] = (fix_o0(fix_kana("".join(t))), row.astype(np.int16), np.round(conf[k, :m] * 255).astype(np.uint8))
    return out


def made_of(t, G, k=4):
    if not t: return False
    ok = {0: 0}
    for i in range(len(t)):
        if i not in ok or ok[i] >= k: continue
        for g in G:
            if t.startswith(g, i): j = i + len(g); ok[j] = min(ok.get(j, 9), ok[i] + 1)
    return len(t) in ok


files = sorted(glob.glob(f"{edit}/p*_*.jpg")) + sorted(glob.glob(f"{edit}/p*_*.png")) + sorted(glob.glob(f"{src}/p*.png")); rows = []; rec = {}
for n, f in enumerate(files):
    b = os.path.basename(f)[:-4]; pid, _, style = b.partition("_"); style = style or "clean"; meta = json.load(open(f"{src}/{pid}.json", encoding="utf-8")); G = sorted({W.norm(s) for s in meta["strings"] if W.norm(s)}, key=len, reverse=True)
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); Q = det(g); cs = [c[:, :640] for c in (crop(g, q) for q in Q) if c is not None]; r = rec.setdefault((style, meta["hand"]), [0, 0]); r[1] += len(G)
    if not cs: continue
    raw = read_raw(cs, R1); raw2 = read_raw(cs, R2); T = [W.norm(x[0]) for x in raw]; t2 = [W.norm(x[0]) for x in raw2]; r[0] += sum(s in "\n".join(T) for s in G)
    for k in range(len(cs)):
        if not T[k]: continue
        y = made_of(T[k], G); nb = raw[k][1] > 0; cmin = float(raw[k][2][nb].min()) / 255 if nb.any() else 0.0; sus = (not y) and T[k] == t2[k] and cmin > 0.9 and len(T[k]) >= 3
        rows.append({"page": int(pid[1:]), "style": style, "hand": meta["hand"], "crop": cs[k], "idx": raw[k][1], "cf": raw[k][2], "idx2": raw2[k][1], "cf2": raw2[k][2], "y": int(y), "sus": bool(sus), "t": T[k], "t2": t2[k]})
    if n % 100 == 0: print(n, len(files), len(rows), flush=True)
pickle.dump({"rows": rows, "rec": rec}, open(sys.argv[6], "wb")); print("GENROWS DONE", len(rows), "書き換えの疑い", sum(r["sus"] for r in rows))
