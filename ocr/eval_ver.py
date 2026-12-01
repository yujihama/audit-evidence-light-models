"""「読めたかどうかを当てるモデル」を、検証データ C の行で採点する。行の正誤の決め方は second_opinion.py と同じ(その行に重なる正解の語が、読みに全部入っているか)。
  比べる相手: 読み手の自信の平均、自信の最小、2 人目の読み手(g1)との食い違い。
usage: python eval_ver.py DET.onnx CHECK.onnx MAIN_LINE_FAST.onnx SECOND_LINE_FAST.onnx VER.pt [VER.pt ...]   (PART=dev|test)"""
import os, sys
import pin
import numpy as np, cv2, torch, onnxruntime as ort
import wordeval as W
from ocr_pipe import LineDet, crop, order, fix_kana, fix_o0
from checks import LineChecker
from train_ver import VerNet, Two, collate, auc, catch
det = LineDet(sys.argv[1]); chk = LineChecker(sys.argv[2]); part = os.environ.get("PART", "dev")


def load(f): so = ort.SessionOptions(); so.intra_op_num_threads = 4; return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]), open(os.path.join(os.path.dirname(os.path.abspath(f)), "chars.txt"), encoding="utf-8").read().rstrip("\n")


R1 = load(sys.argv[3]); R2 = load(sys.argv[4]); tw = Two(R1[1], R2[1]); nets = []
for f in sys.argv[5:]: ck = torch.load(f, map_location="cpu"); n = VerNet(ck["nc"], ck["mode"], ck.get("two", False)); n.load_state_dict(ck["sd"]); nets.append(n.eval())


def read_raw(cs, rd):
    """→ [(文字, 字種の番号 [T], 自信 [T])]。build_ver.py と同じ読み方。"""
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


rows = []   # (正しいか, 自信の平均, 自信の最小, 2 人目と一致, モデルの点数...)
for i in sorted(W.WORDS):
    if W.is_wdev(i) != (part == "dev"): continue
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(g)
    if len(Q) == 0: continue
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); G = g; R = Q
    if float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()): G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k][:, :640] for k in keep]
    if not cs: continue
    P = chk(cs); wt = np.array([c.shape[1] for c in cs], np.float32)
    if float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum()): cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
    raw = read_raw(cs, R1); raw2 = read_raw(cs, R2); T = [W.norm(r[0]) for r in raw]; t2 = [W.norm(r[0]) for r in raw2]; Lb = np.array([[Q[k][:, 0].min(), Q[k][:, 1].min(), Q[k][:, 0].max(), Q[k][:, 1].max()] for k in keep]); ok = np.ones(len(cs), bool); has = np.zeros(len(cs), bool)
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        gt = W.norm(t)
        if not gt: continue
        iw = np.clip(np.minimum(Lb[:, 2], x1) - np.maximum(Lb[:, 0], x0), 0, None); ih = np.clip(np.minimum(Lb[:, 3], y1) - np.maximum(Lb[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
        if len(k) == 1: has[k[0]] = True; ok[k[0]] &= gt in T[k[0]]
    ks = np.where(has)[0]
    if len(ks) == 0: continue
    b1 = [(cs[k], raw[k][1], raw[k][2], 0, 0) for k in ks]; b2 = [r + tw(r[1], raw2[k][1], raw2[k][2]) for r, k in zip(b1, ks)]; ps = []
    with torch.no_grad():
        for n in nets: t = collate(b2 if n.two else b1); ps.append(torch.sigmoid(n(*(t[:4] + t[6:]))).numpy())
    for j, k in enumerate(ks):
        nb = raw[k][1] > 0; c = raw[k][2][nb].astype(np.float32) / 255 if nb.any() else np.zeros(1); rows.append([ok[k], c.mean(), c.min(), t2[k] == T[k]] + [p[j] for p in ps])
A = np.array(rows, np.float32); y = (A[:, 0] > 0).astype(np.float32); err = y == 0; print(f"{part}: 行 {len(A)}、主の読み手の誤り {int(err.sum())} ({err.mean():.2%})")
dis = A[:, 3] == 0; print(f"  2 人目と食い違い: 要確認 {dis.mean():.1%}、誤りのうち拾える {(dis & err).sum() / max(err.sum(), 1):.1%}、残りの誤り率 {err[~dis].mean():.2%}")
names = ["自信の平均", "自信の最小", "食い違い、その中は自信の最小の順"] + [os.path.basename(os.path.dirname(f)) for f in sys.argv[5:]]; S = [A[:, 1], A[:, 2], A[:, 2] - dis] + [A[:, 4 + j] for j in range(len(nets))]
for nm, s in zip(names, S):
    print(f"  {nm}: AUC {auc(y, s):.4f} | " + " | ".join(f"要確認 {r:.0%} → 拾える {catch(y, s, r)[0]:.1%}、残り {catch(y, s, r)[1]:.2%}" for r in (0.03, 0.05, float(dis.mean()), 0.15, 0.2)))
np.save(f"ver_eval_{part}.npy", A)
