"""読み誤りを見つける「2 人目の読み手」の効果を測る。同じ行の切り抜きを別の読み取りモデルにも読ませ、読みが食い違った行を「要確認」にする。
usage: python second_opinion.py DET.onnx CHECK.onnx MAIN_LINE.onnx SECOND_LINE.onnx [SECOND_LINE.onnx ...] [dev|test は環境変数 PART]
  比べ方は大文字・小文字と空白を無視。主の読み手の行の正誤は conf_curve.py と同じ決め方。"""
import os, sys
import pin
import numpy as np, cv2
import wordeval as W
from ocr_pipe import LineDet, LineReader, crop, order
from checks import LineChecker
det = LineDet(sys.argv[1]); chk = LineChecker(sys.argv[2]); rds = [LineReader(f) for f in sys.argv[3:]]; part = os.environ.get("PART", "dev"); rows = []   # (主の自信, 主が正しいか, [2 人目と一致するか...])
for i in sorted(W.WORDS):
    if W.is_wdev(i) != (part == "dev"): continue
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(g)
    if len(Q) == 0: continue
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); G = g; R = Q
    if float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()): G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k] for k in keep]
    if not cs: continue
    P = chk(cs); wt = np.array([c.shape[1] for c in cs], np.float32)
    if float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum()): cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
    out = [r(cs) for r in rds]; T = [W.norm(t) for t in out[0][0]]; Lb = np.array([[Q[k][:, 0].min(), Q[k][:, 1].min(), Q[k][:, 0].max(), Q[k][:, 1].max()] for k in keep]); ok = np.ones(len(cs), bool); has = np.zeros(len(cs), bool)
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        gt = W.norm(t)
        if not gt: continue
        iw = np.clip(np.minimum(Lb[:, 2], x1) - np.maximum(Lb[:, 0], x0), 0, None); ih = np.clip(np.minimum(Lb[:, 3], y1) - np.maximum(Lb[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
        if len(k) == 1: has[k[0]] = True; ok[k[0]] &= gt in T[k[0]]
    for k in np.where(has)[0]: rows.append([out[0][1][k], ok[k]] + [W.norm(o[0][k]) == T[k] for o in out[1:]])
A = np.array(rows, np.float32); c = A[:, 0]; ok = A[:, 1] > 0; err = ~ok; print(f"{part}: 行 {len(A)}、主の読み手の誤り {err.sum()} ({err.mean():.2%})")
rep = lambda name, f: print(f"  {name}: 要確認の行 {f.mean():.1%}、読み誤りのうち拾える割合 {(f & err).sum() / max(err.sum(), 1):.1%}、残りの行の誤り率 {err[~f].mean():.2%}")
for j, f in enumerate(sys.argv[4:]):
    d = A[:, 2 + j] == 0; rep(f"2 人目({f.split('/')[-2]})と食い違い", d); rep(f"  食い違い または 自信 0.9 未満", d | (c < 0.9)); rep(f"  食い違い または 自信 0.95 未満", d | (c < 0.95))
if len(sys.argv) > 5: d = (A[:, 2:] == 0).any(1); rep("2 人目のどれかと食い違い", d); rep("  または 自信 0.9 未満", d | (c < 0.9))
