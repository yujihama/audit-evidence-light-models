"""読みにくくしたページの行に、正確な正解を付ける(読みにくいページ専門の読み手の学習・採点用)。
  元のきれいなページで行を検出して読み、書いた文字列に一致した行だけを使う。読みにくくしたページは、元ページと画像の位置合わせ(射影変換)をして、同じ行を切り抜く。
  位置合わせの一致度が低いページは使わない。 usage: python build_hard.py SRC_DIR EDIT_DIR DET.onnx LINE_FAST.onnx OUT.pkl   → [(元ページ番号, 見た目, 手書き風か, 行の画像, 正解の文字列)]"""
import glob, json, os, pickle, sys
import pin
import numpy as np, cv2
import wordeval as W
import ocrsynth as S
from ocr_pipe import LineDet, LineReader, crop
S.set_charset("v3"); src, edit = sys.argv[1:3]; det = LineDet(sys.argv[3]); rd = LineReader(sys.argv[4]); rows = []; st = {}; small = lambda g: cv2.GaussianBlur(cv2.resize(g, (480, 672), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32) / 255
for n, f in enumerate(sorted(glob.glob(f"{src}/p*.png"))):
    pid = os.path.basename(f)[:-4]; meta = json.load(open(f"{src}/{pid}.json", encoding="utf-8")); G = {W.norm(s): s for s in meta["strings"] if W.norm(s)}; g0 = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); Q = det(g0); cr = [crop(g0, q) for q in Q]; keep = [k for k, c in enumerate(cr) if c is not None]
    if not keep: continue
    T, _ = rd([cr[k] for k in keep]); gt = [(Q[k], S.to_label(G[W.norm(t)])) for k, t in zip(keep, T) if W.norm(t) in G]; gt = [(q, l) for q, l in gt if l and S.OTHER not in l]; s0 = small(g0)
    for e in sorted(glob.glob(f"{edit}/{pid}_*.jpg")):
        style = os.path.basename(e)[:-4].split("_")[1]; g1 = cv2.imdecode(np.fromfile(e, np.uint8), cv2.IMREAD_GRAYSCALE); s = st.setdefault(style, [0, 0, 0]); s[0] += 1
        if g1.shape != g0.shape: g1 = cv2.resize(g1, (g0.shape[1], g0.shape[0]))
        try: cc, M = cv2.findTransformECC(s0, small(g1), np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)   # 元 → 読みにくい版 の対応
        except cv2.error: continue
        if cc < 0.35: continue
        sx = g0.shape[1] / 480; sy = g0.shape[0] / 672; A = np.diag([sx, sy, 1]) @ M.astype(np.float64) @ np.diag([1 / sx, 1 / sy, 1]); s[1] += 1
        for q, l in gt:
            p = cv2.perspectiveTransform(q.reshape(1, 4, 2).astype(np.float64), A)[0].astype(np.float32); a = crop(g1, p)
            if a is not None and a.shape[1] <= 640: rows.append((int(pid[1:]), style, meta["hand"], a, l)); s[2] += 1
    if n % 50 == 0: print(n, len(rows), flush=True)
pickle.dump(rows, open(sys.argv[5], "wb")); print("見た目ごとの(ページ、位置合わせできたページ、行):", st); print("HARD DONE", len(rows))
