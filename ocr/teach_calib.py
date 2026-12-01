"""教師(PP-OCRv5)の箱が、字のインクに対してどれだけ緩いかを測る(教師の箱を「インクの外接四角形」の約束にそろえるため)。 usage: python teach_calib.py NAME [NAME ...]"""
import glob, json, sys
import numpy as np, cv2
R = "../data"; T = []; B = []; L = []; Rr = []; rng = np.random.default_rng(0)
for name in sys.argv[1:]:
    tj = {}
    for f in glob.glob(f"teach/{name}.*.json"): tj.update(json.load(open(f, encoding="utf-8")))
    for fn in rng.choice(sorted(tj), min(40, len(tj)), replace=False):
        g = cv2.imdecode(np.fromfile(f"{R}/{name}/{fn}", np.uint8), cv2.IMREAD_GRAYSCALE); v = tj[fn]
        for q, sc in zip(v["boxes"], v["scores"]):
            q = np.array(q); x0, y0 = q.min(0); x1, y1 = q.max(0); h = y1 - y0; w = x1 - x0
            if sc < 0.9 or h < 10 or w < 2 * h or abs(q[1, 1] - q[0, 1]) > 2: continue
            a = g[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
            if a.size == 0 or a.std() < 12: continue
            b = a < cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]; rows = b.mean(1); rows[rows > 0.7] = 0; cols = b.mean(0); cols[cols > 0.9] = 0; ys = np.where(rows > 0.02)[0]; xs = np.where(cols > 0.02)[0]
            if len(ys) < 3 or len(xs) < 3: continue
            T.append(ys[0] / h); B.append((len(rows) - 1 - ys[-1]) / h); L.append(xs[0] / h); Rr.append((len(cols) - 1 - xs[-1]) / h)
p = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(3).tolist(); print("箱", len(T), "| 上の余白/高さ", p(T), "| 下", p(B), "| 左", p(L), "| 右", p(Rr))
