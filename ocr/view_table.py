"""表の構造の予測と正解を重ねた画像を作る(確認用)。左 = 正解(赤 = 表の箱、緑 = セル)、右 = 予測(赤 = 表の箱、青 = セル)、その右 = 地図(赤 = 領域、緑 = 行の区切り、青 = 列の区切り)。
usage: python view_table.py T1.onnx GT.json OUT.jpg PAGE [PAGE ...]"""
import json, sys
import pin
import numpy as np, cv2
from table_pipe import TableFinder


def rot_pts(pts, k, W, H):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def bbox(q): q = np.array(q).reshape(-1, 2); return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]


import os; TF = TableFinder(sys.argv[1], th_sep=float(os.environ.get("TH_SEP", 0.3)), q=float(os.environ["Q"]) if os.environ.get("Q") else None, th_reg=float(os.environ.get("TH_REG", 0.5)), min_mean=float(os.environ.get("MIN_MEAN", 0)), lines=os.environ.get("LINES") == "1", deskew=os.environ.get("DESKEW", "1") == "1"); GT = json.load(open(sys.argv[2], encoding="utf-8")); ori = json.load(open("tablegt/orient.json")); rows = []
for i in [int(v) for v in sys.argv[4:]]:
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); H, W = im.shape; side, up = ori[str(i)]; k = (1 if side else 0) + (2 if up else 0); pred, g = TF.oriented(im, side, up); a = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); b = a.copy()
    for t in GT[str(i)]["tables"]:
        x0, y0, x1, y1 = map(int, bbox(rot_pts(t["box"], k, W, H))); cv2.rectangle(a, (x0, y0), (x1, y1), (0, 0, 255), 3)
        for c in t["cells"]: x0, y0, x1, y1 = map(int, bbox(rot_pts(c[4], k, W, H))); cv2.rectangle(a, (x0, y0), (x1, y1), (0, 170, 0), 1)
    for t in pred:
        x0, y0, x1, y1 = map(int, t["box"]); cv2.rectangle(b, (x0, y0), (x1, y1), (0, 0, 255), 3)
        for c in t["cells"]: cv2.rectangle(b, (int(c[4]), int(c[5])), (int(c[6]), int(c[7])), (255, 0, 0), 1)
    P, f = TF.maps(g); m = (np.stack([P[2], P[1], P[0]], 2) * 255).astype(np.uint8); m = cv2.resize(m, (g.shape[1], g.shape[0]))
    sc = float(os.environ.get("SC", 0.45)); rows.append(cv2.resize(np.concatenate([a, b] + ([m] if os.environ.get("MAPS", "1") == "1" else []), 1), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
w = max(r.shape[1] for r in rows); cv2.imwrite(sys.argv[3], np.concatenate([np.pad(r, ((0, 6), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]))
