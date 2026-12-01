"""英字 O を 0 と読んだ行の切り抜きを並べる(開発用の半分)。 usage: python view_o.py RESULT.json OUT.png"""
import json, sys
import numpy as np, cv2
import wordeval as W
from ocr_pipe import crop
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; rows = []; seen = set()
for i in sorted(W.WORDS):
    if not W.is_wdev(i) or i not in res or len(rows) >= 26: continue
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in res[i]]); n = 0
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        gt = W.norm(t)
        if "O" not in gt or n >= 3: continue
        iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = int(np.argmax(iw * ih)); rd = W.norm(res[i][k]["text"])
        if gt in rd or gt.replace("O", "0") not in rd or (i, k) in seen: continue
        a = crop(g, res[i][k]["box"]); seen.add((i, k)); n += 1; b = np.linalg.norm(np.array(res[i][k]["box"][3]) - np.array(res[i][k]["box"][0]))
        rows.append(np.pad(a[:, :500], ((3, 3), (3, 503 - min(a.shape[1], 500))), constant_values=150)); print(len(rows), "p%d" % i, "箱の高さ %.0f" % b, "正:", gt, "| 読:", res[i][k]["text"], "| 自信", res[i][k]["conf"])
cv2.imwrite(sys.argv[2], cv2.resize(np.concatenate(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
