"""読めなかった語の行について、検出の箱(赤)をページ画像に重ねた拡大図と、読み取りに渡した切り抜きを並べる。 usage: python view_cut.py RESULT.json PAGE OUT.png [語に含まれる文字列 ...]"""
import json, sys
import numpy as np, cv2
import wordeval as W
from ocr_pipe import crop
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; i = int(sys.argv[2]); keys = sys.argv[4:]; g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in res[i]]); rows = []; n = 0
for (x0, y0, x1, y1, t, _), s in zip([w for w in W.WORDS[i]["words"] if W.norm(w[4])], W.score_page(W.WORDS[i]["words"], res[i])):
    if s[1] or not s[3] or n >= 12 or (keys and not any(k in s[6] for k in keys)): continue
    iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = int(np.argmax(iw * ih)); bx = L[k]; m = 30
    a = cv2.cvtColor(g[max(0, int(bx[1]) - m):int(bx[3]) + m, max(0, int(bx[0]) - m):int(bx[2]) + m], cv2.COLOR_GRAY2BGR); off = np.array([max(0, int(bx[0]) - m), max(0, int(bx[1]) - m)])
    cv2.polylines(a, [np.round(np.array(res[i][k]["box"]) - off).astype(np.int32)], True, (0, 0, 255), 1); cv2.rectangle(a, (int(x0 - off[0]), int(y0 - off[1])), (int(x1 - off[0]), int(y1 - off[1])), (0, 160, 0), 1)
    c = cv2.cvtColor(crop(g, res[i][k]["box"]), cv2.COLOR_GRAY2BGR); sc = 2; a = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)[:160, :600]; c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)[:, :600]
    blk = np.full((a.shape[0] + c.shape[0] + 12, 620, 3), 150, np.uint8); blk[4:4 + a.shape[0], 4:4 + a.shape[1]] = a; blk[8 + a.shape[0]:8 + a.shape[0] + c.shape[0], 4:4 + c.shape[1]] = c; rows.append(blk); n += 1; print(n, "正:", s[6], "| 読:", s[7][:40])
cv2.imwrite(sys.argv[3], np.concatenate(rows)); print("saved", sys.argv[3])
