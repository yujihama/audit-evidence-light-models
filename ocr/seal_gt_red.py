"""検証データ C のページから、赤いインクのかたまり(押印の候補)を色だけで拾う。押印の位置の正解を作る下準備(このあと一覧画像を目で見て、押印でないものを外す)。モデルは使わない。
usage: python seal_gt_red.py OUT.json SHEET_PREFIX"""
import glob, json, sys
import numpy as np, cv2
out = []; tiles = []; ncolor = 0
for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4]); im = cv2.imread(f, cv2.IMREAD_COLOR); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]; ncolor += int(S.mean() > 3)
    red = (((H <= 12) | (H >= 165)) & (S >= 60) & (V >= 70)).astype(np.uint8); grp = cv2.dilate(red, np.ones((9, 9), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    for k in range(1, n):
        x, y, w, h, _ = st[k]; npx = int(red[y:y + h, x:x + w][lab[y:y + h, x:x + w] == k].sum())
        if w < 28 or h < 28 or npx < 150 or w > 0.5 * im.shape[1] or h > 0.4 * im.shape[0]: continue
        x0, y0, x1, y1 = x + 4, y + 4, x + w - 4, y + h - 4; out.append({"page": i, "box": [int(x0), int(y0), int(x1), int(y1)], "red": npx}); m = int(0.2 * max(w, h)); c = im[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]; s = 120 / max(c.shape[:2]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1))); t = np.full((140, 124, 3), 255, np.uint8); t[18:18 + c.shape[0], 2:2 + c.shape[1]] = c; cv2.putText(t, f"{len(out) - 1} p{i}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1); tiles.append(t)
json.dump(out, open(sys.argv[1], "w"), indent=0); print("色つきのページ", ncolor, "赤いかたまり", len(out), "ページ数", len({o["page"] for o in out}))
for s in range(0, len(tiles), 80):
    part = tiles[s:s + 80]; part += [np.full((140, 124, 3), 255, np.uint8)] * (-len(part) % 10); cv2.imwrite(f"{sys.argv[2]}_{s // 80:02d}.jpg", np.concatenate([np.concatenate(part[r:r + 10], 1) for r in range(0, len(part), 10)]))
