"""seal_gt_red.py の拾いもれ対策: 薄い朱色の印影も拾えるよう、色の濃さではなく「紙の色より赤い」画素(Lab の a が紙の中央値より高い)でかたまりを拾う。
  前回(RED.json)と重なるかたまりは省き、新しく拾えたものだけを一覧画像にする。 usage: python seal_gt_red2.py RED.json OUT.json SHEET_PREFIX"""
import glob, json, sys
import numpy as np, cv2
old = json.load(open(sys.argv[1])); byp = {}
for o in old: byp.setdefault(o["page"], []).append(o["box"])
out = []; tiles = []
for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4]); im = cv2.imread(f, cv2.IMREAD_COLOR)
    if int((cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1] > 25).sum()) < 150: continue
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.int16); a = lab[..., 1] - int(np.median(lab[..., 1])); b = lab[..., 2] - int(np.median(lab[..., 2])); red = ((a >= 7) & (a >= b - 2)).astype(np.uint8); red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    grp = cv2.dilate(red, np.ones((9, 9), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    for k in range(1, n):
        x, y, w, h, _ = st[k]; npx = int(red[y:y + h, x:x + w][lb[y:y + h, x:x + w] == k].sum())
        if w < 28 or h < 28 or npx < 120 or w > 0.5 * im.shape[1] or h > 0.4 * im.shape[0] or max(w, h) > 6 * min(w, h): continue
        x0, y0, x1, y1 = int(x + 4), int(y + 4), int(x + w - 4), int(y + h - 4)
        if any(min(x1, B[2]) > max(x0, B[0]) and min(y1, B[3]) > max(y0, B[1]) for B in byp.get(i, [])): continue   # 前回のかたまりと重なる
        out.append({"page": i, "box": [x0, y0, x1, y1], "red": npx}); m = int(0.25 * max(w, h)); c = im[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]; s = 120 / max(c.shape[:2]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1))); t = np.full((140, 124, 3), 255, np.uint8); t[18:18 + c.shape[0], 2:2 + c.shape[1]] = c; cv2.putText(t, f"{len(out) - 1} p{i}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1); tiles.append(t)
json.dump(out, open(sys.argv[2], "w"), indent=0); print("新しいかたまり", len(out), "ページ数", len({o["page"] for o in out}))
for s in range(0, len(tiles), 100):
    part = tiles[s:s + 100]; part += [np.full((140, 124, 3), 255, np.uint8)] * (-len(part) % 10); cv2.imwrite(f"{sys.argv[3]}_{s // 100:02d}.jpg", np.concatenate([np.concatenate(part[r:r + 10], 1) for r in range(0, len(part), 10)]))
