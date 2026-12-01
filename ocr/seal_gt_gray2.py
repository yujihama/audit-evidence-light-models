"""白黒のページの押印の候補を、目で見られる数まで絞る(seal_gt_gray.py の候補は 5,000 個超で、ほとんどが紙の汚れや罫線だった)。残すのは次の 2 種類:
  (a) 形で探した円のうち、円周の 6 割以上にインクがあり、中にも字があるもの(モデルは使わない。丸い認印・日付印向け)
  (b) 探すモデルが出した領域のうち、確かめるモデル s3b が印影である確率を 0.3 以上と出したもの(角印・受領印など丸くない印影向け。(a) と重なるものは省く)
usage: python seal_gt_gray2.py GT_COLOR.json CAND.json OUT.json SHEET_PREFIX"""
import glob, json, sys
import numpy as np, cv2, onnxruntime as ort
done = set(int(k) for k in json.load(open(sys.argv[1], encoding="utf-8"))); C = {}
for o in json.load(open(sys.argv[2])): C.setdefault(o["page"], []).append(o)
S3 = ort.InferenceSession("models/s3b/s3.onnx", providers=["CPUExecutionProvider"]); out = []; tiles = []


def crop_sq(im, b, m=0.16):
    H, W = im.shape[:2]; x0, y0, x1, y1 = b; side = int(max(x1 - x0, y1 - y0) * (1 + 2 * m)) + 2; cx, cy = (x0 + x1) // 2, (y0 + y1) // 2; X0, Y0 = cx - side // 2, cy - side // 2; cv = np.full((side, side, 3), 255, np.uint8); xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X0 + side, W), min(Y0 + side, H)
    if xa < xb and ya < yb: cv[ya - Y0:yb - Y0, xa - X0:xb - X0] = im[ya:yb, xa:xb]
    return cv


def ring(ink, x, y, r):
    H, W = ink.shape; best = 0.0; t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for rr in np.arange(r - 3, r + 3.5, 1.0):
        xs = np.clip((x + rr * np.cos(t)).astype(int), 1, W - 2); ys = np.clip((y + rr * np.sin(t)).astype(int), 1, H - 2); hit = np.zeros(120, bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1): hit |= ink[ys + dy, xs + dx]
        best = max(best, float(hit.mean()))
    x0, y0, x1, y1 = max(int(x - r), 0), max(int(y - r), 0), min(int(x + r), W), min(int(y + r), H); a = ink[y0:y1, x0:x1]; yy, xx = np.mgrid[y0:y1, x0:x1]; inner = (xx - x) ** 2 + (yy - y) ** 2 < (0.7 * r) ** 2; fill = float(a[inner].mean()) if inner.any() else 0
    return best if 0.03 < fill < 0.5 else 0.0


for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4])
    if i in done: continue
    im = cv2.imread(f, cv2.IMREAD_COLOR); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12) > 0; keep = []
    cs, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)   # 輪郭がほぼ真円で、中が空いているインクのかたまり
    for ct in cs:
        x, y, w, h = cv2.boundingRect(ct)
        if not (34 <= w <= 150 and 34 <= h <= 150 and 0.85 < w / h < 1.18): continue
        A = cv2.contourArea(ct); P = cv2.arcLength(ct, True); circ = 4 * np.pi * A / max(P * P, 1); fill = float(ink[y:y + h, x:x + w].mean())
        if circ >= 0.72 and A >= 0.6 * w * h and 0.06 < fill < 0.6: keep.append({"page": i, "box": [int(x), int(y), int(x + w), int(y + h)], "src": "circle", "ring": round(float(circ), 2)})
    for o in C.get(i, []):
        if "m" not in o["src"]: continue
        b = o["box"]
        if any(min(b[2], q["box"][2]) > max(b[0], q["box"][0]) and min(b[3], q["box"][3]) > max(b[1], q["box"][1]) for q in keep): continue
        x = cv2.cvtColor(cv2.resize(crop_sq(im, b), (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0; p = float(S3.run(None, {"image": x})[0][0])
        if p >= 0.3: keep.append({"page": i, "box": b, "src": "model", "p": round(p, 3)})
    for o in keep:
        out.append(o); c2 = cv2.resize(crop_sq(im, o["box"], 0.3), (120, 120), interpolation=cv2.INTER_AREA); t = np.full((140, 124, 3), 255, np.uint8); t[18:138, 2:122] = c2; cv2.putText(t, f"{len(out) - 1} p{i} {o['src'][0]}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1); tiles.append(t)
json.dump(out, open(sys.argv[3], "w"), indent=0); print("残した候補", len(out), "円", sum(o["src"] == "circle" for o in out), "モデル", sum(o["src"] == "model" for o in out), "ページ", len({o["page"] for o in out}))
for s in range(0, len(tiles), 100):
    part = tiles[s:s + 100]; part += [np.full((140, 124, 3), 255, np.uint8)] * (-len(part) % 10); cv2.imwrite(f"{sys.argv[4]}_{s // 100:02d}.jpg", np.concatenate([np.concatenate(part[r:r + 10], 1) for r in range(0, len(part), 10)]))
