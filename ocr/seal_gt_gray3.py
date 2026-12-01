"""白黒でスキャンされたページの押印の候補を、1 個ずつの箱で拾う(このあと一覧画像を目で見て正解にする)。seal_gt_gray.py / gray2.py は箱が大きくまとまりすぎたので作り直し。
  (a) 探すモデル s1v3・s1v4 を、長辺 880 / 1100 / 1320 の 3 通りで動かして出た領域すべて(計 6 回ぶん。重なりの大きい箱は 1 つにする)のうち、確かめるモデル s3b が 0.1 以上、または s3c が 0.3 以上のもの
  (b) 輪郭がほぼ真円で中が空いているインクのかたまり(モデルを使わない。(a) と重ならないものだけ足す)
  モデルが 6 回とも見落とした押印で、輪郭が真円に見えないもの(罫線や字とつながったもの、角印)は、この正解から抜ける。 usage: python seal_gt_gray3.py GT_COLOR.json OUT.json SHEET_PREFIX"""
import glob, json, sys
import numpy as np, cv2, onnxruntime as ort
done = set(int(k) for k in json.load(open(sys.argv[1], encoding="utf-8"))); S1 = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]) for f in ("models/s1v3/s1.onnx", "models/s1v4/s1.onnx")]; S3 = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]) for f in ("models/s3b/s3.onnx", "models/s3c/s3.onnx")]; out = []; tiles = []


def crop_sq(im, b, m=0.16):
    H, W = im.shape[:2]; x0, y0, x1, y1 = b; side = int(max(x1 - x0, y1 - y0) * (1 + 2 * m)) + 2; cx, cy = (x0 + x1) // 2, (y0 + y1) // 2; X0, Y0 = cx - side // 2, cy - side // 2; cv = np.full((side, side, 3), 255, np.uint8); xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X0 + side, W), min(Y0 + side, H)
    if xa < xb and ya < yb: cv[ya - Y0:yb - Y0, xa - X0:xb - X0] = im[ya:yb, xa:xb]
    return cv


def iou(a, b): iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1]); return 0.0 if iw <= 0 or ih <= 0 else iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4])
    if i in done: continue
    im = cv2.imread(f, cv2.IMREAD_COLOR); rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); H, W = g.shape; B = []
    for L in (880, 1100, 1320):
        fz = L / max(H, W); small = cv2.resize(rgb, (int(W * fz), int(H * fz)), interpolation=cv2.INTER_AREA); h, w = small.shape[:2]; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32; x = np.full((1, 3, hp, wp), 1.0, np.float32); x[0, :, :h, :w] = small.transpose(2, 0, 1).astype(np.float32) / 255.0
        for s in S1:
            p = s.run(None, {"image": x})[0][0, 0]; n, lab, st, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), connectivity=8)
            for k in range(1, n):
                x0, y0, bw, bh, area = st[k]
                if area >= 12 and bw >= 4 and bh >= 3: B.append([int(v * 4 / fz) for v in (x0, y0, x0 + bw, y0 + bh)])
    B.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])); K = []
    for b in B:
        if b[2] - b[0] > 0.4 * W or b[3] - b[1] > 0.3 * H: continue
        if not any(iou(b, q) > 0.35 for q in K): K.append(b)
    keep = []
    if K:
        X = np.stack([cv2.cvtColor(cv2.resize(crop_sq(im, b), (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for b in K]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0; pb, pc = [s.run(None, {"image": X})[0] for s in S3]; keep = [{"page": i, "box": b, "src": "model", "pb": round(float(u), 3), "pc": round(float(v), 3)} for b, u, v in zip(K, pb, pc) if u >= 0.1 or v >= 0.3]
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12) > 0; cs, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for ct in cs:
        x, y, w, h = cv2.boundingRect(ct)
        if not (34 <= w <= 150 and 34 <= h <= 150 and 0.85 < w / h < 1.18): continue
        A = cv2.contourArea(ct); P = cv2.arcLength(ct, True); b = [int(x), int(y), int(x + w), int(y + h)]
        if 4 * np.pi * A / max(P * P, 1) >= 0.72 and A >= 0.6 * w * h and 0.06 < float(ink[y:y + h, x:x + w].mean()) < 0.6 and not any(iou(b, q["box"]) > 0.1 for q in keep): keep.append({"page": i, "box": b, "src": "circle"})
    for o in keep:
        out.append(o); c2 = cv2.resize(crop_sq(im, o["box"], 0.35), (120, 120), interpolation=cv2.INTER_AREA); t = np.full((140, 124, 3), 255, np.uint8); t[18:138, 2:122] = c2; cv2.putText(t, f"{len(out) - 1} p{i} {o['src'][0]}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1); tiles.append(t)
json.dump(out, open(sys.argv[2], "w"), indent=0); print("候補", len(out), "モデル", sum(o["src"] == "model" for o in out), "円だけ", sum(o["src"] == "circle" for o in out), "ページ", len({o["page"] for o in out}))
for s in range(0, len(tiles), 100):
    part = tiles[s:s + 100]; part += [np.full((140, 124, 3), 255, np.uint8)] * (-len(part) % 10); cv2.imwrite(f"{sys.argv[3]}_{s // 100:02d}.jpg", np.concatenate([np.concatenate(part[r:r + 10], 1) for r in range(0, len(part), 10)]))
