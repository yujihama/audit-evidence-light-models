"""白黒でスキャンされたページ(検証データ C のうち、色で正解を作れなかったページ)について、押印の候補を色に頼らず拾う。このあと一覧画像を目で見て正解にする。
  候補の出どころは 2 つ: (a) 形だけで探す(円を探す。モデルは使わない)、(b) 探すモデル s1v3 と s1v4 を、低いしきい値・複数の大きさで動かして出た領域すべて。
  (b) だけだとモデルが拾えない押印が正解から抜けるので、(a) を足す。 usage: python seal_gt_gray.py GT_COLOR.json OUT.json SHEET_PREFIX"""
import glob, json, sys
import numpy as np, cv2, onnxruntime as ort
done = set(int(k) for k in json.load(open(sys.argv[1], encoding="utf-8"))); S = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]) for f in ("models/s1v3/s1.onnx", "models/s1v4/s1.onnx")]; out = []; tiles = []


def model_boxes(im):
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]; B = []
    for L in (880, 1100, 1320):
        f = L / max(H, W); small = cv2.resize(rgb, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA); h, w = small.shape[:2]; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32; x = np.full((1, 3, hp, wp), 1.0, np.float32); x[0, :, :h, :w] = small.transpose(2, 0, 1).astype(np.float32) / 255.0
        for s in S:
            p = s.run(None, {"image": x})[0][0, 0]; n, lab, st, _ = cv2.connectedComponentsWithStats((p > 0.3).astype(np.uint8), connectivity=8)
            for k in range(1, n):
                x0, y0, bw, bh, area = st[k]
                if area >= 12 and bw >= 4 and bh >= 3: B.append([int(v * 4 / f) for v in (x0, y0, x0 + bw, y0 + bh)])
    return B


def circle_boxes(g):
    c = cv2.HoughCircles(cv2.GaussianBlur(g, (5, 5), 1.2), cv2.HOUGH_GRADIENT, dp=1.5, minDist=30, param1=120, param2=48, minRadius=17, maxRadius=70)
    return [] if c is None else [[int(x - r), int(y - r), int(x + r), int(y + r)] for x, y, r in c[0][:40]]


def merge(B):
    """重なる箱をまとめる"""
    B = [list(b) for b in B]; ch = True
    while ch:
        ch = False
        for i in range(len(B)):
            for j in range(i + 1, len(B)):
                a, b = B[i], B[j]; iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw > 0 and ih > 0 and iw * ih > 0.3 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])): B[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]; del B[j]; ch = True; break
            if ch: break
    return B


npage = 0
for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4])
    if i in done: continue
    npage += 1; im = cv2.imread(f, cv2.IMREAD_COLOR); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); H, W = g.shape; mb = model_boxes(im); cb = circle_boxes(g)
    for b in merge(mb + cb):
        x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)
        if x1 - x0 < 20 or y1 - y0 < 20 or x1 - x0 > 0.5 * W or y1 - y0 > 0.4 * H: continue
        hit = lambda Q: any(min(x1, q[2]) > max(x0, q[0]) and min(y1, q[3]) > max(y0, q[1]) for q in Q); src = ("m" if hit(mb) else "") + ("c" if hit(cb) else "")
        out.append({"page": i, "box": [x0, y0, x1, y1], "src": src}); m = int(0.3 * max(x1 - x0, y1 - y0)); c = im[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]; s = 120 / max(c.shape[:2]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1))); t = np.full((140, 124, 3), 255, np.uint8); t[18:18 + c.shape[0], 2:2 + c.shape[1]] = c; cv2.putText(t, f"{len(out) - 1} p{i} {src}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1); tiles.append(t)
json.dump(out, open(sys.argv[2], "w"), indent=0); print("白黒のページ", npage, "候補", len(out), "モデルだけ", sum(o["src"] == "m" for o in out), "円だけ", sum(o["src"] == "c" for o in out), "両方", sum(o["src"] == "mc" for o in out))
for s in range(0, len(tiles), 100):
    part = tiles[s:s + 100]; part += [np.full((140, 124, 3), 255, np.uint8)] * (-len(part) % 10); cv2.imwrite(f"{sys.argv[3]}_{s // 100:02d}.jpg", np.concatenate([np.concatenate(part[r:r + 10], 1) for r in range(0, len(part), 10)]))
