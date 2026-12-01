"""押印の検出の見落としと誤検出を、一覧画像にする(検証データ C のカラーのページ)。 usage: python seal_miss_pos.py GT.json S1.onnx S2.onnx S3.onnx OUT_PREFIX   環境変数は seal_eval_pos.py と同じ"""
import json, os, sys
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
GT = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; pipe = SealPipe(sys.argv[2], sys.argv[3], keep=0, th=float(os.environ.get("TH", 0.5)), th_lo=float(os.environ.get("TH_LO", 0)), long_side=int(os.environ.get("LONG", 880))); chk = SealChecker(sys.argv[4]); T = {"miss_color": [], "miss_gray": [], "fp_s1": [], "fp_final": []}


def match(dets, boxes):
    used = set(); hit = set()
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0)
        for k, d in enumerate(dets):
            if k in used: continue
            a, b, c, e = d["box"]
            if a <= cx <= c and b <= cy <= e and max(c - a, e - b) <= 3 * s: used.add(k); hit.add(j); break
    return hit, used


def tile(im, box, text):
    x0, y0, x1, y1 = box; m = int(0.6 * max(x1 - x0, y1 - y0)); c = im[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]; s = 150 / max(c.shape[:2]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1))); t = np.full((170, 154, 3), 255, np.uint8); t[18:18 + c.shape[0], 2:2 + c.shape[1]] = c; cv2.putText(t, text, (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1); return t


for i, g in sorted(GT.items()):
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR); gray = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    for nm, a in (("color", im), ("gray", gray)):
        d = chk(pipe(a)); hit, used = match(d, g["seal"]); T["miss_" + nm] += [tile(a, g["seal"][j], f"p{i} {g['seal'][j][2] - g['seal'][j][0]}px") for j in range(len(g["seal"])) if j not in hit]
        if nm == "color":
            rest = [o for k, o in enumerate(d) if k not in used]; _, u2 = match(rest, g["ignore"]); fp = [o for k, o in enumerate(rest) if k not in u2]
            T["fp_s1"] += [tile(a, o["box"], f"p{i} s{o['score']:.2f} k{o['strong']:.3f} p{o['p_seal']:.2f}") for o in fp]; T["fp_final"] += [tile(a, o["box"], f"p{i} s{o['score']:.2f} p{o['p_seal']:.2f}") for o in fp if o["level"] >= 1 and o["p_seal"] >= 0.3]
for k, ts in T.items():
    print(k, len(ts)); ts = ts[:80] + [np.full((170, 154, 3), 255, np.uint8)] * (-len(ts[:80]) % 8)
    if ts: cv2.imwrite(f"{sys.argv[5]}_{k}.jpg", np.concatenate([np.concatenate(ts[r:r + 8], 1) for r in range(0, len(ts), 8)]))
