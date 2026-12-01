"""向き(上下逆)の判定に使う数字を全ページで集める: 各行をそのまま読んだ自信と、上下を返して読んだ自信。 usage: python flip_stats.py LINE.onnx OUT.json"""
import glob, json, sys
import numpy as np, cv2
from ocr_pipe import crop, LineReader
boxes = {}
for f in glob.glob("c_box.*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
rd = LineReader(sys.argv[1]); out = {}
for i in sorted(boxes):
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); cs = [c for c in (crop(g, q) for q in boxes[i]["boxes"]) if c is not None]
    if not cs: continue
    t1, c1 = rd(cs); t2, c2 = rd([np.ascontiguousarray(c[::-1, ::-1]) for c in cs]); ja = lambda s: sum(ord(ch) > 0x3000 for ch in s)
    out[i] = {"w": [int(c.shape[1]) for c in cs], "c1": c1.round(3).tolist(), "c2": c2.round(3).tolist(), "n1": [len(t) for t in t1], "n2": [len(t) for t in t2], "j1": [ja(t) for t in t1], "j2": [ja(t) for t in t2]}
json.dump(out, open(sys.argv[2], "w"))
for i, v in out.items():
    c1, c2, w = np.array(v["c1"]), np.array(v["c2"]), np.array(v["w"]); d = float((c2 - c1).mean())
    if d > -0.1: print(i, "行", len(w), "平均の差 %.3f" % d, "返した方が高い行 %.2f" % float((c2 > c1).mean()), "幅で重みづけ %.3f" % float(((c2 - c1) * w).sum() / w.sum()), "広い12行 %.3f / %.3f" % (c1[np.argsort(-w)[:12]].sum(), c2[np.argsort(-w)[:12]].sum()))
