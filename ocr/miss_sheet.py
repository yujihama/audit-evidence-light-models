"""読めなかった行の切り抜きを一覧にする(どんな見た目の行で読み誤るかを見るため)。開発用の半分(wdev)だけ。ファイルごとに数行ずつ。
usage: python miss_sheet.py RESULT.json OUT.jpg [1ファイルあたりの行数=4]"""
import collections, json, sys
import numpy as np, cv2
import wordeval as W
from ocr_pipe import crop
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; per = int(sys.argv[3]) if len(sys.argv) > 3 else 4; cnt = collections.Counter(); rows = []; rng = np.random.default_rng(0)
for i in sorted(W.WORDS):
    if not W.is_wdev(i) or i not in res or not res[i]: continue
    g = None; L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in res[i]]); bad = collections.defaultdict(list)
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        gt = W.norm(t)
        if len(gt) < 2: continue
        iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = int(np.argmax(iw * ih))
        if (iw * ih)[k] / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5 and gt not in W.norm(res[i][k]["text"]): bad[k].append(gt)
    for k in rng.permutation(sorted(bad))[:2]:
        if cnt[W.FKEY(i)] >= per: break
        if g is None: g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE)
        a = crop(g, res[i][int(k)]["box"])
        if a is None: continue
        cnt[W.FKEY(i)] += 1; a = a[:, :700]; rows.append(np.pad(a, ((3, 3), (3, 703 - a.shape[1])), constant_values=160)); print(len(rows), "p%d" % i, "正:", " ".join(bad[int(k)])[:50], "| 読:", res[i][int(k)]["text"][:50])
cv2.imwrite(sys.argv[2], np.concatenate(rows[:60])); print("行", len(rows))
