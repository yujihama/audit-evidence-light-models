"""表の誤りを区切り 1 本ごとに調べる。対応した表について、正解の区切り(行・列)と予測の区切りを比べ、
  見落とした区切り・余分な区切りごとに、その位置の罫線の量(表の高さ・幅に対する割合)とモデルの点数を出す。
usage: python tab_diag.py T.onnx GT.json OUT.json   環境変数は eval_table.py と同じ(PART も)"""
import collections, hashlib, json, os, sys
import pin
import numpy as np, cv2
from table_pipe import TableFinder
from eval_table_helpers import rot_pts, bbox
E = os.environ; GT = {int(k): v for k, v in json.load(open(sys.argv[2], encoding="utf-8")).items()}; C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; ori = json.load(open("tablegt/orient.json")); part = E.get("PART", "")
TF = TableFinder(sys.argv[1], threads=4, th_sep=float(E.get("TH_SEP", 0.45)), q=float(E.get("Q", 0.75)), th_reg=float(E.get("TH_REG", 0.7)), min_mean=float(E.get("MIN_MEAN", 0.75)), lines=True)


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if iw <= 0 or ih <= 0 else iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def edges(cells, ax):
    """セルの箱から区切りの位置(近いものをまとめた平均)"""
    v = sorted([c[4 + ax] for c in cells] + [c[6 + ax] for c in cells]); out = [[v[0]]]
    for x in v[1:]:
        if x - out[-1][-1] <= 6: out[-1].append(x)
        else: out.append([x])
    return [float(np.mean(g)) for g in out]


rec = []; S = collections.Counter()
for i, g in sorted(GT.items()):
    dev = int(hashlib.md5(C[i]["file"].encode()).hexdigest(), 16) % 2 == 0
    if part and (part == "dev") != dev: continue
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); H, W = im.shape; side, up = ori[str(i)]; k = (1 if side else 0) + (2 if up else 0); G = np.ascontiguousarray(np.rot90(im, k)) if k else im; h2, w2 = G.shape
    a = TF.skew(G); M = cv2.getRotationMatrix2D((w2 / 2, h2 / 2), a, 1.0); Gd = cv2.warpAffine(G, M, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=255) if abs(a) >= 0.15 else G
    tr = (lambda q: np.array(q, np.float32).reshape(-1, 2) @ M[:, :2].T + M[:, 2]) if abs(a) >= 0.15 else (lambda q: np.array(q, np.float32).reshape(-1, 2))
    pred = TF._find(Gd); P, f = TF.maps(Gd); kk = 2 / f
    gt = [{"box": bbox(tr(rot_pts(t["box"], k, W, H))), "cells": [[c[0], c[1], c[2], c[3]] + bbox(tr(rot_pts(c[4], k, W, H))) for c in t["cells"]], "kind": t.get("kind")} for t in g["tables"]]
    pairs = sorted(((iou(x["box"], y["box"]), ia, ib) for ia, x in enumerate(gt) for ib, y in enumerate(pred)), reverse=True); ua, ub = set(), set()
    for v, ia, ib in pairs:
        if v < 0.5: break
        if ia in ua or ib in ub: continue
        ua.add(ia); ub.add(ib); T, Pd = gt[ia], pred[ib]; bx = T["box"]
        for ax, name, pe in ((0, "列", Pd["cols"]), (1, "行", Pd["rows"])):
            ge = edges(T["cells"], ax); tol = 8
            lm = TF._vl if ax == 0 else TF._hl; y0, y1 = int(bx[1] / kk * 2), int(bx[3] / kk * 2); x0, x1 = int(bx[0] / kk * 2), int(bx[2] / kk * 2)
            def cov(p):   # その位置(±3 画素)の線が、表の高さ(幅)の何割にわたるか
                q = int(round(p / kk * 2)); band = lm[max(y0, 0):y1, max(q - 3, 0):q + 4].max(1) if ax == 0 else lm[max(q - 3, 0):q + 4, max(x0, 0):x1].max(0); return float(band.mean()) if band.size else 0.0
            def score(p):
                q = int(round(p / kk)); m = P[2, max(int(bx[1] / kk), 0):int(bx[3] / kk), max(q - 1, 0):q + 2] if ax == 0 else P[1, max(q - 1, 0):q + 2, max(int(bx[0] / kk), 0):int(bx[2] / kk)]; v = m.max(1 if ax == 0 else 0) if m.size else np.zeros(1); return float(np.quantile(v, 0.75)), float(v.mean())
            miss = [p for p in ge if all(abs(p - q) > tol for q in pe)]; extra = [q for q in pe if all(abs(p - q) > tol for p in ge)]; S[name + " 正解の区切り"] += len(ge); S[name + " 予測の区切り"] += len(pe)
            for p in miss: rec.append({"page": i, "t": ia, "ax": name, "kind": "見落とし", "pos": round(p), "cov": round(cov(p), 2), "sc": [round(v, 2) for v in score(p)], "edge": p in (ge[0], ge[-1]), "gk": T["kind"], "n": len(ge)})
            for p in extra: rec.append({"page": i, "t": ia, "ax": name, "kind": "余分", "pos": round(p), "cov": round(cov(p), 2), "sc": [round(v, 2) for v in score(p)], "edge": p in (pe[0], pe[-1]), "gk": T["kind"], "n": len(ge)})
json.dump(rec, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
B = collections.Counter()
for r in rec: c = r["cov"]; B[(r["ax"], r["kind"], "線なし" if c < 0.2 else "線が一部" if c < 0.6 else "線あり", "端" if r["edge"] else "内側")] += 1
print(dict(S))
for k_, v in sorted(B.items()): print(k_, v)
print("ページごと(多い順):", collections.Counter(r["page"] for r in rec).most_common(25))
