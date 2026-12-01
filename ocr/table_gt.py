"""表の構造の正解を作る(検証専用。学習には使わない)。
  対照版 D の PDF は、表のセルを 1 つずつ長方形で描いている(テストデータの生成コード render.py の tbl / lv / appr)。その長方形を pypdf で読み出し、
  接している長方形どうしをまとめて 1 つの表にし、行と列の区切り・結合セルを求める。座標は、OCR の正解を作ったときと同じ対応(D の語の位置 → C の語の位置)から
  ページごとに射影変換を求め直して、C の画像(cpages/NNNN.jpg)の画素に直す。
usage: python table_gt.py D_ROOT OUT.json [SHEET_DIR]   → {ページ番号: {"tables": [{"box", "rows": [y...], "cols": [x...], "cells": [[r0, c0, r1, c1, 箱]], "kind"}], "fit"}}"""
import json, os, sys
import numpy as np, cv2
from pypdf import PdfReader
from pypdf.generic import ContentStream
ROOT, OUT = sys.argv[1:3]; SHEET = sys.argv[3] if len(sys.argv) > 3 else None
C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; DW = json.load(open("d_words.json", encoding="utf-8")); CG = json.load(open("c_gt.json", encoding="utf-8")); S = 150 / 72


def mul(a, b): return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]]


def rects(page):
    """ページの中の、枠線を描いた長方形(PDF の座標、左下が原点)。塗りだけの長方形(背景)は含めない。"""
    ops = ContentStream(page.get_contents(), page.pdf).operations; ctm = [1, 0, 0, 1, 0, 0]; st = []; path = []; out = []
    for args, op in ops:
        op = op.decode() if isinstance(op, bytes) else op
        if op == "q": st.append(ctm)
        elif op == "Q": ctm = st.pop() if st else [1, 0, 0, 1, 0, 0]
        elif op == "cm": ctm = mul([float(v) for v in args], ctm)
        elif op == "re":
            x, y, w, h = [float(v) for v in args]; pts = [(x, y), (x + w, y + h)]; path.append([(p[0] * ctm[0] + p[1] * ctm[2] + ctm[4], p[0] * ctm[1] + p[1] * ctm[3] + ctm[5]) for p in pts])
        elif op in ("S", "s", "B", "B*", "b", "b*"): out += path; path = []
        elif op in ("f", "F", "f*", "n"): path = []
    return [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in out]


def tables(R, pw, ph):
    """長方形 → 表(接しているものをまとめる)。セルが 2 つ以上あり、行か列が 2 つ以上あるものだけ。"""
    R = [r for r in R if 2 < r[2] - r[0] < 0.9 * pw and 2 < r[3] - r[1] < 0.5 * ph]; n = len(R); par = list(range(n)); tol = 1.0
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = R[i], R[j]
            if a[0] <= b[2] + tol and b[0] <= a[2] + tol and a[1] <= b[3] + tol and b[1] <= a[3] + tol: par[f(i)] = f(j)
    G = {}
    for i in range(n): G.setdefault(f(i), []).append(R[i])
    out = []
    for cells in G.values():
        cells = list({tuple(round(v, 1) for v in c) for c in cells})
        if len(cells) < 2: continue
        snap = lambda vs: sorted({round(v, 0) for v in vs}); xs = snap([c[0] for c in cells] + [c[2] for c in cells]); ys = snap([c[1] for c in cells] + [c[3] for c in cells])
        merge = lambda vs: [v for k, v in enumerate(vs) if k == 0 or v - vs[k - 1] > 1.5]; xs = merge(xs); ys = merge(ys)
        if len(xs) < 2 or len(ys) < 2 or (len(xs) < 3 and len(ys) < 3): continue
        idx = lambda vs, v: int(np.argmin([abs(u - v) for u in vs]))
        cl = [(idx(ys, c[3]), idx(xs, c[0]), idx(ys, c[1]), idx(xs, c[2]), c) for c in cells]   # PDF は下が原点なので、上の辺(c[3])が行の始まり
        out.append({"xs": xs, "ys": ys, "cells": cl})
    return out


def homog(i):
    """D の 150dpi の画素 → C の画像の画素 の射影変換(OCR の正解の語どうしの対応から求める)"""
    d = DW.get(str(i)); g = CG.get(str(i))
    if not d or not g or len(d["words"]) != len(g["words"]): return None
    src = []; dst = []
    for a, b in zip(d["words"], g["words"]):
        if a[4] != b[4]: return None
        src += [(a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])]; dst += [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
    if len(src) < 16: return None
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0); return H


def tp(H, pts): return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


res = {}; cache = {}; stat = {"ページ": 0, "D あり": 0, "対応あり": 0, "表のあるページ": 0, "表": 0, "セル": 0, "結合セル": 0}
for i, r in enumerate(C):
    stat["ページ"] += 1; pd = os.path.join(ROOT, f"{r['set']}_検証データ_小_実務版", "D_実務版_対照", r["file"])
    if not pd.lower().endswith(".pdf") or not os.path.exists(pd): continue
    stat["D あり"] += 1; H = homog(i)
    if H is None: continue
    stat["対応あり"] += 1; rd = cache.get(pd) or PdfReader(pd); cache[pd] = rd
    if r["page"] - 1 >= len(rd.pages): continue
    pg = rd.pages[r["page"] - 1]; mb = pg.mediabox; pw, ph = float(mb.width), float(mb.height); ox, oy = float(mb.left), float(mb.bottom)
    if int(pg.get("/Rotate", 0) or 0) % 360: continue   # 回転指定のあるページは対象外(数を数える)
    T = tables(rects(pg), pw, ph); to_px = lambda x, y: ((x - ox) * S, (ph - (y - oy)) * S); out = []
    for t in T:
        corners = lambda x0, y0, x1, y1: tp(H, [to_px(x0, y1), to_px(x1, y1), to_px(x1, y0), to_px(x0, y0)])
        bx = corners(t["xs"][0], t["ys"][0], t["xs"][-1], t["ys"][-1]); ys_desc = sorted(t["ys"], reverse=True)   # 上から下へ
        rows = [float(tp(H, [to_px((t["xs"][0] + t["xs"][-1]) / 2, y)])[0][1]) for y in ys_desc]; cols = [float(tp(H, [to_px(x, (t["ys"][0] + t["ys"][-1]) / 2)])[0][0]) for x in t["xs"]]
        nr = len(ys_desc) - 1; cells = []
        for (r0, c0, r1, c1, c) in t["cells"]:
            q = corners(*c); R0 = len(t["ys"]) - 1 - r0; R1 = len(t["ys"]) - 1 - r1; cells.append([R0, c0, R1, c1, [round(float(v), 1) for v in q.reshape(-1)]])
        nm = sum((c[2] - c[0]) * (c[3] - c[1]) > 1 for c in cells); stat["結合セル"] += nm
        out.append({"box": [round(float(v), 1) for v in bx.reshape(-1)], "rows": [round(v, 1) for v in rows], "cols": [round(v, 1) for v in cols], "cells": cells, "n_rows": nr, "n_cols": len(t["xs"]) - 1})
    res[i] = {"tables": out, "wh": CG[str(i)]["wh"]}; stat["表"] += len(out); stat["表のあるページ"] += bool(out); stat["セル"] += sum(len(t["cells"]) for t in out)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print(stat)
if SHEET:
    os.makedirs(SHEET, exist_ok=True)
    for i in [k for k, v in res.items() if v["tables"]][::12][:10]:
        im = cv2.imread(f"cpages/{i:04d}.jpg")
        for t in res[i]["tables"]:
            cv2.polylines(im, [np.int32(np.array(t["box"]).reshape(4, 2))], True, (0, 0, 255), 3)
            for c in t["cells"]: cv2.polylines(im, [np.int32(np.array(c[4]).reshape(4, 2))], True, (0, 160, 0) if (c[2] - c[0]) * (c[3] - c[1]) == 1 else (255, 0, 200), 1)
        s = 900 / max(im.shape[:2]); cv2.imwrite(f"{SHEET}/{i:04d}.jpg", cv2.resize(im, None, fx=s, fy=s))
