"""教師(PP-OCRv5 server)の箱を、合成データと同じ「インクの外接四角形」の約束にそろえて保存する。
  箱ごとに中のインクの範囲を測って詰める(測れない・傾いている箱は、測定した中央値の余白 上 0.26 / 下 0.20 / 左右 0.22 ×箱の高さ を削る)。
usage: python teach_prep.py   → teach/prep.pkl = {(プール名, ファイル名): {"q": 四角形 [N, 4, 2], "s": 読みの自信 [N], "t": 文字 [N], "raw": 元の箱 [N, 4, 2]}}"""
import glob, json, os, pickle
import numpy as np, cv2
R = os.environ.get("DATA_ROOT", "../data"); out = {}; nb = nt = nv = 0
EXCL = set(filter(None, os.environ.get("EXCLUDE_POOLS", "").split(",")))   # 学習から外す出どころ(例: EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc。利用条件が不明・継承つきのものを外して作り直すとき。docs/release_checklist.md)
for f in sorted(glob.glob("teach/u_*.json")):
    if f.endswith(".m.json") or os.path.basename(f).split(".")[0] in EXCL: continue
    name = os.path.basename(f).split(".")[0]; mob = json.load(open(f[:-5] + ".m.json", encoding="utf-8")) if os.path.exists(f[:-5] + ".m.json") else {}
    for fn, v in json.load(open(f, encoding="utf-8")).items():
        g = cv2.imdecode(np.fromfile(f"{R}/{name}/{fn}", np.uint8), cv2.IMREAD_GRAYSCALE); Q = np.array(v["boxes"], np.float32).reshape(-1, 4, 2); T = Q.copy()
        for k, q in enumerate(Q):
            e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = np.linalg.norm(e1); h = np.linalg.norm(e2); nb += 1
            if h < 2 or L < 2: continue
            if h > 1.5 * L:   # 縦長の箱(横倒しの文字): 教師は反時計回りに 90 度回して読むので、字の向きは上→下。点の順を「字に対して左上から時計回り」に入れ替える
                q = q[[1, 2, 3, 0]]; e1, e2, L, h = e2, -e1, h, L; nv += 1
            u = e1 / L; w = e2 / h; m = [0.26, 0.20, 0.22, 0.22]   # 上、下、左、右(箱の高さに対する割合)
            if abs(q[1, 1] - q[0, 1]) <= 2 and abs(q[3, 0] - q[0, 0]) <= 2 and h >= 8:
                x0, y0 = q.min(0); x1, y1 = q.max(0); a = g[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                if a.size and a.std() >= 12:
                    b = a < cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
                    if b.mean() > 0.6: b = ~b   # 白抜き文字
                    rows = b.mean(1); rows[rows > 0.7] = 0; cols = b.mean(0); cols[cols > 0.9] = 0; ys = np.where(rows > 0.02)[0]; xs = np.where(cols > 0.02)[0]
                    if len(ys) >= 3 and len(xs) >= 3:
                        mm = [ys[0] / h, (len(rows) - 1 - ys[-1]) / h, xs[0] / h, (len(cols) - 1 - xs[-1]) / h]
                        if mm[0] <= 0.42 and mm[1] <= 0.42 and mm[0] + mm[1] <= 0.7 and mm[2] <= 0.6 and mm[3] <= 0.6: m = mm; nt += 1
            if (m[2] + m[3]) * h > 0.6 * L: m[2] = m[3] = 0.3 * L / h
            T[k] = [q[0] + m[2] * h * u + m[0] * h * w, q[1] - m[3] * h * u + m[0] * h * w, q[2] - m[3] * h * u - m[1] * h * w, q[3] + m[2] * h * u - m[1] * h * w]
        out[(name, fn)] = {"q": T, "s": np.array(v["scores"], np.float32), "t": v["txts"], "raw": Q, "wh": v["wh"], "tm": mob[fn]["txts"] if fn in mob and len(mob[fn]["txts"]) == len(v["txts"]) else None}
pickle.dump(out, open("teach/prep.pkl", "wb")); print("ページ", len(out), "箱", nb, "うちインクを測って詰めた", nt, "縦長の箱", nv, "プール", sorted({k[0] for k in out}), "外した出どころ", sorted(EXCL))
