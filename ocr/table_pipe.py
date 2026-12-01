"""表の構造を読む(CPU、onnxruntime と OpenCV だけ)。モデル t1(train_table.py)の地図 3 枚(表の領域 / 行の区切り / 列の区切り)から、
  (1) 表の領域をつながりで分けて表の箱にする (2) 箱の中で、行の区切りの地図を横に平均した山を行の境目、列の区切りの地図を縦に平均した山を列の境目にする
  (3) 隣り合うマスの間に区切りが見えなければ、2 つのマスを 1 つのセル(結合セル)にする。
  TableFinder(onnx)(白黒の画像) → [{box: [x0, y0, x1, y1], rows: [y...], cols: [x...], cells: [[r0, c0, r1, c1, x0, y0, x1, y1]]}](元の画像の画素)
  assign(tables, lines): OCR の行を、重なりのいちばん大きいセルに入れる → 表ごとの 2 次元の文字の表。"""
import time
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import ort_opts


def _peaks(v, th, gap):
    """1 次元の点数の山(th 以上、互いに gap 以上離れたもの)の位置"""
    v = np.convolve(v, np.ones(3) / 3, mode="same"); idx = [i for i in range(len(v)) if v[i] >= th and v[i] >= v[max(i - 1, 0)] and v[i] >= v[min(i + 1, len(v) - 1)]]; out = []
    for i in sorted(idx, key=lambda i: -v[i]):
        if all(abs(i - j) >= gap for j in out): out.append(i)
    return sorted(out)


class TableFinder:
    def __init__(self, onnx, threads=2, long_side=1024, th_reg=0.5, th_sep=0.3, th_merge=0.25, min_area=400, min_mean=0.0, q=None, mix=None, lines=False, line_len=25, line_cov=0.6, min_lines=2, add_lines=True, grow=True, agree=0.6, grow_r=0.7, keep_cov=0.2, split=True, split_cov=0.25, deskew=True, max_skew=4.0, photo_dark=40):
        self.photo_dark = photo_dark; self.deskew, self.max_skew = deskew, max_skew; self.split, self.split_cov = split, split_cov; self.grow, self.agree, self.grow_r, self.keep_cov = grow, agree, grow_r, keep_cov; self.lines, self.line_len, self.line_cov, self.min_lines, self.add_lines = lines, line_len, line_cov, min_lines, add_lines   # lines: 罫線のある表では、実際の線で区切りを確かめる
        onnx = onnx if isinstance(onnx, (list, tuple)) else [onnx]; self.sess_all = [ort.InferenceSession(f, ort_opts(threads), providers=["CPUExecutionProvider"]) for f in onnx]; self.sess = self.sess_all[0]; self.mix = mix   # 2 つ以上のモデルを渡すと、地図ごとに mix の重みで混ぜる(例: 領域と行は 1 つ目、列は 2 つ目)
        self.long, self.th_reg, self.th_sep, self.th_merge, self.min_area, self.min_mean = long_side, th_reg, th_sep, th_merge, min_area, min_mean; self.q = q   # q: 区切りの点数を、平均ではなくこの分位点でまとめる(一部の行・列にしかない区切りを拾う)
        self.t = 0.0

    def maps(self, g):
        """白黒の画像 → (地図 [3, h, w](縦横は縮小した画像の 1/2)、縮小率)"""
        H, W = g.shape[:2]; f = self.long / max(H, W); small = cv2.resize(g, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA); h, w = small.shape; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        self._small = small; x = np.full((1, 1, hp, wp), 1.0, np.float32); x[0, 0, :h, :w] = small / 255.0; t = time.time(); ps = [se.run(None, {"image": x})[0][0] for se in self.sess_all]; p = ps[0] if len(ps) == 1 else np.stack([sum(w[c] * q_[c] for w, q_ in zip(self.mix or [[1 / len(ps)] * 3] * len(ps), ps)) for c in range(3)]); self.t += time.time() - t; return p[:, :(h + 1) // 2, :(w + 1) // 2], f

    def skew(self, g):
        """ページの傾き(度)。縮小して 2 値にした画像を少しずつ回し、横方向の投影(行ごとの黒の量)がいちばん尖る角度"""
        f = 1000 / max(g.shape[:2]); sm = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); b = cv2.adaptiveThreshold(sm, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15).astype(np.float32); h, w = b.shape; c = (w / 2, h / 2)
        def score(a): r = cv2.warpAffine(b, cv2.getRotationMatrix2D(c, a, 1.0), (w, h), flags=cv2.INTER_NEAREST); v = r.sum(1); return float(((v[1:] - v[:-1]) ** 2).sum())
        best = max(np.arange(-self.max_skew, self.max_skew + 1e-6, 0.5), key=score); best = max(np.arange(best - 0.4, best + 0.41, 0.1), key=score); return float(best)

    def __call__(self, g):
        if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        a = self.skew(g) if self.deskew else 0.0
        if abs(a) < 0.15: out = self._find(g)
        else:   # まっすぐにしたページで読み、セル・表の箱の 4 隅を元のページに戻す(箱は 4 隅を囲む長方形、quad に 4 隅)
            H, W = g.shape; M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0); out = self._find(cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)); Mi = cv2.invertAffineTransform(M)
            def back(x0, y0, x1, y1): q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) @ Mi[:, :2].T + Mi[:, 2]; return q
            for t in out:
                q = back(*t["box"]); t["quad"] = q.tolist(); t["box"] = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
                for c in t["cells"]: q = back(*c[4:8]); c[4:8] = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]; c.append(q.tolist())
        for t in out: t["skew"] = a
        return out

    def _find(self, g):
        P, f = self.maps(g); k = 2 / f; out = []
        if self.lines:   # 画像の上の、実際の縦線・横線(字の画より長い、まっすぐな暗い線)
            b = cv2.adaptiveThreshold(self._small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12); self._bin = b > 0
            self._vl = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((self.line_len, 1), np.uint8)) > 0; self._hl = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, self.line_len), np.uint8)) > 0
        reg = cv2.morphologyEx((P[0] > self.th_reg).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(reg, connectivity=8); hh, ww = P.shape[1:]
        boxes = []; self._paper = float(np.median(self._small))
        for i in range(1, n):
            x0, y0, bw, bh, area = st[i]
            if area < self.min_area or bw < 8 or bh < 6: continue
            if P[0][lab == i].mean() < self.min_mean: continue   # 点数の弱い領域(何もない余白に出るもや)は表としない
            if self.lines and self.grow: x0, y0, bw, bh = self._grow(x0, y0, bw, bh, ww, hh)
            boxes += self._split(x0, y0, bw, bh) if self.lines and self.split else [(x0, y0, bw, bh)]
        for x0, y0, bw, bh in boxes:
            if bw < 8 or bh < 6: continue
            if self.photo_dark and float(np.median(self._small[2 * y0:2 * (y0 + bh), 2 * x0:2 * (x0 + bw)])) < self._paper - self.photo_dark: continue   # 地がページの地より明らかに暗い(写真)ものは表としない
            m = 3; X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x0 + bw + m, ww), min(y0 + bh + m, hh)
            rp = P[1, Y0:Y1, x0:x0 + bw].mean(1) if self.q is None else np.quantile(P[1, Y0:Y1, x0:x0 + bw], self.q, axis=1); cp = P[2, y0:y0 + bh, X0:X1].mean(0) if self.q is None else np.quantile(P[2, y0:y0 + bh, X0:X1], self.q, axis=0); ys = [Y0 + v for v in _peaks(rp, self.th_sep, 3)]; xs = [X0 + v for v in _peaks(cp, self.th_sep, 3)]
            if self.lines: xs = self._by_lines(xs, x0, y0, bw, bh, 1); ys = self._by_lines(ys, x0, y0, bw, bh, 0)
            if not ys or ys[0] - y0 > 4: ys = [y0] + ys   # 外枠の区切りが見えないときは、領域の端を使う
            if y0 + bh - 1 - ys[-1] > 4: ys = ys + [y0 + bh - 1]
            if not xs or xs[0] - x0 > 4: xs = [x0] + xs
            if x0 + bw - 1 - xs[-1] > 4: xs = xs + [x0 + bw - 1]
            if len(ys) < 2 or len(xs) < 2 or (len(ys) - 1) * (len(xs) - 1) < 2: continue   # セルが 1 つだけのものは表としない
            nr, nc = len(ys) - 1, len(xs) - 1; par = list(range(nr * nc))
            def fd(a):
                while par[a] != a: par[a] = par[par[a]]; a = par[a]
                return a
            for r in range(nr):
                a0, a1 = ys[r], ys[r + 1]; s0 = int(a0 + 0.25 * (a1 - a0)); s1 = max(int(a1 - 0.25 * (a1 - a0)), s0 + 1)
                for c in range(nc - 1):
                    x = xs[c + 1]
                    if self.lines and self._vl[2 * s0:2 * s1, max(2 * x - 3, 0):2 * x + 4].max(1).mean() >= 0.5: continue   # 画像に線があれば分けたまま
                    if P[2, s0:s1, max(x - 1, 0):x + 2].max(1).mean() < self.th_merge: par[fd(r * nc + c)] = fd(r * nc + c + 1)
            for c in range(nc):
                b0, b1 = xs[c], xs[c + 1]; s0 = int(b0 + 0.25 * (b1 - b0)); s1 = max(int(b1 - 0.25 * (b1 - b0)), s0 + 1)
                for r in range(nr - 1):
                    y = ys[r + 1]
                    if self.lines and self._hl[max(2 * y - 3, 0):2 * y + 4, 2 * s0:2 * s1].max(0).mean() >= 0.5: continue
                    if P[1, max(y - 1, 0):y + 2, s0:s1].max(0).mean() < self.th_merge: par[fd(r * nc + c)] = fd((r + 1) * nc + c)
            grp = {}
            for r in range(nr):
                for c in range(nc): grp.setdefault(fd(r * nc + c), []).append((r, c))
            cells = []
            for v in grp.values():
                r0 = min(a for a, _ in v); r1 = max(a for a, _ in v) + 1; c0 = min(b for _, b in v); c1 = max(b for _, b in v) + 1; cells.append([r0, c0, r1, c1, xs[c0] * k, ys[r0] * k, xs[c1] * k, ys[r1] * k])
            out.append({"box": [x0 * k, y0 * k, (x0 + bw) * k, (y0 + bh) * k], "rows": [v * k for v in ys], "cols": [v * k for v in xs], "cells": sorted(cells), "n_rows": nr, "n_cols": nc})
        return out

    def _split(self, x0, y0, bw, bh, depth=0):
        """領域(地図の画素)を、両側に線のある何もないすき間で、縦・横に切り分ける(くり返し)。→ [(x0, y0, bw, bh)]"""
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, min(2 * (x0 + bw), self._bin.shape[1]), min(2 * (y0 + bh), self._bin.shape[0]); ink = self._bin[Y0:Y1, X0:X1]
        if depth >= 6 or ink.shape[0] < 12 or ink.shape[1] < 12: return [(x0, y0, bw, bh)] if depth == 0 else [self._trim(x0, y0, bw, bh)]
        best = None
        for axis in (1, 0):   # 1 = 縦のすき間で左右に、0 = 横のすき間で上下に
            prof = ink.sum(0 if axis == 1 else 1); L = ink.shape[0 if axis == 1 else 1]; emp = prof <= max(2, 0.02 * L); lm = (self._vl if axis == 1 else self._hl)[Y0:Y1, X0:X1]; n = len(prof); i = 0
            cov = lm.mean(0 if axis == 1 else 1)
            line = lambda a, b: float(cov[max(a, 0):min(b, n)].max(initial=0))
            while i < n:
                if not emp[i]: i += 1; continue
                j = i
                while j + 1 < n and emp[j + 1]: j += 1
                if i > 3 and j < n - 4 and j - i + 1 >= 2 and line(i - 6, i) >= self.split_cov and line(j + 1, j + 7) >= self.split_cov and (best is None or j - i > best[2] - best[1]): best = (axis, i, j)
                i = j + 1
        if best is None: return [(x0, y0, bw, bh)] if depth == 0 else [self._trim(x0, y0, bw, bh)]
        axis, i, j = best
        if axis == 1: a = (x0, y0, i // 2, bh); b = (x0 + (j + 1) // 2, y0, bw - (j + 1) // 2, bh)
        else: a = (x0, y0, bw, i // 2); b = (x0, y0 + (j + 1) // 2, bw, bh - (j + 1) // 2)
        return self._split(*a, depth + 1) + self._split(*b, depth + 1)

    def _trim(self, x0, y0, bw, bh):
        """切り分けた後の箱を、中の字・線のある範囲に縮める"""
        X0, Y0 = 2 * x0, 2 * y0; ink = self._bin[Y0:2 * (y0 + bh), X0:2 * (x0 + bw)]; c = np.where(ink.sum(0) > 2)[0]; r = np.where(ink.sum(1) > 2)[0]
        if len(c) < 2 or len(r) < 2: return (x0, y0, bw, bh)
        nx0, ny0 = x0 + int(c[0]) // 2, y0 + int(r[0]) // 2; return (nx0, ny0, x0 + (int(c[-1]) + 1) // 2 - nx0, y0 + (int(r[-1]) + 1) // 2 - ny0)

    def _grow(self, x0, y0, bw, bh, ww, hh):
        """罫線のある表で、領域が表の端の手前で切れているとき、横線(左右)・縦線(上下)が続く所まで広げる(地図の画素)"""
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, 2 * (x0 + bw), 2 * (y0 + bh); out = [x0, y0, x0 + bw, y0 + bh]
        for lm, ax in ((self._hl, 0), (self._vl, 1)):
            band = lm[Y0:Y1] if ax == 0 else lm[:, X0:X1]; cnt = band.sum(0 if ax == 0 else 1).astype(np.float32); a, b = (X0, X1) if ax == 0 else (Y0, Y1)
            if b - a < 8: continue
            ref = float(np.median(cnt[a:b]))
            if ref < 2: continue   # 線がほとんどない表は広げない
            lo, hi = a, b
            while hi < len(cnt) and cnt[hi] >= self.grow_r * ref: hi += 1
            while lo > 0 and cnt[lo - 1] >= self.grow_r * ref: lo -= 1
            if ax == 0: out[0], out[2] = min(out[0], lo // 2), max(out[2], min((hi + 1) // 2, ww))
            else: out[1], out[3] = min(out[1], lo // 2), max(out[3], min((hi + 1) // 2, hh))
        return out[0], out[1], out[2] - out[0], out[3] - out[1]

    def _by_lines(self, ps, x0, y0, bw, bh, axis):
        """罫線のある表(内側に、表の高さ・幅の大半にわたる線が 2 本以上ある表)では、線のない所の区切りを捨て、モデルが見落とした線を足す。
          ps: 区切りの位置(地図の画素)、axis 1 = 列(縦線)、0 = 行(横線)。線のない表は ps のまま。"""
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, 2 * (x0 + bw), 2 * (y0 + bh)
        if axis == 1: cov = self._vl[Y0:Y1, X0:X1].mean(0)
        else: cov = self._hl[Y0:Y1, X0:X1].mean(1)
        n = len(cov)
        if n < 8: return ps
        raw = cov; cov = np.maximum.reduce([cov, np.r_[cov[1:], 0], np.r_[0, cov[:-1]]]); on = cov >= self.line_cov; ln = []; i = 0
        while i < n:
            if on[i]:
                j = i
                while j + 1 < n and on[j + 1]: j += 1
                ln.append((i + j) / 2 / 2 + (x0 if axis == 1 else y0)); i = j + 1
            else: i += 1
        a0 = x0 if axis == 1 else y0; a1 = a0 + (bw if axis == 1 else bh); inner = [v for v in ln if a0 + 4 < v < a1 - 4]
        pin = [p for p in ps if a0 + 4 < p < a1 - 4]
        if len(inner) < self.min_lines or len(inner) < self.agree * len(pin): return ps   # 線がモデルの区切りの一部にしかない表(見出しの下だけの線など)は、線で判断しない
        near = lambda p: float(raw[max(2 * (p - a0) - 6, 0):2 * (p - a0) + 7].max(initial=0))   # 区切りの近く(±3 画素)の、線の気配
        keep = [p for p in ps if any(abs(p - v) <= 3 for v in ln) or not (a0 + 4 < p < a1 - 4) or near(p) >= self.keep_cov]
        if self.add_lines: keep += [int(round(v)) for v in inner if all(abs(p - v) > 3 for p in keep)]
        return sorted(keep)

    def oriented(self, bgr, side=False, up=False):
        """横倒し・上下逆のページを正しい向きにしてから読む(OCR の向きの判定を使う)。座標は回した後の画像のもの。→ (表の一覧, 回した画像)"""
        k = (1 if side else 0) + (2 if up else 0); g = np.ascontiguousarray(np.rot90(bgr, k)) if k else bgr; return self(g), g


def _rot(pts, k, W, H):
    """画像を反時計回りに 90 度 × k 回したときの点の移り先(W, H は回す前の画像の幅と高さ)"""
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k % 4): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def extract(tf, img, lines, side=False, up=False):
    """ページ画像(元の向き)と OCR の行(元の画像の座標)から、表を読んで文字を入れる。OCR が決めたページの向きを使う。
      → [{box: 4 隅, n_rows, n_cols, cells: [{r0, c0, r1, c1, poly: 4 隅, text}], grid: [[文字]]}](座標はすべて元の画像)"""
    k = (1 if side else 0) + (2 if up else 0); H, W = img.shape[:2]; tables, g = tf.oriented(img, side, up); h2, w2 = g.shape[:2]
    back = lambda q: _rot(q, (4 - k) % 4, w2, h2).round(1).tolist()
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    ol = sorted(({"box": _rot(o["box"], k, W, H).tolist(), "text": o["text"]} for o in lines), key=lambda o: (min(p[1] for p in o["box"]), min(p[0] for p in o["box"]))); grids = assign(tables, ol); out = []
    for t, gr in zip(tables, grids):
        cells = [{"r0": c[0], "c0": c[1], "r1": c[2], "c1": c[3], "poly": back(c[8] if len(c) > 8 else rect(*c[4:8])), "text": gr["grid"][c[0]][c[1]]} for c in t["cells"]]
        out.append({"box": back(t.get("quad") or rect(*t["box"])), "n_rows": t["n_rows"], "n_cols": t["n_cols"], "cells": cells, "grid": gr["grid"]})
    return out


def to_csv(t):
    """表 1 つを CSV の文字列に(結合セルは左上のマスに文字、ほかは空)"""
    q = lambda s: '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"\n') else s
    return "\n".join(",".join(q(v) for v in row) for row in t["grid"])


def assign(tables, lines):
    """OCR の行([{box: 4 点, text}])を、重なりのいちばん大きいセルに入れる。→ 表ごとに {n_rows, n_cols, grid: [[文字...]]}(結合セルは左上のマスに入れる)"""
    out = []
    for t in tables:
        grid = [["" for _ in range(t["n_cols"])] for _ in range(t["n_rows"])]
        for o in lines:
            q = np.array(o["box"]); bx = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()); best = None; ba = 0.0
            for c in t["cells"]:
                iw = min(bx[2], c[6]) - max(bx[0], c[4]); ih = min(bx[3], c[7]) - max(bx[1], c[5])
                if iw > 0 and ih > 0 and iw * ih > ba: ba = iw * ih; best = c
            if best is not None and ba >= 0.5 * (bx[2] - bx[0]) * (bx[3] - bx[1]): r, c = best[0], best[1]; grid[r][c] = (grid[r][c] + " " + o["text"]).strip()
        out.append({"n_rows": t["n_rows"], "n_cols": t["n_cols"], "grid": grid})
    return out
