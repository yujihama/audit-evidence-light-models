"""押印の切り出し + ノイズ除去(CPU、onnxruntime)。ページ画像 → 印影ごとの (位置, 元の切り抜き, 印影だけにした画像)。
usage(単体): python seal_pipe.py S1.onnx S2.onnx IMAGE [IMAGE ...]   → IMAGE と同じ場所に *_seal_N.png(左 = 元の切り抜き、右 = 印影だけ)を書く
  切り抜きは LLM に渡して「誰の印か・日付は何か」を読ませる想定(このモデル自体は印影を読まない)。"""
import os, sys, time
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import ort_opts


class SealPipe:
    STRONG = (0.01, 0.015); SURE = 0.7   # 印影だけにした画像で、濃い画素(> 0.7)が占める割合のしきい値: [候補, 確実]。確実はさらに、探すモデルの自信 >= SURE。3版目のモデル(s1v3)について、実ページの dev 半分で決めた

    def __init__(self, s1, s2, threads=4, long_side=880, th=0.5, keep=None, th_lo=None, clean=True):
        """keep: 返す候補の下限。0 = 探すモデルが見つけた全部、1 = 候補以上(既定。印影だけにした結果がほぼ空のものは捨てる)、2 = 確実なものだけ。環境変数 SEAL_KEEP でも指定できる。"""
        self.keep = int(os.environ.get("SEAL_KEEP", 1)) if keep is None else keep; self.th_lo = float(os.environ.get("SEAL_TH_LO", 0)) if th_lo is None else th_lo
        so = ort_opts(threads); self.s1 = ort.InferenceSession(s1, so, providers=["CPUExecutionProvider"]); self.s2 = ort.InferenceSession(s2, so, providers=["CPUExecutionProvider"]); self.long, self.th = long_side, th; self.t = [0.0, 0.0]; self.clean = clean   # clean=False: s2 を動かさずに返す(あとで clean_items() を呼ぶ)

    @staticmethod
    def _split_1d(m_loc, p_loc):
        sh, sw = m_loc.shape
        if sw >= 1.55 * sh and sw >= 16:
            prof = (p_loc * m_loc).sum(0).astype(np.float32); ax = 1
        elif sh >= 1.55 * sw and sh >= 16:
            prof = (p_loc * m_loc).sum(1).astype(np.float32); ax = 0
        else:
            return [m_loc]
        sm = np.convolve(prof, np.array([1, 2, 3, 2, 1], np.float32) / 9.0, mode="same")
        smax = float(sm.max())
        if smax <= 0:
            return [m_loc]
        n = len(sm)
        pks = [i for i in range(n) if sm[i] >= 0.35 * smax and sm[i] >= sm[max(i - 1, 0)] and sm[i] >= sm[min(i + 1, n - 1)]]
        min_sep = max(6, int(0.35 * n))
        best = None
        for idx_a in range(len(pks)):
            for idx_b in range(idx_a + 1, len(pks)):
                i1, i2 = pks[idx_a], pks[idx_b]
                if i2 - i1 < min_sep:
                    continue
                iv = i1 + int(np.argmin(sm[i1:i2 + 1]))
                ratio = float(sm[iv]) / max(float(min(sm[i1], sm[i2])), 1e-6)
                if ratio < 0.72 and (best is None or ratio < best[0]):
                    best = (ratio, iv)
        if best is None:
            return [m_loc]
        iv = best[1]
        m1 = m_loc.copy(); m2 = m_loc.copy()
        if ax == 1:
            m1[:, iv:] = False; m2[:, :iv] = False
        else:
            m1[iv:, :] = False; m2[:iv, :] = False
        return [m_ for m_ in (m1, m2) if m_.any()]

    def __call__(self, bgr):
        """bgr: ページ画像(カラーでも白黒でもよい)。返り値: [{box: [x0, y0, x1, y1](元画像の画素), score, crop: BGR, clean: 白地に印影だけの BGR, strong, level}]"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB); H, W = rgb.shape[:2]; f = self.long / max(H, W); small = cv2.resize(rgb, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32; x = np.full((1, 3, hp, wp), 1.0, np.float32); x[0, :, :h, :w] = small.transpose(2, 0, 1).astype(np.float32) / 255.0
        t = time.time(); p = self.s1.run(None, {"image": x})[0][0, 0]; self.t[0] += time.time() - t
        out = []; cand = []
        used_hi = np.zeros(p.shape, bool)
        n1, lab1, st1, _ = cv2.connectedComponentsWithStats((p > self.th).astype(np.uint8), connectivity=8)
        for k in range(1, n1):
            lx0, ly0, lbw, lbh, larea = [int(v) for v in st1[k]]
            if larea < 12 or lbw < 4 or lbh < 3:
                continue
            comp = lab1[ly0:ly0 + lbh, lx0:lx0 + lbw] == k
            p_sub = p[ly0:ly0 + lbh, lx0:lx0 + lbw]
            nc, clab, cst, ccent = cv2.connectedComponentsWithStats((comp & (p_sub > 0.68)).astype(np.uint8), connectivity=8)
            cores = sorted((c_id for c_id in range(1, nc) if cst[c_id, 4] >= 8), key=lambda c_id: -float(p_sub[clab == c_id].sum()))
            sel_cores = []
            for c_id in cores:
                cx_i, cy_i = float(ccent[c_id][0]), float(ccent[c_id][1])
                if all(((cx_i - float(ccent[j][0])) ** 2 + (cy_i - float(ccent[j][1])) ** 2) >= 36.0 for j in sel_cores):
                    sel_cores.append(c_id)
            if len(sel_cores) >= 2:
                dists = [cv2.distanceTransform((clab != c_id).astype(np.uint8), cv2.DIST_L2, 3) for c_id in sel_cores]
                assign = np.argmin(np.stack(dists, axis=0), axis=0)
                pieces = [pm for idx in range(len(sel_cores)) for pm in [comp & (assign == idx)] if pm.any()]
            else:
                pieces = [comp]
            for pm in pieces:
                ys_m, xs_m = np.nonzero(pm)
                if len(xs_m) == 0:
                    continue
                rx0, ry0, rx1, ry1 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1
                for sm_ in self._split_1d(pm[ry0:ry1, rx0:rx1], p_sub[ry0:ry1, rx0:rx1]):
                    ys_s, xs_s = np.nonzero(sm_)
                    if len(xs_s) == 0:
                        continue
                    sx_a, sy_a, sx_b, sy_b = int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1
                    gx0, gy0 = lx0 + rx0 + sx_a, ly0 + ry0 + sy_a
                    gbw, gbh = sx_b - sx_a, sy_b - sy_a
                    sub_t = sm_[sy_a:sy_b, sx_a:sx_b]
                    if int(sub_t.sum()) < 10 or gbw < 3 or gbh < 3:
                        continue
                    used_hi[gy0:gy0 + gbh, gx0:gx0 + gbw] |= sub_t
                    sub_p = p[gy0:gy0 + gbh, gx0:gx0 + gbw]
                    cand.append((gx0, gy0, gbw, gbh, sub_t, float(sub_p[sub_t].mean())))
        th_grow = min(0.22, self.th_lo) if self.th_lo else 0.22
        n2, lab2, stats2, _ = cv2.connectedComponentsWithStats((p > th_grow).astype(np.uint8), connectivity=8)
        hit_hi = set(np.unique(lab2[used_hi]).tolist())
        for k in range(1, n2):
            if k in hit_hi:
                continue
            lx0, ly0, lbw, lbh, larea = [int(v) for v in stats2[k]]
            comp = lab2[ly0:ly0 + lbh, lx0:lx0 + lbw] == k
            p_sub = p[ly0:ly0 + lbh, lx0:lx0 + lbw]
            pmax = float(p_sub[comp].max())
            if pmax >= 0.45:
                if larea < 9 or lbw < 3 or lbh < 3:
                    continue
            elif self.th_lo and pmax >= self.th_lo:
                if larea < 12 or lbw < 4 or lbh < 3:
                    continue
            else:
                continue
            cand.append((lx0, ly0, lbw, lbh, comp, float(p_sub[comp].mean())))
        small_i = small.astype(np.int16) if cand else None
        is_color = bool(small.size and int(np.abs(small_i[:, :, 0] - small_i[:, :, 2]).max()) >= 18) if small_i is not None else False
        if is_color and cand:
            max_s1_span = max(32, int(round(0.26 * min(w, h) / 4.0)))
            refined_cand = []
            _k9 = np.ones((9, 9), np.uint8)
            for x0, y0, bw, bh, sub_t, sc in cand:
                if max(bw, bh) <= max_s1_span:
                    refined_cand.append((x0, y0, bw, bh, sub_t, sc))
                else:
                    # Oversized s1 region (e.g. coffee/paper stain merged with a real seal): split by non-brown chromatic seal ink
                    sx0, sy0, sx1, sy1 = 4 * x0, 4 * y0, min(w, 4 * (x0 + bw)), min(h, 4 * (y0 + bh))
                    if sx1 <= sx0 or sy1 <= sy0:
                        continue
                    win = small_i[sy0:sy1, sx0:sx1]
                    R, G, B = win[:, :, 0], win[:, :, 1], win[:, :, 2]
                    t_red = (R - G >= 26) & (R - B >= 20) & (R >= 70) & (3 * (R - G) >= 2 * (R - B))
                    t_blu = (B - R >= 22) & (B - G >= 12) & (B >= 65)
                    seed_s = cv2.resize(sub_t.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST) > 0
                    c_ink = ((t_red | t_blu) & seed_s).astype(np.uint8)
                    closed = cv2.morphologyEx(c_ink, cv2.MORPH_CLOSE, _k9)
                    nc_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
                    for ki in range(1, nc_i):
                        ix0, iy0, ibw, ibh, iarea = [int(v) for v in st_i[ki]]
                        if iarea < 25 or ibw < 8 or ibh < 8:
                            continue
                        mx0 = max(0, (sx0 + ix0) // 4)
                        my0 = max(0, (sy0 + iy0) // 4)
                        mx1 = min(p.shape[1], (sx0 + ix0 + ibw + 3) // 4)
                        my1 = min(p.shape[0], (sy0 + iy0 + ibh + 3) // 4)
                        if mx1 - mx0 >= 3 and my1 - my0 >= 3 and max(mx1 - mx0, my1 - my0) <= max_s1_span:
                            sm_mask = np.ones((my1 - my0, mx1 - mx0), bool)
                            sub_p = p[my0:my1, mx0:mx1]
                            refined_cand.append((mx0, my0, mx1 - mx0, my1 - my0, sm_mask, float(sub_p.mean())))
            cand = refined_cand
        owner_map = None
        if is_color and len(cand) >= 2:
            owner_map = np.zeros((h, w), np.int32)
            for ci_idx, (x0, y0, bw, bh, sub_t, _) in enumerate(cand, start=1):
                sx0, sy0, sx1, sy1 = 4 * x0, 4 * y0, min(w, 4 * (x0 + bw)), min(h, 4 * (y0 + bh))
                if sx1 > sx0 and sy1 > sy0:
                    ss = cv2.resize(sub_t.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST) > 0
                    owner_map[sy0:sy1, sx0:sx1][ss] = ci_idx
        _k7 = np.ones((7, 7), np.uint8) if is_color else None
        _k5 = np.ones((5, 5), np.uint8) if is_color else None
        for ci_idx, (x0, y0, bw, bh, sub_t, sc) in enumerate(cand, start=1):
            sx0, sy0, sx1, sy1 = 4 * x0, 4 * y0, min(w, 4 * (x0 + bw)), min(h, 4 * (y0 + bh))
            if is_color and sx1 > sx0 and sy1 > sy0:
                span0 = max(sx1 - sx0, sy1 - sy0)
                pad = int(round(0.85 * span0)) + 16
                wx0, wy0, wx1, wy1 = max(0, sx0 - pad), max(0, sy0 - pad), min(w, sx1 + pad), min(h, sy1 + pad)
                win = small_i[wy0:wy1, wx0:wx1]
                R, G, B = win[:, :, 0], win[:, :, 1], win[:, :, 2]
                red = (R - G >= 22) & (R - B >= 16) & (R >= 70) & (3 * (R - G) >= 2 * (R - B))
                blu = (B - R >= 22) & (B - G >= 12) & (B >= 65)
                if owner_map is not None:
                    ow_win = owner_map[wy0:wy1, wx0:wx1]
                    seed_w = ow_win == ci_idx
                    other_w = (ow_win > 0) & ~seed_w
                    other_guard = (cv2.dilate(other_w.astype(np.uint8), _k5) > 0) if other_w.any() else None
                else:
                    seed_w = np.zeros((wy1 - wy0, wx1 - wx0), bool)
                    seed_sub = cv2.resize(sub_t.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST) > 0
                    seed_w[sy0 - wy0:sy1 - wy0, sx0 - wx0:sx1 - wx0] = seed_sub
                    other_guard = None
                n_red = int((red & seed_w).sum()); n_blu = int((blu & seed_w).sum())
                ink = (red if n_red >= n_blu else blu).copy()
                if other_guard is not None:
                    ink &= ~other_guard
                n_hit = max(n_red, n_blu)
                if n_hit >= 16 and n_hit >= int(0.05 * max(1, int(seed_w.sum()))):
                    bridged = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, _k7)
                    if other_guard is not None:
                        bridged[other_guard] = 0
                    _, lab_b = cv2.connectedComponents(bridged, connectivity=8)
                    hits_b = set(np.unique(lab_b[seed_w & (lab_b > 0)]).tolist())
                    if hits_b:
                        grow_ink = ink & np.isin(lab_b, list(hits_b))
                        ys_g, xs_g = np.nonzero(grow_ink)
                        if len(xs_g) > 0:
                            gx0, gy0, gx1, gy1 = wx0 + int(xs_g.min()), wy0 + int(ys_g.min()), wx0 + int(xs_g.max()) + 1, wy0 + int(ys_g.max()) + 1
                            cx_s, cy_s = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                            lim = 1.45 * span0
                            sx0 = min(sx0, max(gx0, int(round(cx_s - lim))))
                            sy0 = min(sy0, max(gy0, int(round(cy_s - lim))))
                            sx1 = max(sx1, min(gx1, int(round(cx_s + lim))))
                            sy1 = max(sy1, min(gy1, int(round(cy_s + lim))))
            ms = 0.16 * max(sx1 - sx0, sy1 - sy0) + 4.0
            X0, Y0, X1, Y1 = [int(round(v / f)) for v in (sx0 - ms, sy0 - ms, sx1 + ms, sy1 + ms)]
            side = max(X1 - X0, Y1 - Y0)
            if is_color and side > int(0.42 * min(W, H)):
                continue
            cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2
            X0, Y0 = cx - side // 2, cy - side // 2; X1, Y1 = X0 + side, Y0 + side; canvas = np.full((side, side, 3), 255, np.uint8); xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X1, W), min(Y1, H)
            if xa >= xb or ya >= yb: continue
            canvas[ya - Y0:yb - Y0, xa - X0:xb - X0] = rgb[ya:yb, xa:xb]; out.append({"box": [xa, ya, xb, yb], "score": round(sc, 3), "crop": cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), "_c128": cv2.resize(canvas, (128, 128), interpolation=cv2.INTER_AREA)})
        if not self.clean: return out
        self.clean_items(out); return [o for o in out if o["level"] >= self.keep]

    def clean_items(self, out):
        """候補に、印影だけにした画像(clean)と濃さ(strong)・段階(level)を付ける。"""
        out = [o for o in out if "_c128" in o]
        if out:
            t = time.time(); ink = self.s2.run(None, {"image": np.stack([o.pop("_c128") for o in out]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0})[0][:, 0]; self.t[1] += time.time() - t
            for o, a in zip(out, ink): g = (255 - np.clip(a, 0, 1) * 255).astype(np.uint8); o["clean"] = cv2.merge([g, g, np.full_like(g, 255)]) if True else g; o["ink"] = float(a.mean()); o["strong"] = float((a > 0.7).mean()); o["level"] = int(o["strong"] >= self.STRONG[0]) + int(o["strong"] >= self.STRONG[1] and o["score"] >= self.SURE)   # 白地に赤で描く。level: 2 = 確実、1 = 候補、0 = 印影らしくない
        return out


def sheet(items, cell=128):
    """確認用: 元の切り抜き(上)と、印影だけ(下)を横に並べた画像。"""
    if not items: return np.full((cell * 2, cell, 3), 128, np.uint8)
    return np.concatenate([np.concatenate([cv2.resize(o["crop"], (cell, cell), interpolation=cv2.INTER_AREA) for o in items], 1), np.concatenate([o["clean"] for o in items], 1)])


if __name__ == "__main__":
    pipe = SealPipe(sys.argv[1], sys.argv[2])
    for f in sys.argv[3:]:
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR); res = pipe(im); print(f, [(o["box"], o["score"], "確実" if o["level"] == 2 else "候補") for o in res])
        for k, o in enumerate(res): cv2.imencode(".png", np.concatenate([cv2.resize(o["crop"], (128, 128)), o["clean"]], 1))[1].tofile(f.rsplit(".", 1)[0] + f"_seal_{k}.png")
