"""押印の切り出し + ノイズ除去(CPU、onnxruntime)。ページ画像 → 印影ごとの (位置, 元の切り抜き, 印影だけにした画像)。
usage(単体): python seal_pipe.py S1.onnx S2.onnx IMAGE [IMAGE ...]   → IMAGE と同じ場所に *_seal_N.png(左 = 元の切り抜き、右 = 印影だけ)を書く
  切り抜きは LLM に渡して「誰の印か・日付は何か」を読ませる想定(このモデル自体は印影を読まない)。"""
import math, os, sys, time
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import ort_opts


def _seal_chroma_masks(rgb):
    """RGB 画像(uint8 または int16)から朱肉(濃〜薄墨)・青印・紫印のマスクを OpenCV uint8 SIMD で高速に返す。"""
    u8 = rgb if rgb.dtype == np.uint8 else np.clip(rgb, 0, 255).astype(np.uint8)
    R, G, B = cv2.split(u8)
    rg = cv2.subtract(R, G)
    rb = cv2.subtract(R, B)
    hue_ok = (rg.astype(np.uint16) * 3) >= (rb.astype(np.uint16) * 2)
    red_strong = (rg >= 20) & (rb >= 15) & (R >= 70) & hue_ok
    red_faint = (R >= 140) & (rg >= 13) & (rb >= 11) & (G <= 228) & (B <= 228) & (cv2.add(rg, rb) >= 26) & hue_ok
    red = red_strong | red_faint
    br = cv2.subtract(B, R)
    bg_ = cv2.subtract(B, G)
    blu = (br >= 20) & (bg_ >= 11) & (B >= 65)
    pur = (R >= 65) & (B >= 65) & (rg >= 18) & (bg_ >= 18) & (cv2.absdiff(R, B) <= 45)
    return red, blu, pur, red_strong


def boost_faint_vermilion(crop_bgr):
    """薄くかすれた朱肉(R-G が 12〜42 の低彩度領域)のみ、s3 検証器向けに朱肉方向コントラストを穏やかに復元する。"""
    b = crop_bgr[:, :, 0].astype(np.float32)
    g = crop_bgr[:, :, 1].astype(np.float32)
    r = crop_bgr[:, :, 2].astype(np.float32)
    rg = r - g; rb = r - b
    ver = (r >= 135.0) & (rg >= 11.0) & (rb >= 9.0) & (g >= 105.0)
    if float(ver.mean()) < 0.015:
        return crop_bgr
    strong_ver = (rg >= 58.0) & (r >= 90.0)
    if float(strong_ver.mean()) >= 0.035:
        return crop_bgr
    gain = np.where(ver, np.clip(48.0 / max(float(np.percentile(rg[ver], 85)), 12.0), 1.0, 2.35), 1.0)
    if isinstance(gain, np.ndarray) and float(gain.max()) <= 1.08:
        return crop_bgr
    g_new = np.clip(r - rg * gain, 0.0, 255.0)
    b_new = np.clip(r - rb * gain, 0.0, 255.0)
    return np.stack([b_new, g_new, r], axis=2).astype(np.uint8)


class SealPipe:
    STRONG = (0.01, 0.015); SURE = 0.7

    def __init__(self, s1, s2, threads=4, long_side=880, th=0.5, keep=None, th_lo=None, clean=True):
        self.keep = int(os.environ.get("SEAL_KEEP", 1)) if keep is None else keep; self.th_lo = float(os.environ.get("SEAL_TH_LO", 0)) if th_lo is None else th_lo
        so = ort_opts(threads); self.s1 = ort.InferenceSession(s1, so, providers=["CPUExecutionProvider"]); self.s2 = ort.InferenceSession(s2, so, providers=["CPUExecutionProvider"]); self.long, self.th = long_side, th; self.t = [0.0, 0.0]; self.clean = clean

    @classmethod
    def _split_1d(cls, m_loc, p_loc, depth=0):
        """4〜5連の密接承認印にも対応するため、短辺基準のピーク間隔 min_sep で再帰的に1次元谷分割を行う。"""
        if depth >= 4:
            return [m_loc]
        sh, sw = m_loc.shape
        if sw >= 1.60 * sh and sw >= 14:
            prof = (p_loc * m_loc).sum(0).astype(np.float32); ax = 1
        elif sh >= 1.60 * sw and sh >= 14:
            prof = (p_loc * m_loc).sum(1).astype(np.float32); ax = 0
        else:
            return [m_loc]
        sm = np.convolve(prof, np.array([1, 2, 3, 2, 1], np.float32) / 9.0, mode="same")
        smax = float(sm.max())
        if smax <= 0:
            return [m_loc]
        n = len(sm)
        minor = min(sw, sh)
        min_sep = max(6, int(0.68 * minor))
        pks = [i for i in range(n) if sm[i] >= 0.32 * smax and sm[i] >= sm[max(i - 1, 0)] and sm[i] >= sm[min(i + 1, n - 1)]]
        best = None
        for idx_a in range(len(pks)):
            for idx_b in range(idx_a + 1, len(pks)):
                i1, i2 = pks[idx_a], pks[idx_b]
                if i2 - i1 < min_sep:
                    continue
                iv = i1 + int(np.argmin(sm[i1:i2 + 1]))
                ratio = float(sm[iv]) / max(float(min(sm[i1], sm[i2])), 1e-6)
                if ratio < 0.78 and (best is None or ratio < best[0]):
                    best = (ratio, iv)
        if best is None:
            return [m_loc]
        iv = best[1]
        m1 = m_loc.copy(); m2 = m_loc.copy()
        if ax == 1:
            m1[:, iv:] = False; m2[:, :iv] = False
        else:
            m1[iv:, :] = False; m2[:iv, :] = False
        out = []
        for m_ in (m1, m2):
            if not m_.any():
                continue
            ys_c, xs_c = np.nonzero(m_)
            ya, yb, xa, xb = int(ys_c.min()), int(ys_c.max()) + 1, int(xs_c.min()), int(xs_c.max()) + 1
            for sub_m in cls._split_1d(m_[ya:yb, xa:xb], p_loc[ya:yb, xa:xb], depth + 1):
                full_m = np.zeros_like(m_)
                full_m[ya:yb, xa:xb] = sub_m
                if full_m.any():
                    out.append(full_m)
        return out if out else [m_loc]

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        rgb = None
        asp = max(H, W) / max(1.0, float(min(H, W)))
        eff_long = self.long
        if asp >= 2.2:
            eff_long = min(3600, int(round(self.long * math.sqrt(asp * 0.78))))
        elif max(H, W) < 900:
            eff_long = max(self.long, int(round(max(H, W) * 1.5)))
        f = eff_long / max(H, W, 1)
        sw = max(16, int(round(W * f)))
        sh = max(16, int(round(H * f)))
        sm_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA if f <= 1.0 else cv2.INTER_CUBIC)
        small = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2RGB) if sm_bgr.ndim == 3 else cv2.cvtColor(sm_bgr, cv2.COLOR_GRAY2RGB)
        # 完全2値(1-bit FAX)画像のみ、s1 入力テンソルに軽い平滑化をかけて黒文字格子の偽印影ピークを抑えつつ真の2値印影を保護
        sm_gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if sm_bgr.ndim == 3 else sm_bgr
        is_bilevel = float(((sm_gray > 24) & (sm_gray < 231)).mean()) <= 0.015
        s1_in = cv2.GaussianBlur(small, (3, 3), 0.85) if is_bilevel else small

        h, w = small.shape[:2]; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        x = np.full((1, 3, hp, wp), 1.0, np.float32)
        x[:, :, :h, :w] = cv2.dnn.blobFromImage(s1_in, 1.0 / 255.0)
        t = time.time(); p = self.s1.run(None, {"image": x})[0][0, 0][: (h + 3) // 4, : (w + 3) // 4]; self.t[0] += time.time() - t
        if float(p.max()) < 0.055:
            return []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        mh, mw = p.shape

        out = []; cand = []
        used_hi = np.zeros(p.shape, bool)
        n1, lab1, st1, _ = cv2.connectedComponentsWithStats((p > self.th).astype(np.uint8), connectivity=8)
        for k in range(1, n1):
            lx0, ly0, lbw, lbh, larea = [int(v) for v in st1[k]]
            if larea < 8 or lbw < 3 or lbh < 3:
                continue
            comp = lab1[ly0:ly0 + lbh, lx0:lx0 + lbw] == k
            p_sub = p[ly0:ly0 + lbh, lx0:lx0 + lbw]
            nc, clab, cst, ccent = cv2.connectedComponentsWithStats((comp & (p_sub > 0.62)).astype(np.uint8), connectivity=8)
            cores = sorted((c_id for c_id in range(1, nc) if cst[c_id, 4] >= 6), key=lambda c_id: -float(p_sub[clab == c_id].sum()))
            sel_cores = []
            for c_id in cores:
                cx_i, cy_i = float(ccent[c_id][0]), float(ccent[c_id][1])
                if all(((cx_i - float(ccent[j][0])) ** 2 + (cy_i - float(ccent[j][1])) ** 2) >= 25.0 for j in sel_cores):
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
                    if int(sub_t.sum()) < 6 or gbw < 2 or gbh < 2:
                        continue
                    used_hi[gy0:gy0 + gbh, gx0:gx0 + gbw] |= sub_t
                    sub_p = p[gy0:gy0 + gbh, gx0:gx0 + gbw]
                    cand.append((gx0, gy0, gbw, gbh, sub_t, float(sub_p[sub_t].mean())))

        # Pass 2: Hysteresis rescue (p > 0.16, peak >= 0.34 for faint/small seals)
        th_grow = min(0.16, self.th_lo) if self.th_lo else 0.16
        n2, lab2, stats2, _ = cv2.connectedComponentsWithStats((p > th_grow).astype(np.uint8), connectivity=8)
        hit_hi = set(np.unique(lab2[used_hi]).tolist())
        for k in range(1, n2):
            if k in hit_hi:
                continue
            lx0, ly0, lbw, lbh, larea = [int(v) for v in stats2[k]]
            comp = lab2[ly0:ly0 + lbh, lx0:lx0 + lbw] == k
            p_sub = p[ly0:ly0 + lbh, lx0:lx0 + lbw]
            pmax = float(p_sub[comp].max())
            if pmax >= 0.34:
                if larea < 6 or lbw < 2 or lbh < 2:
                    continue
            elif self.th_lo and pmax >= self.th_lo:
                if larea < 10 or lbw < 3 or lbh < 3:
                    continue
            else:
                continue
            for sm_ in self._split_1d(comp, p_sub):
                ys_s, xs_s = np.nonzero(sm_)
                if len(xs_s) == 0:
                    continue
                sx_a, sy_a, sx_b, sy_b = int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1
                gbw, gbh = sx_b - sx_a, sy_b - sy_a
                sub_t = sm_[sy_a:sy_b, sx_a:sx_b]
                if int(sub_t.sum()) >= 5 and gbw >= 2 and gbh >= 2:
                    used_hi[ly0 + sy_a:ly0 + sy_b, lx0 + sx_a:lx0 + sx_b] |= sub_t
                    sub_p = p[ly0 + sy_a:ly0 + sy_b, lx0 + sx_a:lx0 + sx_b]
                    cand.append((lx0 + sx_a, ly0 + sy_a, gbw, gbh, sub_t, float(sub_p[sub_t].mean())))

        if small.size:
            sr, sg, sb = cv2.split(small)
            is_color = int(cv2.subtract(cv2.max(cv2.max(sr, sg), sb), cv2.min(cv2.min(sr, sg), sb)).max()) >= 16
        else:
            is_color = False
        red_all = blu_all = pur_all = any_chr_all = None

        # Pass 3: 6mm極小訂正印・4in1縮小印・薄墨角印の有彩色救済 (s1微弱ピーク >= 0.06 と重なる独立した朱/青/紫塊を候補追加)
        if is_color:
            red_all, blu_all, pur_all, _ = _seal_chroma_masks(small)
            any_chr_all = red_all | blu_all | pur_all
            c_all = (red_all | blu_all | pur_all).astype(np.uint8) * 255
            if int(c_all.sum()) >= 255 * 18:
                c_cl = cv2.morphologyEx(c_all, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                nc_c, _, st_c, _ = cv2.connectedComponentsWithStats(c_cl, connectivity=8)
                cov_s1 = cv2.dilate(used_hi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                max_c_span = max(80, int(round(0.30 * min(w, h))))
                for kc in range(1, nc_c):
                    cx0, cy0, cbw, cbh, carea = [int(v) for v in st_c[kc]]
                    if cbw < 14 or cbh < 14 or max(cbw, cbh) > max_c_span or carea < 45:
                        continue
                    asp_c = max(cbw, cbh) / max(1.0, float(min(cbw, cbh)))
                    if asp_c > 2.35:
                        continue
                    mx0, my0 = max(0, cx0 // 4), max(0, cy0 // 4)
                    mx1, my1 = min(mw, (cx0 + cbw + 3) // 4), min(mh, (cy0 + cbh + 3) // 4)
                    if mx1 <= mx0 or my1 <= my0:
                        continue
                    if float(cov_s1[my0:my1, mx0:mx1].mean()) >= 0.35:
                        continue
                    sub_p = p[my0:my1, mx0:mx1]
                    if float(sub_p.max()) >= 0.055:
                        sm_m = np.ones((my1 - my0, mx1 - mx0), bool)
                        used_hi[my0:my1, mx0:mx1] |= sm_m
                        cand.append((mx0, my0, mx1 - mx0, my1 - my0, sm_m, max(0.15, float(sub_p.mean()))))

        if is_color and cand:
            max_s1_span = max(32, int(round(0.26 * max(min(w, h), int(0.25 * max(w, h))) / 4.0)))
            refined_cand = []
            _k9 = np.ones((9, 9), np.uint8)
            for x0, y0, bw, bh, sub_t, sc in cand:
                if max(bw, bh) <= max_s1_span:
                    refined_cand.append((x0, y0, bw, bh, sub_t, sc))
                else:
                    sx0, sy0, sx1, sy1 = 4 * x0, 4 * y0, min(w, 4 * (x0 + bw)), min(h, 4 * (y0 + bh))
                    if sx1 <= sx0 or sy1 <= sy0:
                        continue
                    seed_s = cv2.resize(sub_t.astype(np.uint8), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST) > 0
                    c_ink = (any_chr_all[sy0:sy1, sx0:sx1] & seed_s).astype(np.uint8)
                    closed = cv2.morphologyEx(c_ink, cv2.MORPH_CLOSE, _k9)
                    nc_i, _, st_i, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
                    for ki in range(1, nc_i):
                        ix0, iy0, ibw, ibh, iarea = [int(v) for v in st_i[ki]]
                        if iarea < 20 or ibw < 7 or ibh < 7:
                            continue
                        # 横一列に並んだ複数印が色クロージングで繋がった場合も _split_1d で分割
                        mx0 = max(0, (sx0 + ix0) // 4); my0 = max(0, (sy0 + iy0) // 4)
                        mx1 = min(mw, (sx0 + ix0 + ibw + 3) // 4); my1 = min(mh, (sy0 + iy0 + ibh + 3) // 4)
                        if mx1 - mx0 >= 2 and my1 - my0 >= 2:
                            sub_p = p[my0:my1, mx0:mx1]
                            base_m = np.ones((my1 - my0, mx1 - mx0), bool)
                            for sm_p in self._split_1d(base_m, sub_p):
                                ys_p, xs_p = np.nonzero(sm_p)
                                if len(xs_p) == 0: continue
                                xa_p, ya_p, xb_p, yb_p = int(xs_p.min()), int(ys_p.min()), int(xs_p.max()) + 1, int(ys_p.max()) + 1
                                if max(xb_p - xa_p, yb_p - ya_p) <= max_s1_span and (xb_p - xa_p) >= 2 and (yb_p - ya_p) >= 2:
                                    sp_slice = sub_p[ya_p:yb_p, xa_p:xb_p]
                                    refined_cand.append((mx0 + xa_p, my0 + ya_p, xb_p - xa_p, yb_p - ya_p, sm_p[ya_p:yb_p, xa_p:xb_p], float(sp_slice.mean())))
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
        max_side_px = int(max(0.42 * min(W, H), min(0.88 * min(W, H), 0.24 * max(W, H))))

        for ci_idx, (x0, y0, bw, bh, sub_t, sc) in enumerate(cand, start=1):
            sx0, sy0, sx1, sy1 = 4 * x0, 4 * y0, min(w, 4 * (x0 + bw)), min(h, 4 * (y0 + bh))
            if is_color and sx1 > sx0 and sy1 > sy0:
                span0 = max(sx1 - sx0, sy1 - sy0)
                pad = int(round(0.85 * span0)) + 16
                wx0, wy0, wx1, wy1 = max(0, sx0 - pad), max(0, sy0 - pad), min(w, sx1 + pad), min(h, sy1 + pad)
                red = red_all[wy0:wy1, wx0:wx1]
                blu = blu_all[wy0:wy1, wx0:wx1]
                pur = pur_all[wy0:wy1, wx0:wx1]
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
                n_red, n_blu, n_pur = int((red & seed_w).sum()), int((blu & seed_w).sum()), int((pur & seed_w).sum())
                ink = (red if (n_red >= n_blu and n_red >= n_pur) else (blu if n_blu >= n_pur else pur)).copy()
                if other_guard is not None:
                    ink &= ~other_guard
                n_hit = max(n_red, n_blu, n_pur)
                if n_hit >= 12 and n_hit >= int(0.04 * max(1, int(seed_w.sum()))):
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
                            gw_c, gh_c = gx1 - gx0, gy1 - gy0
                            tol = max(12, int(0.32 * max(gw_c, gh_c)))
                            cx_s, cy_s = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                            lim = 1.45 * span0
                            # 無彩色折り目・罫線への滲み出し尾を切り詰めつつ有彩色印影全体を囲む
                            sx0 = max(gx0 - 2, min(sx0, max(gx0, int(round(cx_s - lim))))) if sx0 < gx0 - tol else min(sx0, max(gx0, int(round(cx_s - lim))))
                            sy0 = max(gy0 - 2, min(sy0, max(gy0, int(round(cy_s - lim))))) if sy0 < gy0 - tol else min(sy0, max(gy0, int(round(cy_s - lim))))
                            sx1 = min(gx1 + 2, max(sx1, min(gx1, int(round(cx_s + lim))))) if sx1 > gx1 + tol else max(sx1, min(gx1, int(round(cx_s + lim))))
                            sy1 = min(gy1 + 2, max(sy1, min(gy1, int(round(cy_s + lim))))) if sy1 > gy1 + tol else max(sy1, min(gy1, int(round(cy_s + lim))))

            # タイトな検出矩形 box と、s3/s2 推論用の余白付き正方形 crop を分離生成
            tbx0 = max(0, int(round((sx0 - 2.0) / f)))
            tby0 = max(0, int(round((sy0 - 2.0) / f)))
            tbx1 = min(W, int(round((sx1 + 2.0) / f)))
            tby1 = min(H, int(round((sy1 + 2.0) / f)))
            ms = 0.16 * max(sx1 - sx0, sy1 - sy0) + 4.0
            X0, Y0, X1, Y1 = [int(round(v / f)) for v in (sx0 - ms, sy0 - ms, sx1 + ms, sy1 + ms)]
            side = max(X1 - X0, Y1 - Y0)
            if side <= 6 or (is_color and side > max_side_px):
                continue
            cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2
            X0, Y0 = cx - side // 2, cy - side // 2; X1, Y1 = X0 + side, Y0 + side
            xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X1, W), min(Y1, H)
            if xa >= xb or ya >= yb or tbx0 >= tbx1 or tby0 >= tby1:
                continue
            canvas = np.full((side, side, 3), 255, np.uint8)
            canvas[ya - Y0:yb - Y0, xa - X0:xb - X0] = rgb[ya:yb, xa:xb]
            crop_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            c128_interp = cv2.INTER_AREA if side >= 128 else cv2.INTER_CUBIC
            sy_a, sy_b = max(0, sy0), min(h, sy1)
            sx_a, sx_b = max(0, sx0), min(w, sx1)
            has_chr = bool(is_color and (sy_b - sy_a) * (sx_b - sx_a) >= 12 and int(any_chr_all[sy_a:sy_b, sx_a:sx_b].sum()) >= 16)
            out.append({
                "box": [tbx0, tby0, tbx1, tby1],
                "score": round(sc, 3),
                "crop": crop_bgr,
                "orig_side": int(side),
                "is_chroma": bool(has_chr),
                "_c128": cv2.resize(canvas, (128, 128), interpolation=c128_interp),
                "_raw_crop": crop_bgr,
            })
        if not self.clean: return out
        self.clean_items(out); return [o for o in out if o["level"] >= self.keep]

    def clean_items(self, out):
        """候補に、印影だけにした画像(clean)と濃さ(strong)・段階(level)を付ける。"""
        out = [o for o in out if "_c128" in o]
        if out:
            t = time.time(); ink = self.s2.run(None, {"image": np.stack([o.pop("_c128") for o in out]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0})[0][:, 0]; self.t[1] += time.time() - t
            for o, a in zip(out, ink):
                o.pop("_raw_crop", None)
                g = (255 - np.clip(a, 0, 1) * 255).astype(np.uint8)
                o["clean"] = cv2.merge([g, g, np.full_like(g, 255)])
                o["ink"] = float(a.mean()); o["strong"] = float((a > 0.7).mean())
                o["level"] = int(o["strong"] >= self.STRONG[0]) + int(o["strong"] >= self.STRONG[1] and o["score"] >= self.SURE)
        return out


def sheet(items, cell=128):
    if not items: return np.full((cell * 2, cell, 3), 128, np.uint8)
    return np.concatenate([np.concatenate([cv2.resize(o["crop"], (cell, cell), interpolation=cv2.INTER_AREA) for o in items], 1), np.concatenate([o["clean"] for o in items], 1)])


if __name__ == "__main__":
    pipe = SealPipe(sys.argv[1], sys.argv[2])
    for f in sys.argv[3:]:
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR); res = pipe(im); print(f, [(o["box"], o["score"], "確実" if o["level"] == 2 else "候補") for o in res])
        for k, o in enumerate(res): cv2.imencode(".png", np.concatenate([cv2.resize(o["crop"], (128, 128)), o["clean"]], 1))[1].tofile(f.rsplit(".", 1)[0] + f"_seal_{k}.png")
