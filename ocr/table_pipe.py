"""表の構造を読む(CPU、onnxruntime と OpenCV だけ)。モデル t1(train_table.py)の地図 3 枚(表の領域 / 行の区切り / 列の区切り)から、
  (1) 表の領域をつながりで分けて表の箱にする (2) 箱の中で、行の区切りの地図を横に平均した山を行の境目、列の区切りの地図を縦に平均した山を列の境目にする
  (3) 隣り合うマスの間に区切りが見えなければ、2 つのマスを 1 つのセル(結合セル)にする。
  TableFinder(onnx)(白黒の画像) → [{box: [x0, y0, x1, y1], rows: [y...], cols: [x...], cells: [[r0, c0, r1, c1, x0, y0, x1, y1]]}](元の画像の画素)
  assign(tables, lines): OCR の行を、重なりのいちばん大きいセルに入れる → 表ごとの 2 次元の文字の表。"""
import math, time
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import ort_opts

_K3 = np.ones((3, 3), np.uint8)


def _peaks(v, th, gap):
    """1 次元の点数の山(th 以上、互いに gap 以上離れたもの)の位置"""
    v = np.convolve(v, np.ones(3) / 3, mode="same"); idx = [i for i in range(len(v)) if v[i] >= th and v[i] >= v[max(i - 1, 0)] and v[i] >= v[min(i + 1, len(v) - 1)]]; out = []
    for i in sorted(idx, key=lambda i: -v[i]):
        if all(abs(i - j) >= gap for j in out): out.append(i)
    return sorted(out)


def _dark_band_lines(sm, p0_map, line_len):
    """濃紺・黒背景に白抜き文字/白細線が入った見出し・合計バーを検出し、
    (1) b_clean から消去すべき帯内部マスク、(2) 帯の上下端横線、(3) 帯の左右端＋白抜き縦区切り線 を返す。"""
    sh, sw = sm.shape
    mh, mw = p0_map.shape
    dark = (sm < 108).astype(np.uint8) * 255
    if int(dark.sum()) < 255 * line_len * 4:
        return None, None, None
    band = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((5, max(2 * line_len, 40)), np.uint8))
    n_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    if n_b <= 1:
        return None, None, None
    mask_interior = np.zeros((sh, sw), bool)
    dh = np.zeros((sh, sw), bool)
    dv = np.zeros((sh, sw), bool)
    any_ok = False
    for k in range(1, n_b):
        bx, by, bw, bh, barea = [int(v) for v in st_b[k]]
        if bw < max(2 * line_len, 48) or bh < 8 or bh > max(76, sh // 6) or bw < 2.5 * bh:
            continue
        sub = sm[by:by + bh, bx:bx + bw]
        # 黒文字行のクロージング誤結合を除外するため、元の未クロージング暗画素比率 >= 62% かつ中央値 < 105 を要求
        if float((sub < 115).mean()) < 0.62 or float(np.median(sub)) >= 105.0:
            continue
        white_r = float((sub >= 148).mean())
        if not (0.015 <= white_r <= 0.38):
            continue
        mx0, mx1 = max(0, bx // 2), min(mw, (bx + bw + 1) // 2)
        my0 = max(0, (by - bh) // 2)
        my1 = min(mh, (by + 2 * bh + 1) // 2)
        if mx1 <= mx0 or my1 <= my0 or float(p0_map[my0:my1, mx0:mx1].max()) < 0.25:
            continue
        any_ok = True
        if bh > 4 and bw > 4:
            mask_interior[by + 1:by + bh - 1, bx + 1:bx + bw - 1] = True
        dh[by:min(sh, by + 2), bx:bx + bw] = True
        dh[max(0, by + bh - 2):by + bh, bx:bx + bw] = True
        dv[by:by + bh, bx:min(sw, bx + 2)] = True
        dv[by:by + bh, max(0, bx + bw - 2):bx + bw] = True
        # 帯内部の白抜き縦区切り線(2x縮小では1px白線が中間輝度になるため帯内部の適応閾値＋高さ比で判定)
        if bh >= 8:
            sub_in = sub[2:-2, :]
            bg_med = float(np.median(sub))
            div_thr = min(145.0, max(98.0, bg_med + 34.0))
            inv_in = (sub_in >= div_thr).astype(np.uint8) * 255
            k_h = max(6, int(0.75 * max(1, bh - 4)))
            v_white = cv2.morphologyEx(inv_in, cv2.MORPH_OPEN, np.ones((k_h, 1), np.uint8)) > 0
            # 文字ストロークと区別するため幅 <= 4px の細い縦線のみ採用
            v_thick = cv2.morphologyEx(inv_in, cv2.MORPH_OPEN, np.ones((k_h, 5), np.uint8)) > 0
            v_div = (v_white & ~v_thick).any(0)
            if v_div.any():
                dv[by:by + bh, bx:bx + bw][:, v_div] = True
        else:
            inv_b = (sub >= 145).astype(np.uint8) * 255
            v_white = cv2.morphologyEx(inv_b, cv2.MORPH_OPEN, np.ones((max(6, int(0.65 * bh)), 1), np.uint8)) > 0
            v_thick = cv2.morphologyEx(inv_b, cv2.MORPH_OPEN, np.ones((max(6, int(0.65 * bh)), 5), np.uint8)) > 0
            dv[by:by + bh, bx:bx + bw] |= (v_white & ~v_thick)
    if not any_ok:
        return None, None, None
    return mask_interior, dh, dv


def _subtle_and_dashed_lines(sm, hl_base, vl_base, p0_map, line_len):
    """既存の実線格子がある領域には一切干渉せず、淡色細実線(ゼブラ表・パステル背景境界)および長い点線・破線罫線を抽出する。
    通常アスペクト比では既存保護ロジックを厳密維持し、2解像度ワイド表かつ低ノイズ背景(rough<=3)でのみ明灰色1次元狭幅谷を補完する。"""
    sh, sw = sm.shape
    if float(p0_map.max()) < 0.45 or min(sh, sw) < 18:
        return hl_base, vl_base
    is_dual_wide = (sw >= 1600 and sw >= int(1.65 * sh))
    if not is_dual_wide:
        p0_up = cv2.resize((p0_map > 0.42).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        p0_dil = cv2.dilate(p0_up, np.ones((15, 15), np.uint8)) > 0
        if not p0_dil.any():
            return hl_base, vl_base
        forbid = np.zeros((sh, sw), bool)
        lm_base = cv2.dilate((hl_base | vl_base).astype(np.uint8), np.ones((5, 5), np.uint8))
        nb_c, _, st_b, _ = cv2.connectedComponentsWithStats(lm_base, connectivity=8)
        for kc in range(1, nb_c):
            bx, by, bw_c, bh_c, _ = [int(v) for v in st_b[kc]]
            if bw_c >= 2 * line_len and bh_c >= 28:
                nh_r = int((hl_base[by:by + bh_c, bx:bx + bw_c].mean(1) >= 0.45).sum())
                nv_r = int((vl_base[by:by + bh_c, bx:bx + bw_c].mean(0) >= 0.45).sum())
                if nh_r >= 3 and nv_r >= 2:
                    forbid[by:by + bh_c, bx:bx + bw_c] = True
        allow = p0_dil & (~forbid)
        if not allow.any():
            return hl_base, vl_base
        L_sub = max(3 * line_len, 96)
        ys_a = np.flatnonzero(allow.any(1))
        xs_a = np.flatnonzero(allow.any(0))
        pad = L_sub + 8
        ry0, ry1 = max(0, int(ys_a[0]) - pad), min(sh, int(ys_a[-1]) + 1 + pad)
        rx0, rx1 = max(0, int(xs_a[0]) - pad), min(sw, int(xs_a[-1]) + 1 + pad)
        sm_r = sm[ry0:ry1, rx0:rx1]
        al_r = allow[ry0:ry1, rx0:rx1]
        bg_h = cv2.medianBlur(sm_r, 9)
        thin = cv2.compare(cv2.subtract(bg_h, sm_r), 8, cv2.CMP_GE)
        v_char = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
        h_char = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
        thin_h = cv2.bitwise_and(thin, cv2.bitwise_not(v_char))
        thin_v = cv2.bitwise_and(thin, cv2.bitwise_not(h_char))
        cl_h = cv2.morphologyEx(thin_h, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
        cl_v = cv2.morphologyEx(thin_v, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
        cand_h = (cv2.morphologyEx(cl_h, cv2.MORPH_OPEN, np.ones((1, L_sub), np.uint8)) > 0) & al_r
        cand_v = (cv2.morphologyEx(cl_v, cv2.MORPH_OPEN, np.ones((L_sub, 1), np.uint8)) > 0) & al_r
        if not cand_h.any() and not cand_v.any():
            return hl_base, vl_base
        tf = (thin > 0).astype(np.float32)
        if cand_h.any():
            fr_h = cv2.blur(tf, (L_sub, 1))
            both_h = np.maximum(
                0.5 * (np.roll(fr_h, -3, axis=0) + np.roll(fr_h, -5, axis=0)),
                0.5 * (np.roll(fr_h, 3, axis=0) + np.roll(fr_h, 5, axis=0)),
            )
            cand_h &= (both_h < 0.055)
        if cand_v.any():
            fr_v = cv2.blur(tf, (1, L_sub))
            both_v = np.maximum(
                0.5 * (np.roll(fr_v, -3, axis=1) + np.roll(fr_v, -5, axis=1)),
                0.5 * (np.roll(fr_v, 3, axis=1) + np.roll(fr_v, 5, axis=1)),
            )
            cand_v &= (both_v < 0.055)
        if not cand_h.any() and not cand_v.any():
            return hl_base, vl_base
        hl_out = hl_base.copy(); vl_out = vl_base.copy()
        hl_out[ry0:ry1, rx0:rx1] |= cand_h
        vl_out[ry0:ry1, rx0:rx1] |= cand_v
        return hl_out, vl_out

    # 2解像度ワイド表: 背景粗さ(中央値 <= 3)のときのみ 4階調以上の明灰色細線・パステル境界を抽出(FAX/ハーフトーン紙面ノイズは棄却)
    sm16 = sm.astype(np.int16)
    sm_b5 = cv2.blur(sm, (5, 5)).astype(np.int16)
    bg_rough = float(np.median(np.abs(sm16[::4, ::4] - sm_b5[::4, ::4])))
    p0_bin = cv2.morphologyEx((p0_map > 0.24).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    np_c, lp_c, st_p, _ = cv2.connectedComponentsWithStats(p0_bin, connectivity=8)
    p0_keep = np.zeros_like(p0_bin)
    for kp in range(1, np_c):
        px, py, pw, ph, parea = [int(v) for v in st_p[kp]]
        if parea < 32:
            continue
        m_kp = (lp_c[py:py + ph, px:px + pw] == kp)
        sub_p0 = p0_map[py:py + ph, px:px + pw]
        if float(sub_p0[m_kp].max()) >= 0.55 and float(sub_p0[m_kp].mean()) >= 0.34:
            if float(sub_p0.mean()) >= 0.30:
                p0_keep[py:py + ph, px:px + pw] = 1
            else:
                p0_keep[py:py + ph, px:px + pw][m_kp] = 1
    if not p0_keep.any():
        return hl_base, vl_base

    bg_h = cv2.medianBlur(sm, 9)
    diff = np.maximum(0, bg_h.astype(np.int16) - sm16)
    L_sub = max(3 * line_len, 96)
    thin = (diff >= 8).astype(np.uint8) * 255
    v_char = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
    h_char = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
    thin_h = thin & (~v_char)
    thin_v = thin & (~h_char)
    cl_h = cv2.morphologyEx(thin_h, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    cl_v = cv2.morphologyEx(thin_v, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
    cand_h = cv2.morphologyEx(cl_h, cv2.MORPH_OPEN, np.ones((1, L_sub), np.uint8)) > 0
    cand_v = cv2.morphologyEx(cl_v, cv2.MORPH_OPEN, np.ones((L_sub, 1), np.uint8)) > 0
    if cand_h.any():
        fr_h = cv2.blur((thin_h > 0).astype(np.float32), (L_sub, 1))
        both_h = np.maximum(
            0.5 * (np.roll(fr_h, -3, axis=0) + np.roll(fr_h, -5, axis=0)),
            0.5 * (np.roll(fr_h, 3, axis=0) + np.roll(fr_h, 5, axis=0)),
        )
        cand_h &= (both_h < 0.060)
    if cand_v.any():
        fr_v = cv2.blur((thin_v > 0).astype(np.float32), (1, L_sub))
        both_v = np.maximum(
            0.5 * (np.roll(fr_v, -3, axis=1) + np.roll(fr_v, -5, axis=1)),
            0.5 * (np.roll(fr_v, 3, axis=1) + np.roll(fr_v, 5, axis=1)),
        )
        cand_v &= (both_v < 0.060)

    if bg_rough <= 3.0:
        dark_ink = (sm16 < 168).astype(np.float32)
        bg_up = np.maximum.reduce([np.roll(sm16, 2, axis=0), np.roll(sm16, 3, axis=0), np.roll(sm16, 4, axis=0)])
        bg_dn = np.maximum.reduce([np.roll(sm16, -2, axis=0), np.roll(sm16, -3, axis=0), np.roll(sm16, -4, axis=0)])
        val_h = np.minimum(bg_up, bg_dn) - sm16
        h_hit = ((sm16 >= 175) & (val_h >= 4) & (val_h <= 52)).astype(np.uint8)
        h_wide = cv2.morphologyEx(h_hit, cv2.MORPH_OPEN, np.ones((4, 1), np.uint8))
        cont_h = cv2.morphologyEx(cv2.morphologyEx((h_hit & (~h_wide)) * 255, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)), cv2.MORPH_OPEN, np.ones((1, L_sub), np.uint8)) > 0
        if cont_h.any():
            cont_h &= (cv2.blur(dark_ink, (L_sub, 1)) < 0.06)
            cand_h |= cont_h

        bg_lf = np.maximum.reduce([np.roll(sm16, 2, axis=1), np.roll(sm16, 3, axis=1), np.roll(sm16, 4, axis=1)])
        bg_rt = np.maximum.reduce([np.roll(sm16, -2, axis=1), np.roll(sm16, -3, axis=1), np.roll(sm16, -4, axis=1)])
        val_v = np.minimum(bg_lf, bg_rt) - sm16
        v_hit = ((sm16 >= 175) & (val_v >= 4) & (val_v <= 52)).astype(np.uint8)
        v_wide = cv2.morphologyEx(v_hit, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
        cont_v = cv2.morphologyEx(cv2.morphologyEx((v_hit & (~v_wide)) * 255, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((L_sub, 1), np.uint8)) > 0
        if cont_v.any():
            cont_v &= (cv2.blur(dark_ink, (1, L_sub)) < 0.06)
            cand_v |= cont_v

    if not cand_h.any() and not cand_v.any():
        return hl_base, vl_base
    p0_up = cv2.resize(p0_keep, (sw, sh), interpolation=cv2.INTER_NEAREST)
    p0_dil = cv2.dilate(p0_up, np.ones((15, 15), np.uint8)) > 0
    forbid_box = np.zeros((sh, sw), bool)
    if bg_rough > 3.0:
        lm_base = cv2.dilate((hl_base | vl_base).astype(np.uint8), np.ones((5, 5), np.uint8))
        nb_c, _, st_b, _ = cv2.connectedComponentsWithStats(lm_base, connectivity=8)
        for kc in range(1, nb_c):
            bx, by, bw_c, bh_c, _ = [int(v) for v in st_b[kc]]
            if bw_c >= 2 * line_len and bh_c >= 28:
                nh_r = int((hl_base[by:by + bh_c, bx:bx + bw_c].mean(1) >= 0.45).sum())
                nv_r = int((vl_base[by:by + bh_c, bx:bx + bw_c].mean(0) >= 0.45).sum())
                if nh_r >= 3 and nv_r >= 2:
                    forbid_box[by:by + bh_c, bx:bx + bw_c] = True
    forbid_h = forbid_box | (cv2.dilate(hl_base.astype(np.uint8), np.ones((9, 1), np.uint8)) > 0)
    forbid_v = forbid_box | (cv2.dilate(vl_base.astype(np.uint8), np.ones((1, 9), np.uint8)) > 0)
    return (hl_base | (cand_h & p0_dil & (~forbid_h))), (vl_base | (cand_v & p0_dil & (~forbid_v)))

class TableFinder:
    def __init__(self, onnx, threads=2, long_side=1024, th_reg=0.5, th_sep=0.3, th_merge=0.25, min_area=400, min_mean=0.0, q=None, mix=None, lines=False, line_len=25, line_cov=0.6, min_lines=2, add_lines=True, grow=True, agree=0.6, grow_r=0.7, keep_cov=0.2, split=True, split_cov=0.25, deskew=True, max_skew=4.0, photo_dark=40, soft=True, noise_th=0.03, partial="c", part_tol=6, th_merge_ruled=None, speck=3, comp=True, comp_span=0.5, comp_sup=0.0, comp_cov=0.2, comp_force=True, th_merge_comp=None, comp_prow=False, model_reg=0.82, model_cols=2, comp_edge=10, part_noisy=0.7, side=0.35, soft_all=False, soft_frac=0.7, join_gap=45, join_al=8, join_reg=0.6, keep_sc=0.8, join_closed=True, photo_ring=True, norm=True, bin_c=12, flat=True, dark_abs=90, norm_model=False, norm_skew=True, noisy_edge=8, noisy_tol=2, join_h=True, bridge=0, unruled_chk=True):
        self.join_h, self.bridge, self.unruled_chk = join_h, bridge, unruled_chk
        self.noisy_edge, self.noisy_tol = noisy_edge, noisy_tol
        self.norm_model, self.norm_skew = norm_model, norm_skew
        self.flat, self.dark_abs = flat, dark_abs
        self.photo_ring, self.norm, self.bin_c = photo_ring, norm, bin_c
        self.keep_sc = keep_sc; self.join_closed = join_closed
        self.join_gap, self.join_al, self.join_reg = join_gap, join_al, join_reg
        self.side, self.soft_all, self.soft_frac = side, soft_all, soft_frac
        self.comp_edge, self.part_noisy = comp_edge, part_noisy
        self.model_reg, self.model_cols = model_reg, model_cols
        self.comp_force, self.th_merge_comp, self.comp_prow = comp_force, th_merge_comp, comp_prow
        self.speck = speck; self.comp, self.comp_span, self.comp_sup, self.comp_cov = comp, comp_span, comp_sup, comp_cov
        self.partial, self.part_tol, self.th_merge_ruled = partial, part_tol, th_merge if th_merge_ruled is None else th_merge_ruled
        self.soft, self.noise_th = soft, noise_th; self.photo_dark = photo_dark; self.deskew, self.max_skew = deskew, max_skew; self.split, self.split_cov = split, split_cov; self.grow, self.agree, self.grow_r, self.keep_cov = grow, agree, grow_r, keep_cov; self.lines, self.line_len, self.line_cov, self.min_lines, self.add_lines = lines, line_len, line_cov, min_lines, add_lines
        onnx = onnx if isinstance(onnx, (list, tuple)) else [onnx]; self.sess_all = [ort.InferenceSession(f, ort_opts(threads), providers=["CPUExecutionProvider"]) for f in onnx]; self.sess = self.sess_all[0]; self.mix = mix
        self.long, self.th_reg, self.th_sep, self.th_merge, self.min_area, self.min_mean = long_side, th_reg, th_sep, th_merge, min_area, min_mean; self.q = q
        self.t = 0.0

    def _dual_longs(self, H, W, long_side):
        req_long = self.long if long_side is None else int(long_side)
        m_max, m_min = max(H, W), max(1, min(H, W))
        if self.lines and m_max >= 1600 and m_max >= 1.65 * m_min:
            line_long = min(m_max, max(req_long, min(2880, int(round(1120.0 * m_max / m_min)))))
            net_long = min(req_long, 1440)
            return line_long, net_long
        return req_long, req_long

    def maps(self, g, long_side=None):
        H, W = g.shape[:2]
        line_long, net_long = self._dual_longs(H, W, long_side)
        self._dual_ratio = float(line_long) / float(max(net_long, 1))
        f = line_long / max(H, W)
        sc = getattr(self, "_scache", None)
        if sc is not None and sc[0] is g and sc[1].shape == (max(1, int(H * f)), max(1, int(W * f))):
            small, nsm = sc[1], sc[2]; self._scache = None
        else:
            self._scache = None
            small = cv2.resize(g, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA if f <= 1.0 else cv2.INTER_CUBIC); nsm = None
        h, w = small.shape
        self._small = small; self._nsm = (nsm if nsm is not None else self._normalize(small)) if self.lines else small
        if net_long != line_long:
            fn = net_long / max(H, W)
            sm_n = cv2.resize(self._nsm if self.norm_model else small, (max(1, int(W * fn)), max(1, int(H * fn))), interpolation=cv2.INTER_AREA)
        else:
            sm_n = self._nsm if self.norm_model else small
        hn, wn = sm_n.shape; hp, wp = (hn + 31) // 32 * 32, (wn + 31) // 32 * 32
        x = np.full((1, 1, hp, wp), 1.0, np.float32); np.multiply(sm_n, np.float32(1.0 / 255.0), out=x[0, 0, :hn, :wn], casting="unsafe")
        t = time.time()
        ps = [se.run(None, {"image": x})[0][0] for se in self.sess_all]
        p = ps[0] if len(ps) == 1 else np.stack([sum(w_[c] * q_[c] for w_, q_ in zip(self.mix or [[1 / len(ps)] * 3] * len(ps), ps)) for c in range(3)])
        self.t += time.time() - t
        p = p[:, :(hn + 1) // 2, :(wn + 1) // 2]
        th_p, tw_p = (h + 1) // 2, (w + 1) // 2
        if p.shape[1:] != (th_p, tw_p):
            p = np.stack([cv2.resize(p[c], (tw_p, th_p), interpolation=cv2.INTER_LINEAR) for c in range(3)], 0)
        return p, f

    def _normalize(self, sm):
        if self.flat:
            h, w = sm.shape
            q = cv2.resize(sm, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
            bg = cv2.GaussianBlur(cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), (0, 0), 2)
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            sm = np.clip(sm.astype(np.float32) * 255.0 / np.maximum(bg, 1.0), 0, 255).astype(np.uint8)
        if self.norm:
            sub = sm[::4, ::4].ravel(); cdf = np.cumsum(np.bincount(sub, minlength=256)); n = sub.size
            lo = int(np.searchsorted(cdf, 0.01 * n, side="right")); hi = int(np.searchsorted(cdf, 0.90 * n, side="right"))
            if hi - lo > 30 and (lo > 40 or hi < 215):
                lut = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8); sm = lut[sm]
        return sm

    def skew(self, g, long_side=None):
        long_v = self.long if long_side is None else int(long_side)
        H, W = g.shape[:2]; f = long_v / max(H, W); sm = cv2.resize(g, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA if f <= 1.0 else cv2.INTER_CUBIC)
        sub_s = sm[::4, ::4]
        if int(sub_s.max()) - int(sub_s.min()) < 15:
            self._scache = (g, sm, sm, True); return 0.0
        use_norm = self.lines and self.norm_skew; nsm = self._normalize(sm) if use_norm else sm
        b = cv2.adaptiveThreshold(nsm, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        if cv2.countNonZero(b) < 200:
            self._scache = (g, sm, nsm if use_norm else None, True); return 0.0
        self._scache = (g, sm, nsm if use_norm else None, False)
        h, w = b.shape; S = min(48, max(8, w // 12)); xs = np.linspace(0, w, S + 1, dtype=np.int32); xc = 0.5 * (xs[:-1] + xs[1:]) - 0.5 * w
        P = np.ascontiguousarray(np.add.reduceat(b, xs[:-1], axis=1, dtype=np.int32).T, dtype=np.float32)
        pad = int(math.ceil(0.5 * w * math.sin(math.radians(self.max_skew)))) + 4; Pp = np.pad(P, ((0, 0), (pad, pad)))
        def score(a):
            dy = np.rint(-math.sin(math.radians(a)) * xc).astype(np.int32); offs = pad - dy; v = Pp[0, int(offs[0]):int(offs[0]) + h].copy()
            for k in range(1, S): o = int(offs[k]); v += Pp[k, o:o + h]
            d = v[1:] - v[:-1]; return float(np.dot(d, d))
        best = max(np.arange(-self.max_skew, self.max_skew + 1e-6, 0.2), key=score); best = max(np.arange(best - 0.2, best + 0.21, 0.05), key=score); return float(best)

    def __call__(self, g, long_side=None):
        if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        self._scache = None; a = self.skew(g, long_side=long_side) if self.deskew else 0.0
        if abs(a) < 0.15: out = self._find(g, long_side=long_side)
        else:
            self._scache = None; H, W = g.shape; M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0); out = self._find(cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255), long_side=long_side); Mi = cv2.invertAffineTransform(M)
            def back(x0, y0, x1, y1): q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) @ Mi[:, :2].T + Mi[:, 2]; return q
            for t in out:
                q = back(*t["box"]); t["quad"] = q.tolist(); t["box"] = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
                for c in t["cells"]: q = back(*c[4:8]); c[4:8] = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]; c.append(q.tolist())
        self._scache = None
        for t in out: t["skew"] = a
        self.info = {"skew": round(float(a), 1) if abs(a) >= 0.15 else 0.0, "noisy": bool(getattr(self, "_noisy", False))}
        return out

    def _expand_h_ruled_box(self, x0, y0, bw, bh, ww, hh):
        """縦罫線なし・横罫線のみの試算表(上端罫線・見出し下罫線・下端合計罫線)で、TableNet P[0] が見出し行や最下段の手前で切れた場合に同幅の横実線まで上下端を拡張する。"""
        sh, sw = self._hl.shape
        X0, X1 = max(0, 2 * x0), min(sw, 2 * (x0 + bw))
        if X1 - X0 < 2 * self.line_len:
            return x0, y0, bw, bh
        # 既に十分な縦罫線がある場合は通常の _grow に任せる
        Y0, Y1 = max(0, 2 * y0), min(sh, 2 * (y0 + bh))
        if float(self._vl[Y0:Y1, X0:X1].mean(0).max(initial=0.0)) >= 0.55:
            return x0, y0, bw, bh
        h_cov = self._hl[:, X0:X1].mean(1)
        if float(h_cov[Y0:Y1].max(initial=0.0)) < 0.55:
            return x0, y0, bw, bh
        max_reach = max(36, int(0.38 * (Y1 - Y0)))
        ny0_s, ny1_s = Y0, Y1
        # 上方向へ同幅の横実線を探す(例: 見出し行の上端太線)
        top_scan = np.where(h_cov[max(0, Y0 - max_reach):Y0] >= 0.62)[0]
        if len(top_scan):
            ny0_s = max(0, Y0 - max_reach) + int(top_scan[0])
        # 下方向へ同幅の横実線を探す(例: 最下段の下端太線)
        bot_scan = np.where(h_cov[Y1:min(sh, Y1 + max_reach)] >= 0.62)[0]
        if len(bot_scan):
            ny1_s = Y1 + int(bot_scan[-1]) + 1
        ny0 = max(0, ny0_s // 2)
        ny1 = min(hh, (ny1_s + 1) // 2)
        return x0, ny0, bw, max(bh, ny1 - ny0)

    def _snap_unruled_cols(self, xs, x0, y0, bw, bh):
        """縦罫線のない試算表等で、桁区切りカンマ(,000)や単語内部に立った偽の列区切りを除外し、実際の列間空白ガターへ補正する。"""
        if len(xs) <= 2:
            return xs
        sh, sw = self._bin.shape
        X0, Y0, X1, Y1 = max(0, 2 * x0), max(0, 2 * y0), min(sw, 2 * (x0 + bw)), min(sh, 2 * (y0 + bh))
        if X1 - X0 < 24 or Y1 - Y0 < 16:
            return xs
        tb = (self._bin[Y0:Y1, X0:X1] & ~(self._hl[Y0:Y1, X0:X1] | self._vl[Y0:Y1, X0:X1])).astype(np.uint8)
        # 同一単語・カンマ区切り数値内の 1〜4px 隙間を閉じて列塊にする
        tb_cl = cv2.morphologyEx(tb, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8)) > 0
        col_occ = tb_cl.mean(0).astype(np.float32)
        kept = [xs[0]]
        W_s = X1 - X0
        for xv in xs[1:-1]:
            rel = 2 * xv - X0
            if rel <= 4 or rel >= W_s - 4:
                continue
            # 候補周辺 ±10px 以内に空白ガター(占有率 <= 0.04)があればその中央へ吸着、無ければ単語内部の偽ピークなので捨てる
            w_lo, w_hi = max(2, rel - 12), min(W_s - 2, rel + 13)
            win = col_occ[w_lo:w_hi]
            if float(win.min()) > 0.08:
                continue
            emp = np.where(win <= max(0.03, float(win.min()) + 0.015))[0]
            best_rel = w_lo + int(round(float(np.median(emp))))
            nx = int(round((X0 + best_rel) / 2.0))
            if nx - kept[-1] >= 6:
                kept.append(nx)
        if xs[-1] - kept[-1] >= 6:
            kept.append(xs[-1])
        else:
            kept[-1] = xs[-1]
        # 外端の完全空白マージン偽列を統合
        while len(kept) >= 3:
            r_last0 = max(0, 2 * kept[-2] - X0 + 2)
            r_last1 = min(W_s, 2 * kept[-1] - X0 - 2)
            if r_last1 > r_last0 and float(tb_cl[:, r_last0:r_last1].mean()) < 0.004:
                kept.pop(-2)
            else:
                break
        if Y1 - Y0 >= 48:
            extra_x = []
            for idx_k in range(len(kept) - 1):
                ka, kb = kept[idx_k], kept[idx_k + 1]
                if kb - ka < 84:
                    continue
                ra = max(0, 2 * ka - X0 + 14)
                rb = min(W_s, 2 * kb - X0 - 14)
                if rb - ra < 36:
                    continue
                emp_m = col_occ[ra:rb] <= 0.015
                gi = 0
                prev_rel = 2 * ka - X0
                while gi < len(emp_m):
                    if not emp_m[gi]:
                        gi += 1; continue
                    gj = gi + 1
                    while gj < len(emp_m) and emp_m[gj]:
                        gj += 1
                    if gj - gi >= 12:
                        g_mid = ra + (gi + gj) // 2
                        lft_rows = int((tb_cl[:, max(0, prev_rel + 4):max(prev_rel + 5, g_mid - 4)].any(1)).sum())
                        rgt_rows = int((tb_cl[:, min(W_s - 1, g_mid + 4):min(W_s, 2 * kb - X0 - 4)].any(1)).sum())
                        if g_mid - prev_rel >= 36 and lft_rows >= int(0.16 * (Y1 - Y0)) and rgt_rows >= int(0.16 * (Y1 - Y0)):
                            extra_x.append(int(round((X0 + g_mid) / 2.0)))
                            prev_rel = g_mid
                    gi = gj
            if extra_x:
                kept = sorted(set(kept + extra_x))
        return kept if len(kept) >= 3 else xs

    def _dark_banner_vdiv(self, ya, yb, x_2x, xl0, xr1):
        """濃色帯内部の列境界を判定する。True=白抜き区切り線あり(分割)、False=濃色帯内で区切り無し(結合)、None=濃色帯ではない。"""
        if self._dark_int is None or yb <= ya:
            return None
        sh, sw = self._dark_int.shape
        y0, y1 = max(0, ya), min(sh, yb)
        x_l0, x_m, x_r1 = max(0, xl0), min(sw, max(0, x_2x)), min(sw, xr1)
        if y1 <= y0 or x_m <= x_l0 or x_r1 <= x_m:
            return None
        if float(self._dark_int[y0:y1, x_l0:x_m].mean()) < 0.45 or float(self._dark_int[y0:y1, x_m:x_r1].mean()) < 0.45:
            return None
        mx0, mx1 = max(0, x_m - 4), min(sw, x_m + 5)
        if self._dv_band is not None and float(self._dv_band[y0:y1, mx0:mx1].max(1).mean()) >= 0.45:
            return True
        bx0, bx1 = max(0, x_l0 + 2), min(sw, x_r1 - 2)
        if bx1 > bx0 and mx1 - mx0 >= 3:
            bg_d = float(np.median(self._small[y0:y1, bx0:bx1]))
            if bg_d < 115.0:
                strip = self._small[y0:y1, mx0:mx1]
                col_white = (strip >= bg_d + 24.0).mean(0)
                if float(col_white.max()) >= 0.72 and min(float(strip[:, 0].mean()), float(strip[:, -1].mean())) < bg_d + 20.0:
                    return True
        return False

    def _has_faint_rule_or_step(self, axis, coord_2x, p_val, solid_frac, seg0, seg1):
        """淡色グレー罫線や配色境界段差が物理的に存在するかを _small 輝度勾配と TableNet 確率から判定する。"""
        if solid_frac < 0.45 or seg1 <= seg0:
            return False
        sm = self._small
        if axis == 1:
            s0, s1 = max(0, seg0), min(sm.shape[0], seg1)
            b0, b1 = max(0, coord_2x - 6), min(sm.shape[1], coord_2x + 7)
            if s1 <= s0 or b1 <= b0:
                return False
            strip = sm[s0:s1, b0:b1].astype(np.float32)
        else:
            s0, s1 = max(0, seg0), min(sm.shape[1], seg1)
            b0, b1 = max(0, coord_2x - 6), min(sm.shape[0], coord_2x + 7)
            if s1 <= s0 or b1 <= b0:
                return False
            strip = sm[b0:b1, s0:s1].T.astype(np.float32)
        l_seg, w_st = strip.shape
        ctr = min(w_st - 1, max(0, coord_2x - b0))
        in0, in1 = max(0, ctr - 4), min(w_st, ctr + 5)
        b_in = strip[:, in0:in1]
        d_prof = b_in.max(1) - b_in.min(1)
        if solid_frac >= 0.75 and p_val >= 0.68 and float((d_prof >= 1.8).mean()) >= 0.75:
            return True
        if l_seg < 6 or w_st < 5:
            return False
        k0, k1 = max(2, ctr - 3), min(w_st - 2, ctr + 4)
        for k in range(k0, k1):
            prof = strip[:, k]
            if float(np.percentile(prof, 90) - np.percentile(prof, 10)) > 24.0:
                continue
            l_sh = strip[:, k - 2]
            r_sh = strip[:, k + 2]
            dip = np.minimum(l_sh, r_sh) - prof
            if float((dip >= 4.5).mean()) >= 0.80:
                return True
            step = np.abs(l_sh - r_sh)
            if float((step >= 12.0).mean()) >= 0.80 and float((dip >= 2.5).mean()) >= 0.65:
                return True
            if (float((step >= 14.0).mean()) >= 0.85
                    and float(np.percentile(l_sh, 90) - np.percentile(l_sh, 10)) <= 20.0
                    and float(np.percentile(r_sh, 90) - np.percentile(r_sh, 10)) <= 20.0):
                return True
        return False

    def _find(self, g, long_side=None):
        sc = getattr(self, "_scache", None)
        if sc is not None and sc[0] is g and sc[3]: self._scache = None; self._noisy = False; return []
        P, f = self.maps(g, long_side=long_side); k = 2 / f; out = []; self._P = P; pmax = float(P[0].max())
        if pmax < self.th_reg and (not self.lines or not self.comp or pmax < self.comp_sup): self._noisy = False; return []
        if self.lines:
            sm = self._nsm
            b = cv2.adaptiveThreshold(sm, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, self.bin_c)
            if pmax < self.th_reg and cv2.countNonZero(b) < 4 * self.line_len: self._noisy = False; return []
            b01 = (b > 0).astype(np.uint8); nb = cv2.filter2D(b01, cv2.CV_8U, _K3, borderType=cv2.BORDER_CONSTANT); self._noise = float(np.count_nonzero((b01 > 0) & (nb <= 2))) / b01.size
            self._noisy = self.soft and self._noise > self.noise_th; self._bin = (b01 > 0) & (nb >= self.speck)
            self._dark_int = None; self._dv_band = None
            if self._noisy: self._hl, self._vl = self._soft(b); self._bin = (b01 > 0) & (nb >= 4)
            elif self.soft_all: self._hl, self._vl = self._soft(b, frac=self.soft_frac)
            else:
                dark_int, dh_band, dv_band = _dark_band_lines(self._small, P[0], self.line_len)
                self._dark_int = dark_int; self._dv_band = dv_band
                bf_ = (b > 0).astype(np.float32)
                b_clean = np.where(cv2.blur(bf_, (9, 9)) >= 0.65, 0, b).astype(np.uint8)
                if dark_int is not None:
                    b_clean[dark_int] = 0
                if self.bridge:
                    bv = cv2.morphologyEx(b_clean, cv2.MORPH_CLOSE, np.ones((self.bridge, 1), np.uint8))
                    bh_ = cv2.morphologyEx(b_clean, cv2.MORPH_CLOSE, np.ones((1, self.bridge), np.uint8))
                    self._vl = cv2.morphologyEx(bv, cv2.MORPH_OPEN, np.ones((self.line_len, 1), np.uint8)) > 0
                    self._hl = cv2.morphologyEx(bh_, cv2.MORPH_OPEN, np.ones((1, self.line_len), np.uint8)) > 0
                else:
                    self._vl = cv2.morphologyEx(b_clean, cv2.MORPH_OPEN, np.ones((self.line_len, 1), np.uint8)) > 0
                    self._hl = cv2.morphologyEx(b_clean, cv2.MORPH_OPEN, np.ones((1, self.line_len), np.uint8)) > 0
                if dh_band is not None:
                    self._hl |= dh_band
                    self._vl |= dv_band
                self._hl, self._vl = _subtle_and_dashed_lines(self._small, self._hl, self._vl, P[0], self.line_len)

            # ページ全面を覆う均一な方眼紙グリッド(周期が一定かつ P[0] 平均が低い)は表としない
            if pmax < 0.72 and float((P[0] > 0.5).mean()) < 0.05:
                h_ys = np.where(self._hl.mean(1) >= 0.55)[0]
                v_xs = np.where(self._vl.mean(0) >= 0.55)[0]
                if len(h_ys) >= 18 and len(v_xs) >= 14:
                    self._noisy = False; return []

        if pmax >= self.th_reg:
            reg = cv2.morphologyEx((P[0] > self.th_reg).astype(np.uint8), cv2.MORPH_CLOSE, _K3); n, lab, st, _ = cv2.connectedComponentsWithStats(reg, connectivity=8); hh, ww = P.shape[1:]
        else:
            n, lab, st, hh, ww = 0, None, None, P.shape[1], P.shape[2]
        psub = self._small[::4, ::4].ravel()
        boxes = []; self._paper = float(np.searchsorted(np.cumsum(np.bincount(psub, minlength=256)), 0.90 * psub.size, side="right"))
        for i in range(1, n):
            x0, y0, bw, bh, area = st[i]
            if area < self.min_area or bw < 8 or bh < 6: continue
            if P[0][lab == i].mean() < self.min_mean: continue
            if self.lines and self.grow:
                x0, y0, bw, bh = self._grow(x0, y0, bw, bh, ww, hh)
            sub_b = self._split(x0, y0, bw, bh) if self.lines and self.split else [(x0, y0, bw, bh)]
            if self.lines and self.grow:
                sub_b = [self._expand_h_ruled_box(bx0, by0, bbw, bbh, ww, hh) for bx0, by0, bbw, bbh in sub_b]
            boxes += sub_b
        cb = self._comps(P) if self.lines and self.comp else []
        if cb:
            cv_ = lambda b: sum(max(0, min(b[0] + b[2], c[0] + c[2]) - max(b[0], c[0])) * max(0, min(b[1] + b[3], c[1] + c[3]) - max(b[1], c[1])) for c in cb) / max(b[2] * b[3], 1); boxes = [b for b in boxes if cv_(b) < self.comp_cov]
        VL, HL = (self._vl, self._hl) if self.lines else (None, None)
        for x0, y0, bw, bh, cid in [tuple(b) + (0,) for b in boxes] + cb:
            if cid: self._vl, self._hl = VL & (self._lab == cid), HL & (self._lab == cid)
            elif self.lines: self._vl, self._hl = VL, HL
            if bw < 8 or bh < 6: continue
            if self.photo_dark:
                S_ = self._small; Hs, Ws = S_.shape; Xa, Ya, Xb, Yb = 2 * x0, 2 * y0, min(2 * (x0 + bw), Ws), min(2 * (y0 + bh), Hs); r_ = 12; q_ = lambda a: float(np.quantile(a, 0.75)) if a.size >= 40 else None
                pairs = [(q_(S_[max(Ya - r_, 0):max(Ya - 2, 0), Xa:Xb]), q_(S_[Ya + 3:Ya + 3 + r_, Xa:Xb])), (q_(S_[Yb + 2:Yb + r_, Xa:Xb]), q_(S_[max(Yb - 3 - r_, 0):max(Yb - 3, 0), Xa:Xb])), (q_(S_[Ya:Yb, max(Xa - r_, 0):max(Xa - 2, 0)]), q_(S_[Ya:Yb, Xa + 3:Xa + 3 + r_])), (q_(S_[Ya:Yb, Xb + 2:Xb + r_]), q_(S_[Ya:Yb, max(Xb - 3 - r_, 0):max(Xb - 3, 0)]))]
                pairs = [(o, n_) for o, n_ in pairs if o is not None and n_ is not None]; dark = sum(n_ < o - self.photo_dark for o, n_ in pairs)
                if (len(pairs) >= 3 and dark >= 3) or (len(pairs) < 3 and pairs and dark == len(pairs)) or float(np.median(S_[Ya:Yb, Xa:Xb])) < self.dark_abs: continue
            m = 3; X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x0 + bw + m, ww), min(y0 + bh + m, hh)
            rp = P[1, Y0:Y1, x0:x0 + bw].mean(1) if self.q is None else np.quantile(P[1, Y0:Y1, x0:x0 + bw], self.q, axis=1); cp = P[2, y0:y0 + bh, X0:X1].mean(0) if self.q is None else np.quantile(P[2, y0:y0 + bh, X0:X1], self.q, axis=0); ys = [Y0 + v for v in _peaks(rp, self.th_sep, 3)]; xs = [X0 + v for v in _peaks(cp, self.th_sep, 3)]
            self._ruled = {}; self._force = bool(cid) and self.comp_force
            if self.lines: xs = self._by_lines(xs, x0, y0, bw, bh, 1); ys = self._by_lines(ys, x0, y0, bw, bh, 0)
            eg = self.comp_edge if cid else 4
            er = self.noisy_edge if cid and self._noisy else 4
            if not ys or ys[0] - y0 > er: ys = [y0] + ys
            if y0 + bh - 1 - ys[-1] > er: ys = ys + [y0 + bh - 1]
            # 濃色ヘッダ上端や外枠二重線で生じる <=6 map-px (<=12px) の極薄空ストリップを上下・左右とも吸収
            if len(ys) >= 3 and (ys[1] - ys[0]) <= 6:
                ys = [ys[0]] + ys[2:]
            if len(ys) >= 3 and (ys[-1] - ys[-2]) <= 6:
                ys = ys[:-2] + [ys[-1]]
            if not xs or xs[0] - x0 > eg: xs = [x0] + xs
            if x0 + bw - 1 - xs[-1] > eg: xs = xs + [x0 + bw - 1]
            if cid and float(getattr(self, "_dual_ratio", 1.0)) > 1.1:
                if len(xs) >= 3 and (xs[1] - xs[0]) <= 6:
                    xs = [xs[0]] + xs[2:]
                if len(xs) >= 3 and (xs[-1] - xs[-2]) <= 6:
                    xs = xs[:-2] + [xs[-1]]
            if not cid and self.lines and not self._ruled.get(1):
                xs = self._snap_unruled_cols(xs, x0, y0, bw, bh)
            self._P = P
            if self.lines and self.partial and len(ys) >= 2 and len(xs) >= 2 and (not self._noisy or self.part_noisy < 1):
                if self.partial in (True, 'c'): xs = self._partial(xs, ys, x0, y0, bw, bh, 1)
                if self.partial in (True, 'r') or (cid and self.comp_prow): ys = self._partial(xs, ys, x0, y0, bw, bh, 0)
            if len(ys) < 2 or len(xs) < 2 or (len(ys) - 1) * (len(xs) - 1) < 2: continue
            tmc = self.th_merge_ruled if self.lines and self._ruled.get(1) else self.th_merge; tmr = self.th_merge_ruled if self.lines and self._ruled.get(0) else self.th_merge
            if cid and self.th_merge_comp is not None: tmc = tmr = self.th_merge_comp
            if not cid and self.lines and self.comp:
                p0_mean = float(P[0, y0:y0 + bh, x0:x0 + bw].mean())
                p0_q75 = float(np.quantile(P[0, y0:y0 + bh, x0:x0 + bw], 0.75))
                h_sub_p = self._hl[2 * y0:min(self._hl.shape[0], 2 * (y0 + bh)), 2 * x0:min(self._hl.shape[1], 2 * (x0 + bw))].mean(1)
                has_3h = int((np.diff(np.r_[0, (h_sub_p >= 0.50).astype(np.int8)]) == 1).sum()) >= 3
                if len(xs) - 1 < self.model_cols or (p0_mean < self.model_reg and not (has_3h and p0_q75 >= self.model_reg and p0_mean >= 0.58)):
                    continue
            if not cid and self.lines and self.comp and self.unruled_chk and self._is_unruled_fp(x0, y0, bw, bh, xs, ys): continue
            nr, nc = len(ys) - 1, len(xs) - 1; par = list(range(nr * nc))
            def fd(a):
                while par[a] != a: par[a] = par[par[a]]; a = par[a]
                return a
            # 実線格子(cid > 0)では、列・行全体には実線があるのに当該セル区間だけ物理罫線と二値インクが完全に欠落している多段結合セルを復元
            y_all0, y_all1 = 2 * ys[0], min(self._vl.shape[0], 2 * ys[-1])
            x_all0, x_all1 = 2 * xs[0], min(self._hl.shape[1], 2 * xs[-1])
            for r in range(nr):
                a0, a1 = ys[r], ys[r + 1]; s0 = int(a0 + 0.25 * (a1 - a0)); s1 = max(int(a1 - 0.25 * (a1 - a0)), s0 + 1)
                for c in range(nc - 1):
                    x = xs[c + 1]
                    db_state = self._dark_banner_vdiv(2 * s0, 2 * s1, 2 * x, 2 * xs[c], 2 * xs[c + 2])
                    if db_state is False:
                        has_body_v = bool(cid) or (self.lines and y_all1 > y_all0 and float(self._vl[y_all0:y_all1, max(2 * x - 3, 0):2 * x + 4].max(1).mean()) >= 0.18)
                        if has_body_v:
                            par[fd(r * nc + c)] = fd(r * nc + c + 1); continue
                    if db_state is True:
                        continue
                    if self.lines and self._vl[2 * s0:2 * s1, max(2 * x - 3, 0):2 * x + 4].max(1).mean() >= 0.5: continue
                    p2 = float(P[2, s0:s1, max(x - 1, 0):x + 2].max(1).mean())
                    if cid and self.lines and y_all1 > y_all0:
                        col_solid = float(self._vl[y_all0:y_all1, max(2 * x - 3, 0):2 * x + 4].max(1).mean())
                        if col_solid >= 0.45:
                            if self._has_faint_rule_or_step(1, 2 * x, p2, col_solid, 2 * s0, 2 * s1):
                                continue
                            col_bin = float(self._bin[y_all0:y_all1, max(2 * x - 2, 0):2 * x + 3].max(1).mean())
                            seg_ink = float(self._bin[2 * s0:2 * s1, max(2 * x - 2, 0):2 * x + 3].max(1).mean()) if 2 * s1 > 2 * s0 else 1.0
                            if col_bin >= 0.42 and seg_ink <= 0.08:
                                par[fd(r * nc + c)] = fd(r * nc + c + 1); continue
                    if p2 < tmc: par[fd(r * nc + c)] = fd(r * nc + c + 1)
            for c in range(nc):
                b0, b1 = xs[c], xs[c + 1]; s0 = int(b0 + 0.25 * (b1 - b0)); s1 = max(int(b1 - 0.25 * (b1 - b0)), s0 + 1)
                for r in range(nr - 1):
                    y = ys[r + 1]
                    if self.lines and self._hl[max(2 * y - 3, 0):2 * y + 4, 2 * s0:2 * s1].max(0).mean() >= 0.5: continue
                    p1 = float(P[1, max(y - 1, 0):y + 2, s0:s1].max(0).mean())
                    if cid and self.lines and x_all1 > x_all0:
                        row_solid = float(self._hl[max(2 * y - 3, 0):2 * y + 4, x_all0:x_all1].max(0).mean())
                        if row_solid >= 0.45:
                            if self._has_faint_rule_or_step(0, 2 * y, p1, row_solid, 2 * s0, 2 * s1):
                                continue
                            row_bin = float(self._bin[max(2 * y - 2, 0):2 * y + 3, x_all0:x_all1].max(0).mean())
                            seg_ink = float(self._bin[max(2 * y - 2, 0):2 * y + 3, 2 * s0:2 * s1].max(0).mean()) if 2 * s1 > 2 * s0 else 1.0
                            if row_bin >= 0.42 and seg_ink <= 0.08:
                                par[fd(r * nc + c)] = fd((r + 1) * nc + c); continue
                    if p1 < tmr: par[fd(r * nc + c)] = fd((r + 1) * nc + c)
            grp = {}
            for r in range(nr):
                for c in range(nc): grp.setdefault(fd(r * nc + c), []).append((r, c))
            cells = []
            for v in grp.values():
                r0 = min(a for a, _ in v); r1 = max(a for a, _ in v) + 1; c0 = min(b for _, b in v); c1 = max(b for _, b in v) + 1; cells.append([r0, c0, r1, c1, xs[c0] * k, ys[r0] * k, xs[c1] * k, ys[r1] * k])
            out.append({"box": [x0 * k, y0 * k, (x0 + bw) * k, (y0 + bh) * k], "rows": [v * k for v in ys], "cols": [v * k for v in xs], "cells": sorted(cells), "n_rows": nr, "n_cols": nc, "ruled": bool(cid), "reg": float(P[0, y0:y0 + bh, x0:x0 + bw].mean())})
        if self.lines: self._vl, self._hl = VL, HL
        return out

    def _is_unruled_fp(self, x0, y0, bw, bh, xs, ys):
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, min(2 * (x0 + bw), self._bin.shape[1]), min(2 * (y0 + bh), self._bin.shape[0])
        hl_sub, vl_sub = self._hl[Y0:Y1, X0:X1], self._vl[Y0:Y1, X0:X1]
        vsep = sum(1 for x in xs[1:-1] if 0 <= 2 * x - X0 < vl_sub.shape[1] and vl_sub[:, max(0, 2 * x - X0 - 4):2 * x - X0 + 5].max(1).mean() >= 0.25)
        vmax = float(vl_sub.mean(0).max()) if vl_sub.size else 0.0
        h_prof = hl_sub.mean(1) if hl_sub.size else np.zeros(1, np.float32)
        hmax = float(h_prof.max())
        h_runs = int((np.diff(np.r_[0, (h_prof >= 0.45).astype(np.int8)]) == 1).sum())
        # 3本以上の明確な横実線を持つ横罫線表(縦罫線なし試算表)は偽陽性扱いしない
        if h_runs >= 3 and hmax >= 0.55 and len(ys) >= 4:
            return False
        if not (vsep == 0 and (vmax < 0.50 or hmax < 0.20)): return False
        if len(ys) < 3: return True
        # 横罫線も縦罫線も無い2段組の散文テキスト(両列とも表幅の34%以上の均等な散文幅)は表としない
        if len(xs) == 3 and hmax < 0.20 and vmax < 0.20:
            w_tot = max(1, xs[-1] - xs[0])
            if (xs[1] - xs[0]) >= 0.34 * w_tot and (xs[2] - xs[1]) >= 0.34 * w_tot:
                return True
        tb = self._bin[Y0:Y1, X0:X1] & ~(hl_sub | vl_sub)
        tink = float(tb.mean()) if tb.size else 0.0
        col_prof = tb.mean(0).astype(np.float32) if tb.size else np.zeros(1, np.float32)
        if not self._noisy:
            if tink > 0.22 and hmax < 0.20: return True
            if hmax < 0.20 and float((col_prof < 0.02).mean()) < 0.06: return True
        if tink < 0.25:
            sm_col = np.convolve(col_prof, np.ones(3, np.float32) / 3.0, mode="same")
            gut = [float(sm_col[max(0, 2 * x - X0 - 3):min(tb.shape[1], 2 * x - X0 + 4)].min(initial=1.0)) / max(tink, 1e-4) for x in xs[1:-1] if 0 <= 2 * x - X0 < tb.shape[1]]
            if gut and float(np.mean(gut)) > 0.20: return True
        return False

    def _soft(self, b, frac=0.7, loc=0.6):
        L = self.line_len; b = (b > 0).astype(np.float32); out = []
        for ax in (0, 1):
            ks = (L, 1) if ax == 0 else (1, L); fr = cv2.blur(b, ks); core = fr >= frac
            if self.side < 1:
                sd = [sum(np.roll(fr, d * k_, 0 if ax == 0 else 1) for k_ in (2, 3, 4)) / 3 for d in (-1, 1)]; core &= (sd[0] < self.side) & (sd[1] < self.side)
            core = core.astype(np.uint8); ext = cv2.dilate(core, np.ones(ks[::-1], np.uint8)); near = cv2.blur(b, (5, 1) if ax == 0 else (1, 5)) >= loc
            thick = cv2.blur(b, (1, 7) if ax == 0 else (7, 1)) >= 0.7
            m = ((ext > 0) & near & ~thick).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 3) if ax == 0 else (3, 1), np.uint8))
            out.append(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, L) if ax == 0 else (L, 1), np.uint8)) > 0)
        return out[0], out[1]

    def _partial(self, xs, ys, x0, y0, bw, bh, axis):
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, 2 * (x0 + bw), 2 * (y0 + bh); sub = self._vl[Y0:Y1, X0:X1] if axis == 1 else self._hl[Y0:Y1, X0:X1].T
        ps, qs = (list(xs), ys) if axis == 1 else (list(ys), xs); a0, b0 = (x0, y0) if axis == 1 else (y0, x0); n = sub.shape[1]
        if sub.shape[0] < self.line_len or n < 8: return ps
        cnt = sub.sum(0); anc = np.array([2 * (q - b0) for q in qs], np.float32); add = []; i = 0; tol = min(self.part_tol, 0.3 * float(np.diff(np.sort(anc)).min())) if len(anc) > 1 else self.part_tol
        if self._noisy: tol = min(tol, self.noisy_tol)
        while i < n:
            if cnt[i] < self.line_len: i += 1; continue
            j = i
            while j + 1 < n and cnt[j + 1] >= self.line_len: j += 1
            pm = (i + j) / 4 + a0
            if all(abs(pm - p) > 3 for p in ps + add) and a0 + 3 < pm < a0 + n / 2 - 3:
                band = sub[:, max(i - 1, 0):j + 2].max(1).astype(np.uint8); band = cv2.morphologyEx(band.reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)).ravel(); t = 0; m = len(band)
                while t < m:
                    if not band[t]: t += 1; continue
                    u = t
                    while u + 1 < m and band[u + 1]: u += 1
                    if u - t + 1 >= self.line_len and np.abs(anc - t).min() <= tol and np.abs(anc - u).min() <= tol:
                        q = int(round(pm)); sc = 1.0
                        if self._noisy: m_ = self._P[2, b0 + t // 2:b0 + u // 2 + 1, max(q - 1, 0):q + 2] if axis == 1 else self._P[1, max(q - 1, 0):q + 2, b0 + t // 2:b0 + u // 2 + 1]; sc = float(m_.max(1 if axis == 1 else 0).mean()) if m_.size else 0.0
                        if not self._noisy or sc >= self.part_noisy: add.append(q); break
                    t = u + 1
            i = j + 1
        return sorted(ps + add)

    def _comps(self, P):
        if int(np.count_nonzero(self._hl)) < 2 * self.line_len or int(np.count_nonzero(self._vl)) < 2 * self.line_len:
            self._lab = None; return []
        LM = cv2.dilate((self._hl | self._vl).astype(np.uint8), _K3); n, lab, st_raw, _ = cv2.connectedComponentsWithStats(LM, connectivity=8); hh, ww = P.shape[1:]
        st_list = list(st_raw)
        k_c = 1
        while k_c < len(st_list):
            xc, yc, wc, hc = [int(v) for v in st_list[k_c][:4]]
            if wc >= 2 * self.line_len and hc >= 4 * self.line_len:
                mx0, my0 = xc // 2, yc // 2
                mx1, my1 = min((xc + wc + 1) // 2, ww), min((yc + hc + 1) // 2, hh)
                bh_m = my1 - my0
                if bh_m >= 28 and mx1 > mx0:
                    p0_rmax = P[0, my0:my1, mx0:mx1].max(1)
                    low = p0_rmax < 0.25
                    best_cut = None
                    ii = 0
                    while ii < bh_m:
                        if not low[ii]: ii += 1; continue
                        jj = ii
                        while jj + 1 < bh_m and low[jj + 1]: jj += 1
                        if ii >= 12 and bh_m - (jj + 1) >= 12 and (jj - ii + 1) >= 4:
                            if best_cut is None or (jj - ii) > (best_cut[1] - best_cut[0]):
                                best_cut = (ii, jj + 1)
                        ii = jj + 1
                    if best_cut is not None:
                        ca, cb_ = best_cut
                        cy_top = 2 * (my0 + ca)
                        cy_bot = min(lab.shape[0], 2 * (my0 + cb_))
                        sub_mid = lab[cy_top:cy_bot, xc:xc + wc]
                        sub_mid[sub_mid == k_c] = 0
                        new_id = len(st_list)
                        sub_bot = lab[cy_bot:yc + hc, xc:xc + wc]
                        bot_m = sub_bot == k_c
                        if bot_m.any():
                            sub_bot[bot_m] = new_id
                            ys_b, xs_b = np.nonzero(bot_m)
                            bx0, by0 = xc + int(xs_b.min()), cy_bot + int(ys_b.min())
                            bx1, by1 = xc + int(xs_b.max()) + 1, cy_bot + int(ys_b.max()) + 1
                            st_list.append(np.array([bx0, by0, bx1 - bx0, by1 - by0, int(bot_m.sum())], dtype=np.int32))
                        sub_top = lab[yc:cy_top, xc:xc + wc]
                        top_m = sub_top == k_c
                        if top_m.any():
                            ys_t, xs_t = np.nonzero(top_m)
                            tx0, ty0 = xc + int(xs_t.min()), yc + int(ys_t.min())
                            tx1, ty1 = xc + int(xs_t.max()) + 1, yc + int(ys_t.max()) + 1
                            st_list[k_c] = np.array([tx0, ty0, tx1 - tx0, ty1 - ty0, int(top_m.sum())], dtype=np.int32)
                            continue
            k_c += 1
        n = len(st_list); st = np.array(st_list, dtype=np.int32); self._lab = lab; out = []
        runs = lambda v: int((np.diff(np.r_[0, v.astype(np.int8)]) == 1).sum()); dead = set()
        def merge(a_, b_):
            xa, ya, wa, ha = st[a_][:4]; xb, yb, wb, hb = st[b_][:4]
            sub_l = lab[yb:yb + hb, xb:xb + wb]; sub_l[sub_l == b_] = a_
            x0_, y0_ = min(xa, xb), min(ya, yb); st[a_][:4] = (x0_, y0_, max(xa + wa, xb + wb) - x0_, max(ya + ha, yb + hb) - y0_); dead.add(b_)
        if self.join_gap:
            sh_l = lab.shape[0]
            al_eff = max(self.join_al, int(round(self.join_al * sh_l / 720.0)))
            gap_eff = max(self.join_gap, int(round(self.join_gap * sh_l / 720.0)))
            cs = sorted((i for i in range(1, n) if st[i][2] >= 2 * self.line_len and st[i][3] >= 8), key=lambda i: st[i][1]); done = False
            while not done:
                done = True
                for a_ in cs:
                    for b_ in cs:
                        if a_ == b_ or a_ in dead or b_ in dead: continue
                        xa, ya, wa, ha = st[a_][:4]; xb, yb, wb, hb = st[b_][:4]; gap = yb - (ya + ha)
                        if not (-6 <= gap <= gap_eff and abs(xa - xb) <= al_eff and abs(xa + wa - xb - wb) <= al_eff): continue
                        is_band_hdr = (float(getattr(self, "_dual_ratio", 1.0)) > 1.1) and (min(ha, hb) <= max(44, sh_l // 16)) and (gap <= max(10, sh_l // 90))
                        if not is_band_hdr and gap > 3 and self.join_closed and self._hl[max(ya + ha - 5, 0):ya + ha, xa:xa + wa].max(0).mean() >= 0.7 and self._hl[yb:yb + 5, xb:xb + wb].max(0).mean() >= 0.7: continue
                        if gap > 2 and not is_band_hdr and P[0, (ya + ha) // 2:max(yb // 2, (ya + ha) // 2 + 1), max(xa, xb) // 2:min(xa + wa, xb + wb) // 2].mean() < self.join_reg: continue
                        merge(a_, b_); done = False
        # 2解像度ワイド表で外枠または表本体に85%以上内包される内部罫線コンポーネントを同一 cid に統合し、self._lab マスク欠落を防ぐ
        big_cs = [i for i in range(1, n) if i not in dead and st[i][2] >= 2 * self.line_len and st[i][3] >= self.line_len] if float(getattr(self, "_dual_ratio", 1.0)) > 1.1 else []
        for a_ in big_cs:
            if a_ in dead:
                continue
            xa, ya, wa, ha = st[a_][:4]
            for b_ in range(1, n):
                if b_ == a_ or b_ in dead:
                    continue
                xb, yb, wb, hb = st[b_][:4]
                if wb * hb > wa * ha:
                    continue
                iw = max(0, min(xa + wa + 4, xb + wb) - max(xa - 4, xb))
                ih = max(0, min(ya + ha + 4, yb + hb) - max(ya - 4, yb))
                if iw * ih >= 0.85 * max(1, wb * hb):
                    merge(a_, b_)
        if self.join_gap and self.join_h:
            cs = sorted((i for i in range(1, n) if i not in dead and st[i][3] >= 3 * self.line_len and st[i][2] >= 8), key=lambda i: st[i][0]); done = False
            while not done:
                done = True
                for a_ in cs:
                    for b_ in cs:
                        if a_ == b_ or a_ in dead or b_ in dead: continue
                        xa, ya, wa, ha = st[a_][:4]; xb, yb, wb, hb = st[b_][:4]; gap = xb - (xa + wa)
                        if xb < xa or gap > self.join_gap or abs(ya - yb) > self.join_al or abs(ya + ha - yb - hb) > self.join_al: continue
                        # A3見開き並列2表など、両側が閉じた縦枠を持つ場合は p1g にかかわらず別表として保護
                        if gap > 3 and self.join_closed and self._vl[ya:ya + ha, max(xa + wa - 5, 0):xa + wa].max(1).mean() >= 0.7 and self._vl[yb:yb + hb, xb:xb + 5].max(1).mean() >= 0.7:
                            continue
                        if gap >= 0:
                            gx0, gx1 = (xa + wa) // 2, max(xb // 2, (xa + wa) // 2 + 1)
                            gy0, gy1 = max(ya, yb) // 2, max(min(ya + ha, yb + hb) // 2, max(ya, yb) // 2 + 1)
                            p1g = float(P[1, gy0:gy1, gx0:gx1].mean())
                            if p1g < 0.18 and gap > 2 and P[0, gy0:gy1, gx0:gx1].mean() < self.join_reg:
                                continue
                        merge(a_, b_); done = False
        for i in range(1, n):
            if i in dead: continue
            x, y, w, h, area = st[i]
            if w < 2 * self.line_len or h < self.line_len: continue
            m = lab[y:y + h, x:x + w] == i; nh = runs((self._hl[y:y + h, x:x + w] & m).sum(1) >= self.comp_span * w); nv = runs((self._vl[y:y + h, x:x + w] & m).sum(0) >= self.comp_span * h)
            if nh < 2 or nv < 2 or nh + nv < 5: continue
            x0, y0 = x // 2, y // 2; x1, y1 = min((x + w + 1) // 2, ww), min((y + h + 1) // 2, hh)
            if P[0, y0:y1, x0:x1].mean() < self.comp_sup: continue
            out.append((x0, y0, x1 - x0, y1 - y0, i))
        return out

    def _split(self, x0, y0, bw, bh, depth=0):
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, min(2 * (x0 + bw), self._bin.shape[1]), min(2 * (y0 + bh), self._bin.shape[0]); ink = self._bin[Y0:Y1, X0:X1]
        if depth >= 6 or ink.shape[0] < 12 or ink.shape[1] < 12: return [(x0, y0, bw, bh)] if depth == 0 else [self._trim(x0, y0, bw, bh)]
        best = None
        for axis in (1, 0):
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
        X0, Y0 = 2 * x0, 2 * y0; ink = self._bin[Y0:2 * (y0 + bh), X0:2 * (x0 + bw)]; c = np.where(ink.sum(0) > 2)[0]; r = np.where(ink.sum(1) > 2)[0]
        if len(c) < 2 or len(r) < 2: return (x0, y0, bw, bh)
        nx0, ny0 = x0 + int(c[0]) // 2, y0 + int(r[0]) // 2; return (nx0, ny0, x0 + (int(c[-1]) + 1) // 2 - nx0, y0 + (int(r[-1]) + 1) // 2 - ny0)

    def _grow(self, x0, y0, bw, bh, ww, hh):
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, 2 * (x0 + bw), 2 * (y0 + bh); out = [x0, y0, x0 + bw, y0 + bh]
        for lm, ax in ((self._hl, 0), (self._vl, 1)):
            band = lm[Y0:Y1] if ax == 0 else lm[:, X0:X1]; cnt = band.sum(0 if ax == 0 else 1).astype(np.float32); a, b = (X0, X1) if ax == 0 else (Y0, Y1)
            if b - a < 8: continue
            ref = float(np.median(cnt[a:b]))
            if ref < 2: continue
            lo, hi = a, b
            while hi < len(cnt) and cnt[hi] >= self.grow_r * ref: hi += 1
            while lo > 0 and cnt[lo - 1] >= self.grow_r * ref: lo -= 1
            if ax == 0: out[0], out[2] = min(out[0], lo // 2), max(out[2], min((hi + 1) // 2, ww))
            else: out[1], out[3] = min(out[1], lo // 2), max(out[3], min((hi + 1) // 2, hh))
        return out[0], out[1], out[2] - out[0], out[3] - out[1]

    def _by_lines(self, ps, x0, y0, bw, bh, axis):
        X0, Y0, X1, Y1 = 2 * x0, 2 * y0, 2 * (x0 + bw), 2 * (y0 + bh)
        if axis == 1:
            sub_m = self._vl[Y0:Y1, X0:X1]
            raw = sub_m.mean(0)
            cov = (sub_m | np.pad(sub_m[:, 1:], ((0, 0), (0, 1))) | np.pad(sub_m[:, :-1], ((0, 0), (1, 0)))).mean(0) if sub_m.shape[1] >= 3 else raw
        else:
            sub_m = self._hl[Y0:Y1, X0:X1]
            raw = sub_m.mean(1)
            cov = (sub_m | np.pad(sub_m[1:, :], ((0, 1), (0, 0))) | np.pad(sub_m[:-1, :], ((1, 0), (0, 0)))).mean(1) if sub_m.shape[0] >= 3 else raw
        n = len(cov)
        if n < 8: return ps
        on = cov >= self.line_cov; ln = []; i = 0
        while i < n:
            if on[i]:
                j = i
                while j + 1 < n and on[j + 1]: j += 1
                w_sl = raw[i:j + 1]
                w_sum = float(w_sl.sum())
                c_idx = float((np.arange(i, j + 1, dtype=np.float32) * w_sl).sum() / w_sum) if w_sum > 0 else (i + j) / 2.0
                ln.append(c_idx / 2.0 + (x0 if axis == 1 else y0)); i = j + 1
            else: i += 1
        a0 = x0 if axis == 1 else y0; a1 = a0 + (bw if axis == 1 else bh); inner = [v for v in ln if a0 + 4 < v < a1 - 4]
        pin = [p for p in ps if a0 + 4 < p < a1 - 4]
        if not getattr(self, "_force", False) and (len(inner) < self.min_lines or len(inner) < self.agree * len(pin)): return ps
        self._ruled[axis] = True
        dr = float(getattr(self, "_dual_ratio", 1.0))
        snap_tol = max(3, int(round(4.0 * dr))) if dr > 1.1 else 3
        near = lambda p: float(cov[max(2 * (p - a0) - 6, 0):2 * (p - a0) + 7].max(initial=0))
        P_ = self._P; full = lambda p: float((P_[2, y0:y0 + bh, max(p - 1, 0):p + 2].max(1) if axis == 1 else P_[1, max(p - 1, 0):p + 2, x0:x0 + bw].max(0)).mean())
        keep = []
        for p in ps:
            close_v = [v for v in ln if abs(p - v) <= snap_tol]
            if close_v:
                v_best = min(close_v, key=lambda v: abs(p - v))
                sv = int(round(v_best)) if (a0 + 4 < v_best < a1 - 4) else p
                if all(abs(q - sv) > 3 for q in keep):
                    keep.append(sv)
            elif not (a0 + 4 < p < a1 - 4) or near(p) >= self.keep_cov or (axis == 0 and full(p) >= self.keep_sc):
                if all(abs(q - p) > 3 for q in keep):
                    keep.append(p)
        if self.add_lines:
            for v in inner:
                rv = int(round(v))
                if all(abs(p - v) > snap_tol for p in keep):
                    keep.append(rv)
        return sorted(keep)

    def oriented(self, bgr, side=False, up=False, long_side=None):
        k = (1 if side else 0) + (2 if up else 0); g = np.ascontiguousarray(np.rot90(bgr, k)) if k else bgr; return self(g, long_side=long_side), g


def _rot(pts, k, W, H):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k % 4): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def _long_runs_1d(arr_bool, min_len):
    n = len(arr_bool)
    if n < min_len:
        return np.zeros(n, bool)
    pad = np.empty(n + 2, np.int8)
    pad[0] = 0; pad[1:-1] = arr_bool; pad[-1] = 0
    d = np.diff(pad)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    keep = (ends - starts) >= min_len
    if not keep.any():
        return np.zeros(n, bool)
    m = np.zeros(n, bool)
    for s, e in zip(starts[keep], ends[keep]):
        m[s:e] = True
    return m


def _erase_border_lines(sub, ink, bg_val):
    """セル外周の罫線を、文字画と直交交差する画素を保護しながら背景色で消す。
    高DPI太字での誤消去を防ぐため常に連続ラン長(_long_runs_1d)を要求し、空白ガターで文字と分離された端縦線も確実に除去する。"""
    h, w = sub.shape
    ink0 = ink
    hb = min(h, max(5, int(round(0.22 * h))))
    min_run_h = max(10, int(0.42 * w))
    g_lo = max(2, int(round(0.055 * h)))
    g_hi = max(g_lo + 2, int(round(0.14 * h)))
    h_erase = np.zeros((h, w), bool)
    for y in list(range(0, hb)) + list(range(max(hb, h - hb), h)):
        row = ink0[y]
        if not row.any():
            continue
        cand = _long_runs_1d(row, min_run_h)
        if not cand.any():
            continue
        guard = ink0[min(h, y + g_lo):min(h, y + g_hi), :].any(0) if y < hb else ink0[max(0, y - g_hi + 1):max(0, y - g_lo + 1), :].any(0)
        h_erase[y] = cand & ~guard

    wb = min(w, max(5, int(round(0.20 * w))))
    min_run_v = max(8, int(0.50 * h))
    v_erase = np.zeros((h, w), bool)
    for x in list(range(0, wb)) + list(range(max(wb, w - wb), w)):
        col = ink0[:, x]
        if not col.any():
            continue
        cand = _long_runs_1d(col, min_run_v)
        if not cand.any():
            continue
        if x < wb:
            # 1〜2px 隣が空白ガター(文字から分離された縦罫線)なら文字ガードを発火させない
            adj_empty = (x + 2 < w) and (float(ink0[:, x + 1:min(w, x + 3)].mean()) < 0.08)
            guard = np.zeros(h, bool) if adj_empty else ink0[:, min(w, x + 2):min(w, x + 5)].any(1)
        else:
            adj_empty = (x >= 2) and (float(ink0[:, max(0, x - 2):x].mean()) < 0.08)
            guard = np.zeros(h, bool) if adj_empty else ink0[:, max(0, x - 4):max(0, x - 1)].any(1)
        v_erase[:, x] = cand & ~guard

    erase = h_erase | v_erase
    work = sub.copy()
    ink_out = ink.copy()
    if erase.any():
        work[erase] = bg_val
        ink_out[erase] = False
    return work, ink_out


def _prep_stamp_maps(bgr):
    if bgr is None or bgr.ndim != 3:
        return None
    b, g, r = cv2.split(bgr)
    sat = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return sat, lum


def _is_stamp_only_cell(img_or_gray, x0, y0, x1, y1, sat_lum=None):
    """承認印欄など、無彩色の黒文字がほぼ無く有彩色印影(朱/青/紫)のみが押された空欄セルか判定する。"""
    if sat_lum is not None:
        sat_full, lum_full = sat_lum
        H, W = sat_full.shape
    else:
        if img_or_gray is None or img_or_gray.ndim != 3:
            return False
        H, W = img_or_gray.shape[:2]
    pad_in = max(7, int(round(0.09 * min(max(1.0, x1 - x0), max(1.0, y1 - y0)))))
    ix0 = min(W, max(0, int(round(x0)) + pad_in))
    iy0 = min(H, max(0, int(round(y0)) + pad_in))
    ix1 = max(ix0, min(W, int(round(x1)) - pad_in))
    iy1 = max(iy0, min(H, int(round(y1)) - pad_in))
    if ix1 - ix0 < 10 or iy1 - iy0 < 10:
        return False
    if sat_lum is not None:
        sat = sat_full[iy0:iy1, ix0:ix1]
        lum = lum_full[iy0:iy1, ix0:ix1]
    else:
        sub = img_or_gray[iy0:iy1, ix0:ix1]
        sb, sg, sr = cv2.split(sub)
        sat = cv2.subtract(cv2.max(cv2.max(sb, sg), sr), cv2.min(cv2.min(sb, sg), sr))
        lum = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    bg_l = float(np.percentile(lum, 85))
    if bg_l < 155.0:
        return False
    chroma = (sat >= 26) & (lum < bg_l - 12.0)
    dark_achrom = (sat < 22) & (lum < min(138.0, bg_l - 72.0))
    n_chr = int(chroma.sum()); n_ach = int(dark_achrom.sum())
    return bool(n_chr >= 28 and n_ach <= max(6, int(0.06 * n_chr)))


def clean_cell_crop(gray, x0, y0, x1, y1, pol="median", ys_scale=1.0, bgr=None):
    """セル領域から文字画を保護しつつ上下左右の罫線を消去し、高さ 32px の読み取り用切り抜き [(quad, crop_u8)] を作る。"""
    from ocr_pipe import _polar, project_color_crop_u8, tidy

    H, W = gray.shape[:2]
    ext = 2
    ix0 = max(0, int(round(x0)) - ext)
    iy0 = max(0, int(round(y0)) - ext)
    ix1 = min(W, int(round(x1)) + ext)
    iy1 = min(H, int(round(y1)) + ext)
    if ix1 - ix0 < 8 or iy1 - iy0 < 8:
        return []
    raw_cell = gray[iy0:iy1, ix0:ix1]
    eff_pol = "color" if (pol == "median" and float(np.median(raw_cell)) < 172.0) else pol
    if eff_pol == "color" and bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == gray.shape[:2]:
        raw_bgr = bgr[iy0:iy1, ix0:ix1]
        proj_u8, _, skip = project_color_crop_u8(raw_bgr, raw_cell, eff_pol)
        if skip or proj_u8 is None:
            return []
        sub_p = proj_u8
    else:
        sub_p = _polar(raw_cell, eff_pol)
    bg = float(np.percentile(sub_p, 85))
    if bg - float(sub_p.min()) < 40.0:
        return []
    bg_val = int(round(bg))
    ink = sub_p < (bg - 30.0)
    work, ink = _erase_border_lines(sub_p, ink, bg_val)
    h, w = work.shape
    if h > 6 and w > 6 and ext > 0:
        outer = np.zeros((h, w), bool)
        outer[:ext, :] = outer[h - ext:, :] = outer[:, :ext] = outer[:, w - ext:] = True
        inner_any = ink[ext:h - ext, ext:w - ext]
        if inner_any.any():
            _, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
            touch_inner = set(np.unique(lab[ext:h - ext, ext:w - ext]).tolist()) - {0}
            drop_cc = (lab > 0) & ~np.isin(lab, list(touch_inner)) & outer
            if drop_cc.any():
                work[drop_cc] = bg_val
                ink[drop_cc] = False
        else:
            return []

    n_ink = int(ink.sum())
    if n_ink < 6 or n_ink > int(0.55 * work.size):
        return []

    bands = []
    ys_s = max(1.0, float(ys_scale))
    split_h = int(round(40.0 * ys_s))
    min_gap = max(3, int(round(3.0 * ys_s)))
    min_band_h = max(4, int(round(4.0 * ys_s)))
    if h >= split_h:
        rp = ink.sum(1)
        y = 0
        while y < h:
            while y < h and rp[y] <= 1:
                y += 1
            if y >= h:
                break
            ye = y
            gap = 0
            last_on = y
            while ye < h:
                if rp[ye] > 1:
                    last_on = ye
                    gap = 0
                else:
                    gap += 1
                    if gap >= min_gap:
                        break
                ye += 1
            if last_on - y + 1 >= min_band_h and int(rp[y:last_on + 1].max()) >= 3:
                bands.append((y, last_on + 1))
            y = ye
    if not bands:
        ys_all = np.nonzero(ink.any(1))[0]
        if len(ys_all) == 0:
            return []
        bands = [(int(ys_all[0]), int(ys_all[-1]) + 1)]

    out = []
    for by0, by1 in bands:
        xs_b = np.nonzero(ink[by0:by1].any(0))[0]
        if len(xs_b) == 0:
            continue
        bx0, bx1 = int(xs_b[0]), int(xs_b[-1]) + 1
        bh_i = by1 - by0
        if bh_i < 4 or bx1 - bx0 < 2:
            continue
        py = max(2, int(round(0.14 * bh_i)))
        px = max(4, int(round(0.28 * bh_i)))
        sub_band = work[by0:by1, bx0:bx1]
        padded = cv2.copyMakeBorder(sub_band, py, py, px, px, cv2.BORDER_CONSTANT, value=bg_val)
        cleaned = tidy(padded)
        nw = int(np.clip(round(cleaned.shape[1] * 32.0 / max(cleaned.shape[0], 1)), 16, 4800))
        crop_u8 = cv2.resize(cleaned, (nw, 32), interpolation=cv2.INTER_AREA if cleaned.shape[0] >= 32 else cv2.INTER_CUBIC)
        q = [
            [float(ix0 + bx0 - px), float(iy0 + by0 - py)],
            [float(ix0 + bx1 + px), float(iy0 + by0 - py)],
            [float(ix0 + bx1 + px), float(iy0 + by1 + py)],
            [float(ix0 + bx0 - px), float(iy0 + by1 + py)],
        ]
        out.append((q, crop_u8))
    return out


def _read_cell_crops(crops, reader, code=None, second=None, rescore=None, traces=None):
    if not crops:
        return [], np.zeros(0, np.float32)
    if rescore is not None:
        texts, confs, raw_r, topks = reader.run(crops, return_topk=4)
    else:
        texts, confs, raw_r = reader.run(crops)
        topks = None
    texts = list(texts)
    confs = np.array(confs, dtype=np.float32)
    used_sec = [False] * len(texts)
    if traces is not None:
        from field_audit.evidence import ctc_trace
        traces.extend(ctc_trace(rw, reader.chars, topks[i] if topks else None, None)
                      for i, rw in enumerate(raw_r))
    if second is not None and len(texts):
        from checks import _want_fp32_second, _accept_fp32_second
        need_s = []
        mcs = []
        for i, txt in enumerate(texts):
            nb = raw_r[i][0] > 0
            mc_i = float(raw_r[i][1][nb].min()) if nb.any() else 0.0
            mcs.append(mc_i)
            if _want_fp32_second(txt, mc_i, 0.72, cf=float(confs[i])):
                need_s.append(i)
        if need_s:
            s_txts, s_cfs, s_raws = second.run([crops[i] for i in need_s])
            for i, stxt, scf, srw in zip(need_s, s_txts, s_cfs, s_raws):
                if traces is not None:
                    traces[i]["second"] = stxt
                nb_s = srw[0] > 0
                mc_s = float(srw[1][nb_s].min()) if nb_s.any() else 0.0
                if _accept_fp32_second(texts[i], float(confs[i]), mcs[i], stxt, float(scf), mc_s, raw_main=raw_r[i]):
                    texts[i] = stxt
                    confs[i] = float(scf)
                    raw_r[i] = srw
                    used_sec[i] = True
    if rescore is not None and topks is not None and len(texts):
        tk_use = [None if used_sec[i] else topks[i] for i in range(len(texts))]
        texts = rescore.rescore_lines(texts, tk_use)
    if code is not None and len(texts):
        elig = []
        for i, (txt, cf) in enumerate(zip(texts, confs)):
            if raw_r and i < len(raw_r):
                nb = raw_r[i][0] > 0
                mc = float(raw_r[i][1][nb].min()) if nb.any() else float(cf)
            else:
                mc = float(cf)
            if code.eligible(txt, min(float(cf), mc)):
                elig.append(i)
        if elig:
            c_txts, c_cfs = code([crops[i] for i in elig])
            for i, ct, ccf in zip(elig, c_txts, c_cfs):
                if ct and float(ccf) > float(confs[i]) + 0.002:
                    if "," in texts[i] and "." in ct and texts[i].replace(",", ".") == ct:
                        continue
                    if "¥" in texts[i] and "¥" not in ct and len(ct) == len(texts[i]):
                        continue
                    texts[i] = ct
                    confs[i] = float(ccf)
    return texts, confs


def finish_tables_oriented(tables, g_tab, shape_orig, lines_in, side, up, reader=None, extra_lines=None, pol="median", code=None, ys_scale=1.0, g_read=None, color_or=None, second=None, rescore=None):
    """Cross-cell分割・罫線除去再読み取り・空白セル補完・印影のみ空欄幻覚防止・空方眼/単行印影枠除外を含む共通表セル構築。"""
    if not tables:
        return []
    k = (1 if side else 0) + (2 if up else 0)
    H, W = shape_orig[:2]
    h2, w2 = g_tab.shape[:2]
    dpi_s = max(1.0, max(h2, w2) / 1754.0)
    color_tab = color_or if (color_or is not None and color_or.ndim == 3 and color_or.shape[:2] == (h2, w2)) else (g_tab if g_tab.ndim == 3 else None)
    stamp_maps = _prep_stamp_maps(color_tab)
    back = lambda q: _rot(q, (4 - k) % 4, w2, h2).round(1).tolist()
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    L_or = []
    for o in lines_in:
        q = _rot(o["box"], k, W, H)
        L_or.append({
            "box": q.tolist(),
            "text": o.get("text", ""),
            "conf": float(o.get("conf", 1.0)),
            "x0": float(q[:, 0].min()),
            "y0": float(q[:, 1].min()),
            "x1": float(q[:, 0].max()),
            "y1": float(q[:, 1].max()),
        })

    grids = [{"n_rows": t["n_rows"], "n_cols": t["n_cols"], "grid": [["" for _ in range(t["n_cols"])] for _ in range(t["n_rows"])]} for t in tables]
    cell_meta = []

    for ti, t in enumerate(tables):
        cells = t["cells"]
        grid = grids[ti]["grid"]
        cmeta = {}
        cell_meta.append(cmeta)
        if not cells:
            continue
        # 印影のみ空欄セルを事前マーク
        for c in cells:
            rc = (c[0], c[1])
            if _is_stamp_only_cell(color_tab, c[4], c[5], c[6], c[7], sat_lum=stamp_maps):
                cmeta.setdefault(rc, {})["stamp_only"] = True
        if not L_or:
            continue
        C = np.array([c[4:8] for c in cells], np.float32)
        cws = C[:, 2] - C[:, 0]
        tx0, ty0, tx1, ty1 = float(C[:, 0].min()), float(C[:, 1].min()), float(C[:, 2].max()), float(C[:, 3].max())
        g_sep = g_tab if g_tab.ndim == 2 else None

        def _has_phys_vrule(bx, cy0, cy1, ly0, ly1):
            nonlocal g_sep
            if g_sep is None:
                g_sep = cv2.cvtColor(g_tab, cv2.COLOR_BGR2GRAY)
            gh, gw = g_sep.shape[:2]
            ys0 = max(0, int(round(cy0)) + 3)
            ys1 = min(gh, int(round(cy1)) - 3)
            if ys1 - ys0 < 6:
                ys0 = max(0, int(round(ly0)))
                ys1 = min(gh, int(round(ly1)))
            if ys1 - ys0 < 4:
                return False
            ix = int(round(bx))
            strip = g_sep[ys0:ys1, max(0, ix - 3):min(gw, ix + 4)]
            ctx = g_sep[ys0:ys1, max(0, ix - 14):min(gw, ix + 15)]
            if strip.size == 0 or ctx.size == 0:
                return False
            bg_med = float(np.median(ctx))
            if bg_med < 115.0:
                thr_w = min(155.0, max(100.0, bg_med + 28.0))
                return float(((strip > thr_w).mean(0)).max()) >= 0.72
            return float(((strip < bg_med - 18.0).mean(0)).max()) >= 0.72

        L = np.array([[o["x0"], o["y0"], o["x1"], o["y1"]] for o in L_or], np.float32)
        la = np.maximum((L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1]), 1e-6)
        keep = np.where((L[:, 2] > tx0) & (L[:, 0] < tx1) & (L[:, 3] > ty0) & (L[:, 1] < ty1))[0]
        buckets = {}
        line_cnt = {}
        line_cf = {}
        line_touch = {}
        for li in keep.tolist():
            x0, y0, x1, y1 = L[li]
            lh = max(1.0, float(y1 - y0))
            iw = np.maximum(0.0, np.minimum(x1, C[:, 2]) - np.maximum(x0, C[:, 0]))
            ih = np.maximum(0.0, np.minimum(y1, C[:, 3]) - np.maximum(y0, C[:, 1]))
            ia = iw * ih
            best_c = int(ia.argmax())
            ba = float(ia[best_c])
            multi = np.where((iw >= np.maximum(6.0, 0.25 * cws)) & (ih >= 0.45 * lh))[0]
            if len(multi) >= 2:
                distinct_rc = {(cells[int(ci)][0], cells[int(ci)][1]) for ci in multi}
                if len(distinct_rc) >= 2:
                    distinct_rows = {rc[0] for rc in distinct_rc}
                    if len(distinct_rows) == 1:
                        m_cells = sorted({(cells[int(ci)][0], cells[int(ci)][1]): cells[int(ci)] for ci in multi}.values(), key=lambda c: c[1])
                        contig = all(m_cells[k][3] == m_cells[k + 1][1] for k in range(len(m_cells) - 1))
                        if contig:
                            cy0_u = min(mc[5] for mc in m_cells)
                            cy1_u = max(mc[7] for mc in m_cells)
                            t_has_vrules = bool(t.get("ruled")) or any(_has_phys_vrule(m_cells[k][6], ty0, ty1, ty0, ty1) for k in range(len(m_cells) - 1))
                            has_sep = any(_has_phys_vrule(m_cells[k][6], cy0_u, cy1_u, y0, y1) for k in range(len(m_cells) - 1))
                            if t_has_vrules and not has_sep:
                                rc0 = (m_cells[0][0], m_cells[0][1])
                                buckets.setdefault(rc0, []).append((0.5 * float(y0 + y1), lh, float(x0), L_or[li]["text"]))
                                line_cnt[rc0] = line_cnt.get(rc0, 0) + 1
                                cf = float(L_or[li].get("conf", 1.0))
                                line_cf[rc0] = min(line_cf.get(rc0, 1.0), cf)
                                cmeta.setdefault(rc0, {})["covered"] = True
                                for mc in m_cells[1:]:
                                    cmeta.setdefault((mc[0], mc[1]), {})["covered"] = True
                                continue
                    for rc in distinct_rc:
                        cmeta.setdefault(rc, {})["force"] = True
                    continue
            if 0.20 * la[li] <= ba < 0.50 * la[li]:
                over = np.where(ia >= 0.18 * la[li])[0]
                for ci in over:
                    cmeta.setdefault((cells[int(ci)][0], cells[int(ci)][1]), {})["force"] = True
                continue
            if ba <= 0.0 or ba < 0.5 * la[li]:
                continue
            c = cells[best_c]
            rc = (c[0], c[1])
            txt_l = L_or[li]["text"].strip()
            cf = L_or[li]["conf"]
            if cmeta.get(rc, {}).get("stamp_only") and len(txt_l) <= 2 and cf < 0.90:
                continue
            buckets.setdefault(rc, []).append((0.5 * float(y0 + y1), lh, float(x0), L_or[li]["text"]))
            line_cnt[rc] = line_cnt.get(rc, 0) + 1
            line_cf[rc] = min(line_cf.get(rc, 1.0), cf)
            strictly_inside = (
                x0 >= c[4] + 1.5
                and x1 <= c[6] - 1.5
                and y0 >= c[5] + 1.5
                and y1 <= c[7] - 1.5
            )
            touches = (cf < 0.90) or ((not strictly_inside) and cf < 0.96)
            if touches:
                line_touch[rc] = True

        for rc, items in buckets.items():
            grid[rc[0]][rc[1]] = _order_cell_items(items)
            if line_cnt.get(rc, 0) == 1 and line_touch.get(rc, False):
                m = cmeta.setdefault(rc, {})
                m["touch"] = True
                m["orig_cf"] = line_cf.get(rc, 1.0)

    if reader is not None:
        if g_read is not None and g_read.shape[:2] == g_tab.shape[:2]:
            gray = g_read
        else:
            gray = g_tab
            if g_tab.ndim == 3:
                from ocr_pipe import ocr_to_gray
                gray = ocr_to_gray(g_tab, pol)
            elif pol == "color":
                from ocr_pipe import _polar
                gray = _polar(g_tab, "median")

        cands = []
        seen = set()
        ys_lim = max(1.0, ys_scale, dpi_s)
        for ti, t in enumerate(tables):
            grid = grids[ti]["grid"]
            cmeta = cell_meta[ti]
            for c in t["cells"]:
                r0, c0, r1, c1, x0, y0, x1, y1 = c[:8]
                rc = (r0, c0)
                if (ti, r0, c0) in seen:
                    continue
                seen.add((ti, r0, c0))
                meta = cmeta.get(rc, {})
                if meta.get("stamp_only") or meta.get("covered"):
                    continue
                cw, ch = float(x1 - x0), float(y1 - y0)
                is_merged = (r1 - r0 > 1) or (c1 - c0 > 1)
                is_empty = not grid[r0][c0]
                is_force = bool(meta.get("force"))
                is_touch = bool(meta.get("touch"))
                max_w_cap = (1600.0 if is_merged else 480.0) * dpi_s
                max_h_cap = (320.0 if is_merged else 140.0) * ys_lim
                if is_force:
                    if not (10.0 <= cw <= max_w_cap and 10.0 <= ch <= max_h_cap):
                        continue
                    mode = "force"
                elif is_empty:
                    if not (10.0 <= cw <= (1600.0 if is_merged else 380.0) * dpi_s and 10.0 <= ch <= (320.0 if is_merged else 120.0) * ys_lim):
                        continue
                    mode = "empty"
                elif is_touch:
                    if not (10.0 <= cw <= 360.0 * dpi_s and 10.0 <= ch <= 120.0 * ys_lim):
                        continue
                    mode = "touch"
                else:
                    continue
                parts = clean_cell_crop(gray, x0, y0, x1, y1, pol=pol, ys_scale=ys_scale, bgr=color_tab)
                for q_b, cr_b in parts:
                    cands.append((ti, r0, c0, mode, float(meta.get("orig_cf", 1.0)), q_b, cr_b))

        if cands:
            traces = [] if getattr(reader, "capture_evidence", False) else None
            texts, confs = _read_cell_crops([x[6] for x in cands], reader, code=code, second=second,
                                             rescore=rescore, traces=traces)
            grouped = {}
            for idx, ((ti, r0, c0, mode, orig_cf, q_b, _), txt, cf) in enumerate(zip(cands, texts, confs)):
                txt = (txt or "").strip()
                if not txt:
                    continue
                grouped.setdefault((ti, r0, c0, mode, orig_cf), []).append((q_b, txt, float(cf), idx))

            for (ti, r0, c0, mode, orig_cf), bands in grouped.items():
                joined = " ".join(b[1] for b in bands).strip()
                min_cf = min(b[2] for b in bands)
                if not joined:
                    continue
                grid = grids[ti]["grid"]
                accept = False
                if mode in ("empty", "force"):
                    accept = min_cf >= 0.54 and (not grid[r0][c0] or mode == "force")
                elif mode == "touch":
                    if orig_cf >= 0.96:
                        accept = min_cf >= orig_cf + 0.004
                    else:
                        accept = (min_cf >= orig_cf - 0.02) or (orig_cf < 0.78 and min_cf >= 0.65)
                if accept:
                    old_empty = not grid[r0][c0]
                    joined_u = joined.replace("□", "■")
                    grid[r0][c0] = joined_u
                    if extra_lines is not None and old_empty:
                        emitted = bands if traces is not None else [(bands[0][0], joined_u, min_cf, None)]
                    else:
                        emitted = []
                    for q0, band_text, band_conf, band_index in emitted:
                        joined_u = band_text.replace("□", "■")
                        unk_sp = [[idx_u, idx_u + 1] for idx_u, ch_u in enumerate(joined_u) if ch_u == "■"]
                        has_unk = bool(unk_sp)
                        extra_lines.append({
                            "box": back(q0),
                            "text": joined_u,
                            "conf": round(band_conf, 3),
                            "p_text": 1.0,
                            "src": "tab",
                            "kind": "印字",
                            "script": "その他",
                            "check": bool(has_unk),
                            "has_unknown": has_unk,
                            "unknown_spans": unk_sp,
                            "p_ok": None,
                            "reader": "main",
                            "agree": None,
                            "sim": None,
                            "min_conf": round(band_conf, 3),
                            "diff": None,
                            "vert": False,
                        })
                        if traces is not None:
                            extra_lines[-1]["ctc"] = traces[band_index]

    out = []
    for t, gr in zip(tables, grids):
        nr, nc = t["n_rows"], t["n_cols"]
        non_empty = sum(1 for row in gr["grid"] for v in row if v.strip())
        # 文字が全くない大マス方眼紙、または見出し行を持たない1行のみの押印枠列(例: 1×4 承認印ボックス単体)は表出力から除外
        cmeta_t = cell_meta[tables.index(t)]
        n_stamp = sum(1 for v_m in cmeta_t.values() if v_m.get("stamp_only"))
        if non_empty == 0 and (nr * nc >= 12 or nr == 1 or nc == 1):
            continue
        if nr == 1 and n_stamp >= max(1, nc // 2):
            continue
        cells = [{"r0": c[0], "c0": c[1], "r1": c[2], "c1": c[3], "poly": back(c[8] if len(c) > 8 else rect(*c[4:8])), "text": gr["grid"][c[0]][c[1]]} for c in t["cells"]]
        out.append({"box": back(t.get("quad") or rect(*t["box"])), "n_rows": nr, "n_cols": nc, "cells": cells, "grid": gr["grid"], "ruled": bool(t.get("ruled"))})
    return out


def recover_empty_cells(g_oriented, tables, grids, reader, pol="median"):
    if not tables or not grids or reader is None:
        return []
    from ocr_pipe import ocr_to_gray
    gray = ocr_to_gray(g_oriented, pol) if g_oriented.ndim == 3 else g_oriented
    cand = []
    seen = set()
    for t_idx, (t, gr) in enumerate(zip(tables, grids)):
        for c in t["cells"]:
            r0, c0, _, _, x0, y0, x1, y1 = c[:8]
            if (t_idx, r0, c0) in seen or gr["grid"][r0][c0]:
                continue
            seen.add((t_idx, r0, c0))
            if _is_stamp_only_cell(g_oriented if g_oriented.ndim == 3 else None, x0, y0, x1, y1):
                continue
            cw, ch = float(x1 - x0), float(y1 - y0)
            if not (10.0 <= cw <= 380.0 and 10.0 <= ch <= 110.0):
                continue
            for q_b, cr_b in clean_cell_crop(gray, x0, y0, x1, y1, pol=pol, bgr=(g_oriented if g_oriented.ndim == 3 else None)):
                cand.append((gr, r0, c0, q_b, cr_b))
    if not cand:
        return []
    texts, confs = reader([x[4] for x in cand])
    extra = []
    for (gr, r0, c0, q, _), txt, cf in zip(cand, texts, confs):
        txt = (txt or "").strip()
        if txt and float(cf) >= 0.54 and not gr["grid"][r0][c0]:
            gr["grid"][r0][c0] = txt
            extra.append({"box": q, "text": txt, "conf": round(float(cf), 3)})
    return extra


def extract(tf, img, lines, side=False, up=False, reader=None, extra_lines=None, pol="median", code=None):
    tables, g = tf.oriented(img, side, up)
    k = (1 if side else 0) + (2 if up else 0)
    c_or = (np.ascontiguousarray(np.rot90(img, k)) if k else img) if img.ndim == 3 else None
    return finish_tables_oriented(tables, g, img.shape[:2], lines, side, up, reader=reader, extra_lines=extra_lines, pol=pol, code=code, color_or=c_or)


def to_csv(t):
    q = lambda s: '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"\n') else s
    return "\n".join(",".join(q(v) for v in row) for row in t["grid"])


def _order_cell_items(items):
    if len(items) <= 1:
        return " ".join(x[3] for x in items).strip()
    items = sorted(items, key=lambda z: z[0])
    rows = []
    for yc, h, x0, txt in items:
        if not rows or abs(yc - rows[-1][0]) > max(6.0, 0.45 * min(h, rows[-1][1])):
            rows.append([yc, h, [(x0, txt)]])
        else:
            n = len(rows[-1][2])
            rows[-1][0] = (rows[-1][0] * n + yc) / (n + 1)
            rows[-1][1] = min(rows[-1][1], h)
            rows[-1][2].append((x0, txt))
    parts = []
    for _, _, ritems in rows:
        ritems.sort(key=lambda z: z[0])
        parts.extend(t for _, t in ritems if t)
    return " ".join(parts).strip()


def assign(tables, lines):
    if not lines or not tables:
        return [{"n_rows": t["n_rows"], "n_cols": t["n_cols"], "grid": [["" for _ in range(t["n_cols"])] for _ in range(t["n_rows"])]} for t in tables]
    L = np.empty((len(lines), 4), np.float32)
    for idx, o in enumerate(lines):
        q = np.asarray(o["box"], np.float32)
        L[idx, 0] = q[:, 0].min(); L[idx, 1] = q[:, 1].min(); L[idx, 2] = q[:, 0].max(); L[idx, 3] = q[:, 1].max()
    la = (L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1])
    out = []
    for t in tables:
        buckets = {}
        grid = [["" for _ in range(t["n_cols"])] for _ in range(t["n_rows"])]
        cells = t["cells"]
        if cells:
            C = np.array([c[4:8] for c in cells], np.float32)
            tx0, ty0, tx1, ty1 = float(C[:, 0].min()), float(C[:, 1].min()), float(C[:, 2].max()), float(C[:, 3].max())
            keep = np.where((L[:, 2] > tx0) & (L[:, 0] < tx1) & (L[:, 3] > ty0) & (L[:, 1] < ty1))[0]
            if keep.size:
                Lk = L[keep]
                iw = np.maximum(0.0, np.minimum(Lk[:, 2:3], C[:, 2]) - np.maximum(Lk[:, 0:1], C[:, 0]))
                ih = np.maximum(0.0, np.minimum(Lk[:, 3:4], C[:, 3]) - np.maximum(Lk[:, 1:2], C[:, 1]))
                ia = iw * ih; best = ia.argmax(axis=1); ba = ia[np.arange(keep.size), best]
                for k_ in np.where((ba > 0.0) & (ba >= 0.5 * la[keep]))[0]:
                    li = int(keep[k_]); c = cells[int(best[k_])]; r, col = c[0], c[1]
                    x0, y0, _, y1 = L[li]
                    buckets.setdefault((r, col), []).append((0.5 * float(y0 + y1), max(1.0, float(y1 - y0)), float(x0), lines[li]["text"]))
        for (r, col), items in buckets.items():
            grid[r][col] = _order_cell_items(items)
        out.append({"n_rows": t["n_rows"], "n_cols": t["n_cols"], "grid": grid})
    return out
