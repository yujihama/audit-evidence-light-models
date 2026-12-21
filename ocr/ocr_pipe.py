"""軽量 OCR(CPU、onnxruntime と OpenCV だけで動く): ページ画像 → 行ごとの (位置, 文字, 自信)。
  行の検出 = 自作の検出モデル(det.onnx)。読み取り = 自作の行モデル(line_fast.onnx と、同じ場所の chars.txt)。PP-OCRv5 などの外部の OCR 部品は使わない。
usage(単体): python ocr_pipe.py LINE.onnx DET.onnx IMAGE [IMAGE ...]   → 読んだ行を表示し、IMAGE と同じ場所に *.ocr.json を書く
  DET.onnx の代わりに pp と書くと、検出だけ PP-OCRv5(rapidocr が必要)を使う(比較用)。"""
import json, math, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, onnxruntime as ort


_GRAY_POOL = None
_GRAY_POOL_LOCK = threading.Lock()
_BUCKET_POOL = None
_BUCKET_POOL_LOCK = threading.Lock()


def _get_gray_pool():
    global _GRAY_POOL
    if _GRAY_POOL is None:
        with _GRAY_POOL_LOCK:
            if _GRAY_POOL is None:
                _GRAY_POOL = ThreadPoolExecutor(max_workers=min(8, max(2, os.cpu_count() or 4)))
    return _GRAY_POOL


def _get_bucket_pool():
    global _BUCKET_POOL
    if _BUCKET_POOL is None:
        with _BUCKET_POOL_LOCK:
            if _BUCKET_POOL is None:
                _BUCKET_POOL = ThreadPoolExecutor(max_workers=min(8, max(4, os.cpu_count() or 4)))
    return _BUCKET_POOL


_ENV_ALLOC = False


def _ensure_env_arena():
    global _ENV_ALLOC
    if _ENV_ALLOC: return
    _ENV_ALLOC = True
    try:
        mi = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        cfg = ort.OrtArenaCfg({"arena_extend_strategy": 0, "initial_chunk_size_bytes": 1024 * 1024, "max_power_of_two_extend_bytes": 32 * 1024 * 1024, "max_dead_bytes_per_chunk": 8 * 1024 * 1024})
        ort.create_and_register_allocator(mi, cfg)
    except Exception:
        pass


def ort_opts(threads, arena=None):
    """onnxruntime のセッション設定。計算の合間にスレッドが空回りして待つ動き(既定で有効)を止める。"""
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    if os.environ.get("ORT_SPIN", "0") != "1": so.add_session_config_entry("session.intra_op.allow_spinning", "0"); so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    lm = os.environ.get("OCR_LOWMEM", "1")
    use_arena = (lm == "0") or (bool(arena) and lm not in ("2", "strict"))
    if not use_arena:
        so.enable_cpu_mem_arena = False
    elif lm != "0":
        _ensure_env_arena()
        so.add_session_config_entry("session.use_env_allocators", "1")
    return so


# ---------- 行の検出 ----------
def order(P):
    """4 点を、画像の上での 左上・右上・右下・左下 の順にする。"""
    P = P[np.argsort(P[:, 0], kind="stable")]; l = P[:2][np.argsort(P[:2, 1], kind="stable")]; r = P[2:][np.argsort(P[2:, 1], kind="stable")]; return np.array([l[0], r[0], r[1], l[1]], np.float32)


def boxes_from_map(prob, hmap, s=2, th=0.5, min_area=3, pad_x=0.25, pad_y=0.12, raw=False):
    """核の地図 → 行の四角形の一覧([N, 4, 2]、検出にかけた画像の画素)と、それぞれの確からしさ。"""
    m = (prob > th).astype(np.uint8); n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1: return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)
    cnt = stats[:, 4]; out = []; sc = []
    for k in range(1, n):
        ck = int(cnt[k])
        if ck < min_area: continue
        x, y, w, h = int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]), int(stats[k, 3])
        mask = lab[y:y + h, x:x + w] == k
        ys, xs = np.nonzero(mask)
        hs_k = float(hmap[y:y + h, x:x + w][mask].sum(dtype=np.float64)) / ck * 32.0
        ps_k = float(prob[y:y + h, x:x + w][mask].sum(dtype=np.float64)) / ck
        if len(xs) >= 3 and min(w, h) > 1:
            pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
            (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
        else:
            (cx, cy), (a, b), ang = (x + (w - 1) / 2.0, y + (h - 1) / 2.0), (float(w - 1), float(h - 1)), 0.0
        a += 1.0; b += 1.0; t = math.radians(ang); ux, uy = math.cos(t), math.sin(t); vx, vy = -uy, ux
        if b > a: a, b = b, a; ux, uy, vx, vy = vx, vy, -ux, -uy
        a *= s; b *= s
        H = min(max(hs_k, 1.6 * b), 2.8 * b)
        L = a + 0.5 * H if a + 0.5 * H >= 1.25 * H else a / 0.6
        if not raw: L += 2.0 * pad_x * H; H *= 1.0 + 2.0 * pad_y
        cxs = (cx + 0.5) * s; cys = (cy + 0.5) * s
        hl, hh = 0.5 * L, 0.5 * H
        dx_u, dy_u = hl * ux, hl * uy
        dx_v, dy_v = hh * vx, hh * vy
        p4 = [
            (cxs - dx_u - dx_v, cys - dy_u - dy_v),
            (cxs + dx_u - dx_v, cys + dy_u - dy_v),
            (cxs + dx_u + dx_v, cys + dy_u + dy_v),
            (cxs - dx_u + dx_v, cys - dy_u + dy_v),
        ]
        p4.sort(key=lambda p: p[0])
        if p4[0][1] > p4[1][1]: p4[0], p4[1] = p4[1], p4[0]
        if p4[2][1] > p4[3][1]: p4[2], p4[3] = p4[3], p4[2]
        out.append([p4[0], p4[2], p4[3], p4[1]]); sc.append(ps_k)
    return (np.array(out, np.float32) if out else np.zeros((0, 4, 2), np.float32)), np.array(sc, np.float32)


class LineDet:
    """ページ画像 → 行の四角形(元の画像の画素、[N, 4, 2])。"""
    def __init__(self, onnx, threads=4, limit=1280, th=0.3, pad_x=None, pad_y=None):
        so = ort_opts(threads); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); self.limit = limit; self.th = th
        self.pad_x = float(os.environ.get("PADX", 0.2)) if pad_x is None else pad_x; self.pad_y = float(os.environ.get("PADY", 0.08)) if pad_y is None else pad_y

    def __call__(self, g, return_score=False, up=1.0, limit=None):
        if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        lim = self.limit if limit is None else int(limit)
        base_b = max(self.limit, 1280)
        h, w = g.shape; band_b = base_b if max(h, w) >= 1.65 * max(1, min(h, w)) else max(lim, base_b)
        r = up * min(1.0, lim / max(h, w)); nw, nh = max(32, int(round(w * r / 32)) * 32), max(32, int(round(h * r / 32)) * 32); a = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC if r > 1 else cv2.INTER_LINEAR)
        if (up > 1.0 and nw * nh > 1.15 * lim ** 2) or (nw * nh > 1.45 * band_b ** 2):
            Q, sc = self._bands(a, limit=band_b) if nh >= nw else self._bands_x(a, limit=band_b)
        else:
            Q, sc = self._one(a)
        Q = Q * np.array([w / nw, h / nh], np.float32); return (Q, sc) if return_score else Q

    def local(self, g, rects, up=2.0, limit=None):
        lim = self.limit if limit is None else int(limit)
        H, W = g.shape; r_base = up * min(1.0, lim / max(H, W))
        r = max(min(up, 1.35), r_base) if up > 1.0 else r_base
        out = []
        for x0, y0, x1, y1 in rects:
            c = g[y0:y1, x0:x1]; h, w = c.shape
            if h < 4 or w < 4:
                out.append(np.zeros((0, 4, 2), np.float32)); continue
            rc = min(r, 2560.0 / max(h, w))
            nw, nh = max(96, int(round(w * rc / 32)) * 32), max(96, int(round(h * rc / 32)) * 32); a = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA if rc < 1 else cv2.INTER_CUBIC if rc > 1 else cv2.INTER_LINEAR)
            Q, _ = (self._bands(a, limit=lim) if nh >= nw else self._bands_x(a, limit=lim)) if nw * nh > 1.15 * lim ** 2 else self._one(a); out.append(Q * np.array([w / nw, h / nh], np.float32) + np.array([x0, y0], np.float32))
        return out

    def _one(self, a):
        x = np.empty((1, 1, a.shape[0], a.shape[1]), np.float32)
        np.multiply(a, np.float32(1.0 / 255.0), out=x[0, 0], casting="unsafe")
        o = self.sess.run(None, {"image": x})[0][0]; return boxes_from_map(o[0], o[1], th=self.th, pad_x=self.pad_x, pad_y=self.pad_y)

    def _bands_axis(self, a, tile_ax=1, cut_thr=20, ov=256, limit=None):
        """大きい画像を重なり(ov 画素)のある帯に分けて検出し、重複抑制と境界跨ぎ結合をベクトル化して行う。"""
        lim = self.limit if limit is None else int(limit)
        nh, nw = a.shape
        t_len, o_len = (nh, nw) if tile_ax == 1 else (nw, nh)
        n = 2
        while True:
            b_len = int(np.ceil((t_len + (n - 1) * ov) / n / 32)) * 32
            if b_len * o_len <= 1.15 * lim ** 2 or b_len <= 2 * ov: break
            n += 1
        if b_len >= t_len: return self._one(a)
        starts = [int(round(k * (t_len - b_len) / (n - 1) / 32)) * 32 for k in range(n)]
        q_chunks, sc_chunks, tid_chunks, top_chunks, bot_chunks, marg_chunks = [], [], [], [], [], []
        for k, s0 in enumerate(starts):
            Q, sc = self._one(a[s0:s0 + b_len] if tile_ax == 1 else a[:, s0:s0 + b_len])
            if len(Q) == 0: continue
            Q = Q.copy()
            Q[:, :, tile_ax] += s0
            qmin = Q[:, :, tile_ax].min(1)
            qmax = Q[:, :, tile_ax].max(1)
            mt = (qmin - s0) if k > 0 else np.full(len(Q), 1e9, np.float32)
            mb = (s0 + b_len - qmax) if k < n - 1 else np.full(len(Q), 1e9, np.float32)
            mm = np.minimum(mt, mb)
            q_chunks.append(Q); sc_chunks.append(sc)
            tid_chunks.append(np.full(len(Q), k, np.int32))
            top_chunks.append(mt <= cut_thr); bot_chunks.append(mb <= cut_thr); marg_chunks.append(mm)
        if not q_chunks:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)

        Q_all = np.concatenate(q_chunks, 0).astype(np.float32)
        sc_all = np.concatenate(sc_chunks, 0).astype(np.float32)
        tile_ids = np.concatenate(tid_chunks, 0)
        top_all = np.concatenate(top_chunks, 0)
        bot_all = np.concatenate(bot_chunks, 0)
        marg_all = np.concatenate(marg_chunks, 0)

        bboxes = np.stack([Q_all[:, :, 0].min(1), Q_all[:, :, 1].min(1), Q_all[:, :, 0].max(1), Q_all[:, :, 1].max(1)], 1)
        centers = np.stack([Q_all[:, :, 0].mean(1), Q_all[:, :, 1].mean(1)], 1)
        areas = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])
        is_cut = marg_all <= cut_thr

        w_idx = np.flatnonzero(~is_cut)
        out = []; S = []
        acc_idx = np.zeros(0, np.int32)
        if len(w_idx):
            w_idx = w_idx[np.argsort(-marg_all[w_idx], kind="stable")]
            wb = bboxes[w_idx]; wc = centers[w_idx]; wk = tile_ids[w_idx]; wa = areas[w_idx]
            # 他タイル領域と重ならないボックスはO(1)で確定し、交差候補のみベクトル化衝突行列で処理する
            tb_lo = np.full(n, 1e18, np.float32); tb_hi = np.full(n, -1e18, np.float32)
            for k in range(n):
                mk = (wk == k)
                if mk.any():
                    tb_lo[k] = float(wb[mk, tile_ax].min())
                    tb_hi[k] = float(wb[mk, tile_ax + 2].max())
            cand_ov = np.zeros(len(w_idx), bool)
            for k in range(n):
                mk = (wk != k)
                if mk.any() and tb_lo[k] <= tb_hi[k]:
                    cand_ov |= mk & (wb[:, tile_ax + 2] >= tb_lo[k]) & (wb[:, tile_ax] <= tb_hi[k])
            keep_w = np.ones(len(w_idx), bool)
            ov_pos = np.flatnonzero(cand_ov)
            P = len(ov_pos)
            if P > 1:
                ob = wb[ov_pos]; oc = wc[ov_pos]; ok = wk[ov_pos]
                if P <= 2048:
                    c_in_b = (
                        (oc[:, 0:1] >= ob[:, 0][None, :]) & (oc[:, 0:1] <= ob[:, 2][None, :]) &
                        (oc[:, 1:2] >= ob[:, 1][None, :]) & (oc[:, 1:2] <= ob[:, 3][None, :])
                    )
                    conflict = (ok[:, None] != ok[None, :]) & (c_in_b | c_in_b.T)
                    blocked = np.zeros(P, bool)
                    for i in range(P):
                        if blocked[i]:
                            keep_w[ov_pos[i]] = False
                        else:
                            blocked |= conflict[i]
                else:
                    acc_b = np.empty((P, 4), np.float32); acc_c = np.empty((P, 2), np.float32); acc_k = np.empty(P, np.int32)
                    na = 0
                    for i in range(P):
                        if na:
                            hit_any = (
                                (acc_k[:na] != ok[i]) & (
                                    ((oc[i, 0] >= acc_b[:na, 0]) & (oc[i, 0] <= acc_b[:na, 2]) & (oc[i, 1] >= acc_b[:na, 1]) & (oc[i, 1] <= acc_b[:na, 3])) |
                                    ((acc_c[:na, 0] >= ob[i, 0]) & (acc_c[:na, 0] <= ob[i, 2]) & (acc_c[:na, 1] >= ob[i, 1]) & (acc_c[:na, 1] <= ob[i, 3]))
                                )
                            ).any()
                            if hit_any:
                                keep_w[ov_pos[i]] = False; continue
                        acc_b[na] = ob[i]; acc_c[na] = oc[i]; acc_k[na] = ok[i]; na += 1
            acc_idx = w_idx[keep_w]
            _ = wa  # areas precomputed alongside bboxes/centers
            for idx in acc_idx.tolist():
                out.append(Q_all[idx]); S.append(float(sc_all[idx]))

        cut_idx = np.flatnonzero(is_cut)
        if len(cut_idx) and len(acc_idx):
            cb = bboxes[cut_idx]; cc = centers[cut_idx]
            ab = bboxes[acc_idx]; ac = centers[acc_idx]
            keep_c = np.ones(len(cut_idx), bool)
            for s_i in range(0, len(cut_idx), 256):
                e_i = min(len(cut_idx), s_i + 256)
                cc_s = cc[s_i:e_i]; cb_s = cb[s_i:e_i]
                hit_ca = (
                    ((cc_s[:, 0:1] >= ab[:, 0][None, :]) & (cc_s[:, 0:1] <= ab[:, 2][None, :]) & (cc_s[:, 1:2] >= ab[:, 1][None, :]) & (cc_s[:, 1:2] <= ab[:, 3][None, :])) |
                    ((ac[:, 0][None, :] >= cb_s[:, 0:1]) & (ac[:, 0][None, :] <= cb_s[:, 2:3]) & (ac[:, 1][None, :] >= cb_s[:, 1:2]) & (ac[:, 1][None, :] <= cb_s[:, 3:4]))
                )
                keep_c[s_i:e_i] = ~hit_ca.any(axis=1)
            cut_idx = cut_idx[keep_c]

        if len(cut_idx):
            orth_lo = 0 if tile_ax == 1 else 1
            orth_hi = orth_lo + 2
            tile_lo = tile_ax
            tile_hi = tile_ax + 2
            by_tile = [[] for _ in range(n)]
            for pos, gi in enumerate(cut_idx.tolist()):
                by_tile[int(tile_ids[gi])].append(pos)
            used = np.zeros(len(cut_idx), bool)
            for i_pos, gi in enumerate(cut_idx.tolist()):
                if used[i_pos]: continue
                b0, b1, b2, b3 = float(bboxes[gi, 0]), float(bboxes[gi, 1]), float(bboxes[gi, 2]), float(bboxes[gi, 3])
                b = [b0, b1, b2, b3]
                k = int(tile_ids[gi]); k1 = k; bot = bool(bot_all[gi]); c = float(sc_all[gi])
                while bot and k1 + 1 < n:
                    matched = False
                    for j_pos in by_tile[k1 + 1]:
                        if used[j_pos]: continue
                        gj = int(cut_idx[j_pos])
                        if not top_all[gj]: continue
                        b2_a = bboxes[gj]
                        ov_o = min(b[orth_hi], float(b2_a[orth_hi])) - max(b[orth_lo], float(b2_a[orth_lo]))
                        min_o = min(b[orth_hi] - b[orth_lo], float(b2_a[orth_hi] - b2_a[orth_lo]))
                        if ov_o >= 0.5 * min_o:
                            b = [min(b[0], float(b2_a[0])), min(b[1], float(b2_a[1])), max(b[2], float(b2_a[2])), max(b[3], float(b2_a[3]))]
                            used[j_pos] = True; k1 = k1 + 1; bot = bool(bot_all[gj]); matched = True
                            break
                    if not matched: break
                used[i_pos] = True
                if k1 == k and b[tile_hi] - b[tile_lo] < ov - 16: continue
                out.append(np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32)); S.append(c)
        return (np.stack(out).astype(np.float32), np.array(S, np.float32)) if out else (np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32))

    def _bands(self, a, ov=256, limit=None):
        """大きい画像を、上下に重なり(ov 画素)のある横長の帯に分けて探す。"""
        return self._bands_axis(a, tile_ax=1, cut_thr=20, ov=ov, limit=limit)

    def _bands_x(self, a, ov=256, limit=None):
        """極端な横長画像を、左右に重なり(ov 画素)のある帯に分けて探し、帯境界で切れた横長行を結合する。"""
        return self._bands_axis(a, tile_ax=0, cut_thr=24, ov=ov, limit=limit)


def merge_scales(Q1, Q2):
    """行の枠を 2 つの大きさで探した結果をまとめる。"""
    if len(Q1) == 0: return Q2
    if len(Q2) == 0: return Q1
    bb = lambda Q: np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1); ctr = lambda B: np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    B1, B2 = bb(Q1), bb(Q2); c1, c2 = ctr(B1), ctr(B2); h2 = B2[:, 3] - B2[:, 1]; side = lambda Q: (np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1), np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)); (w1, hh1), (w2, hh2) = side(Q1), side(Q2)
    ins = lambda c, B: (c[None, :, 0] >= B[:, None, 0]) & (c[None, :, 0] <= B[:, None, 2]) & (c[None, :, 1] >= B[:, None, 1]) & (c[None, :, 1] <= B[:, None, 3])
    in1 = ins(c2, B1); keep1 = np.ones(len(Q1), bool); add = set()
    for i in range(len(Q1)):
        F = np.where(in1[i])[0]
        if len(F) < 2: continue
        hm = float(np.median(h2[F])); rows = 1 + int((np.diff(np.sort(c2[F, 1])) > 0.6 * hm).sum())
        if rows >= 2 and (B1[i, 3] - B1[i, 1]) >= 1.6 * hm and float((B2[F, 2] - B2[F, 0]).sum()) / max(B1[i, 2] - B1[i, 0], 1.0) / rows >= 0.5: keep1[i] = False; add.update(F.tolist())
    in2 = ins(c1, B2)
    for j in np.where((hh2 > 1.6 * w2) & (hh2 > 48))[0]:
        I = np.where(in2[j])[0]
        if len(I) and (w1[I] > 2.0 * w2[j]).any(): continue
        if len(I) == 1 and hh1[I[0]] >= 0.9 * hh2[j]: continue
        if len(I) or not in1[:, j].any(): keep1[I] = False; add.add(int(j))
    for j in np.where(~in1.any(0) & ~in2.any(1))[0]: add.add(int(j))
    return np.concatenate([Q1[keep1], Q2[sorted(add)]]).astype(np.float32) if add else Q1


def _find_stuck_cuts(g, q, min_band_h=6):
    """枠内に上下 2 段以上の横書き行が合体しているか判定し、(is_stuck, cut_ys_local, (x0, y0, x1, y1)) を返す。
    1px の極小行間・ディセンダ混入・長い明細行と短い右寄せ金額行の非対称合体にも対応する。"""
    x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)
    H_img, W_img = g.shape[:2]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(W_img, x1), min(H_img, y1)
    a = g[y0:y1, x0:x1]
    H, W = a.shape
    if H < max(14, 2 * min_band_h) or W < 12:
        return False, [], (x0, y0, x1, y1)
    # 縦書き列および横倒しページの縦長行(H > 2.4*W、または細幅縦長枠)は横方向の合体行ではないため即除外
    if H > 2.4 * W or (W < max(44, int(2.6 * max(min_band_h, 12))) and H > 1.6 * W):
        return False, [], (x0, y0, x1, y1)
    med = int(np.median(a))
    d = np.abs(a.astype(np.int16) - med)
    thr = max(24.0, 0.45 * float(np.percentile(d, 98)))
    ink = d > thr
    row = ink.mean(1)
    # 横4分割の最大密度で短い右寄せ金額行も捕捉
    if W >= 32:
        qs = np.array_split(ink, 4, axis=1)
        qmax = np.max([q_s.mean(1) for q_s in qs], axis=0)
    else:
        qmax = row
    eff = np.maximum(row, 0.70 * qmax)
    # 1文字幅の縦書き列は横分割しない
    if W < 2.15 * max(min_band_h, 12) and H > 1.6 * W:
        return False, [], (x0, y0, x1, y1)
    cuts = []
    y = min_band_h
    while y <= H - min_band_h:
        is_valley = (row[y] <= 0.025) or (row[y] <= 0.058 and y > 0 and y + 1 < H and row[y] <= 0.32 * max(eff[max(0, y - min_band_h):y].max(initial=0.0), 1e-6) and row[y] <= 0.32 * max(eff[y + 1:min(H, y + 1 + min_band_h)].max(initial=0.0), 1e-6))
        if not is_valley:
            y += 1; continue
        e = y + 1
        while e < H - min_band_h + 1 and ((row[e] <= 0.025) or (row[e] <= 0.058 and row[e] <= 1.25 * row[y] + 0.01)):
            e += 1
        prev_c = cuts[-1] if cuts else 0
        top_sl = eff[prev_c:y]
        bot_sl = eff[e:min(H, e + 2 * min_band_h + 4)]
        if (len(top_sl) >= min_band_h and len(bot_sl) >= min_band_h
                and float(top_sl.max()) >= 0.09 and float(bot_sl.max()) >= 0.09
                and int((top_sl > 0.03).sum()) >= max(4, int(0.45 * min_band_h))
                and int((bot_sl > 0.03).sum()) >= max(4, int(0.45 * min_band_h))):
            # 2px連続空白、または1px空白でも前後ピーク比が明確に低い谷を採用
            v_min = float(row[y:e].min())
            pk_min = min(float(top_sl.max()), float(bot_sl.max()))
            if (e - y >= 2) or (v_min <= 0.022 and pk_min >= 0.14) or (v_min <= 0.18 * pk_min and pk_min >= 0.18):
                cuts.append(int(y + np.argmin(row[y:e])))
                y = e + min_band_h - 1
                continue
        y = e
    return (len(cuts) >= 1), cuts, (x0, y0, x1, y1)


def _two_rows(g, q, lo=0.02, hi=0.08, part=0.14):
    """枠の中に、字の行が上下に 2 段以上あるか。"""
    ok, _, _ = _find_stuck_cuts(g, q, min_band_h=6)
    return ok


def need_second(g, Q):
    if len(Q) == 0: return None
    w = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); h = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
    if ((h > 1.6 * w) & (h > 48)).any(): return "vertical"
    return "stuck" if any(_two_rows(g, q) for q in Q[(h >= 24) & (w > 1.2 * h)]) else None


def second_local(det, g, Q, mx=64, max_frac=0.5, limit=None):
    if len(Q) == 0: return None
    H, W = g.shape; w = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); h = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); V = []; S = []
    for q in Q[(h > 1.6 * w) & (h > 48)]:
        r = [max(0, int(q[:, 0].min() - mx)), 0, min(W, int(np.ceil(q[:, 0].max() + mx))), H, [(q[:, 0].min(), q[:, 0].max())]]
        for o in V:
            if min(r[2], o[2]) - max(r[0], o[0]) > 0: o[0], o[2] = min(r[0], o[0]), max(r[2], o[2]); o[4] += r[4]; break
        else: V.append(r)
    c = (h >= 24) & (w > 1.5 * h); big = 1.5 * float(np.median(h))
    for q, hh in zip(Q[c], h[c]):
        if big <= hh < 72 or _two_rows(g, q): m = max(16.0, 0.5 * hh); b = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()); S.append(([max(0, int(b[0] - m)), max(0, int(b[1] - m)), min(W, int(np.ceil(b[2] + m))), min(H, int(np.ceil(b[3] + m)))], b))
    if not V and not S: return None
    R = [r[:4] for r in V] + [r for r, _ in S]
    if sum((r[2] - r[0]) * (r[3] - r[1]) for r in R) > max_frac * g.size: return "full"
    L = det.local(g, R, limit=limit); out = []
    for (_, _, _, _, X), Q2 in zip(V, L[:len(V)]):
        w2 = np.linalg.norm(Q2[:, 1] - Q2[:, 0], axis=1); h2 = np.linalg.norm(Q2[:, 3] - Q2[:, 0], axis=1); cx = Q2[:, :, 0].mean(1); ok = (h2 > 1.6 * w2) & (h2 > 48) & np.any([(cx >= a) & (cx <= b) for a, b in X], 0); out.append(Q2[ok])
    for (_, b), Q2 in zip(S, L[len(V):]):
        cx, cy = Q2[:, :, 0].mean(1), Q2[:, :, 1].mean(1); out.append(Q2[(cx >= b[0]) & (cx <= b[2]) & (cy >= b[1]) & (cy <= b[3])])
    return np.concatenate(out).astype(np.float32)


def _ink_height(g, bb):
    """枠 (x0, y0, x1, y1) の中の、インクのある行の範囲の高さ(画素)。インクが無ければ 0。"""
    x0, y0, x1, y1 = bb; a = g[y0:y1, x0:x1]
    if a.size == 0: return 0
    d = np.abs(a.astype(np.int16) - int(np.median(a))); ys = np.where((d > max(24.0, 0.45 * float(np.percentile(d, 98)))).any(1))[0]
    return int(ys[-1] - ys[0] + 1) if len(ys) else 0


def split_stuck(det, g, Q1, limit=None):
    """横書き 2 段以上の行がくっついている枠を局所 2 倍検出(極小 1px 行間時は射影谷フォールバック)で分割し、既存単独枠との IoU 重複も除去する。"""
    if len(Q1) == 0: return None
    H, W = g.shape; w = np.linalg.norm(Q1[:, 1] - Q1[:, 0], axis=1); h = np.linalg.norm(Q1[:, 3] - Q1[:, 0], axis=1)
    horiz_h = h[w >= 0.8 * h]
    base_h = float(np.percentile(horiz_h if len(horiz_h) >= 4 else h, 25))
    min_stuck_h = max(26.0, 1.42 * base_h) if len(Q1) >= 5 else 26.0
    min_band_h = max(7, int(round(0.38 * base_h))) if len(Q1) >= 5 else 7
    cand = []
    for i in np.where((h >= min_stuck_h) & ((w > 1.2 * h) | (w >= 32.0)))[0]:
        ok, cuts, bb_i = _find_stuck_cuts(g, Q1[int(i)], min_band_h=min_band_h)
        if ok and w[int(i)] <= 1.25 * h[int(i)] and len(Q1) >= 5 and _ink_height(g, bb_i) < 1.15 * base_h:
            continue
        if ok:
            cand.append((int(i), cuts, bb_i))
    if not cand: return None
    rects = []; bounds = []
    for i, cuts, _ in cand:
        q = Q1[i]; hh = float(h[i]); m = max(16.0, 0.5 * hh)
        b = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        rects.append([max(0, int(b[0] - m)), max(0, int(b[1] - m)), min(W, int(np.ceil(b[2] + m))), min(H, int(np.ceil(b[3] + m)))])
        bounds.append((i, b, cuts))
    loc_lim = min(int(limit), 1600) if limit is not None else None
    L = det.local(g, rects, up=2.0, limit=loc_lim); keep1 = np.ones(len(Q1), bool); added = []
    for (i, b, cuts), Q2 in zip(bounds, L):
        did_cnn = False
        if len(Q2) >= 2:
            cx, cy = Q2[:, :, 0].mean(1), Q2[:, :, 1].mean(1)
            F = np.where((cx >= b[0]) & (cx <= b[2]) & (cy >= b[1]) & (cy <= b[3]))[0]
            if len(F) >= 2:
                sub = Q2[F]; B2 = np.stack([sub[:, :, 0].min(1), sub[:, :, 1].min(1), sub[:, :, 0].max(1), sub[:, :, 1].max(1)], 1)
                hm = float(np.median(B2[:, 3] - B2[:, 1])); rows = 1 + int((np.diff(np.sort(cy[F])) > 0.55 * hm).sum())
                bw_orig = max(b[2] - b[0], 1.0)
                w2s = B2[:, 2] - B2[:, 0]
                if rows >= 2 and (b[3] - b[1]) >= 1.28 * hm and (float(w2s.max()) / bw_orig >= 0.36 or float(w2s.sum()) / bw_orig / rows >= 0.45):
                    keep1[i] = False; added.append(sub); did_cnn = True
        if not did_cnn and cuts:
            # 1px行間で CNN 核が分離しきれない場合は検証済み射影谷で直接分割
            ys_s = [b[1]] + [b[1] + float(c_y) for c_y in cuts] + [b[3]]
            pieces = []; phs = []
            for k_s in range(len(ys_s) - 1):
                ya, yb = ys_s[k_s], ys_s[k_s + 1]
                if yb - ya >= min_band_h:
                    pieces.append(np.array([[b[0], ya], [b[2], ya], [b[2], yb], [b[0], yb]], np.float32))
                    phs.append(yb - ya)
            bw_b = float(b[2] - b[0]); bh_b = max(1.0, float(b[3] - b[1]))
            # 横長の特大見出し(幅 >= 3*高さ & 高さ >= 56px)での部首端スライスのみ抑止し、正方形状の3段データ印(受領済/日付/氏名)の分割は妨げない
            is_wide_giant = (bh_b >= 56.0) and (bw_b >= 3.0 * bh_b)
            if len(pieces) >= 2 and (not is_wide_giant or max(phs) <= 2.15 * max(min(phs), 1.0)):
                keep1[i] = False; added.append(np.stack(pieces, 0))
    if not added: return None
    base_q = Q1[keep1]
    new_q = np.concatenate(added, 0).astype(np.float32)
    if len(new_q) > 1:
        bn = np.stack([new_q[:, :, 0].min(1), new_q[:, :, 1].min(1), new_q[:, :, 0].max(1), new_q[:, :, 1].max(1)], 1)
        an = np.maximum(1.0, (bn[:, 2] - bn[:, 0]) * (bn[:, 3] - bn[:, 1]))
        new_q = new_q[np.argsort(-an, kind="stable")]
    if len(base_q) or len(new_q):
        B_base = (
            [tuple(float(v) for v in row) for row in np.stack([base_q[:, :, 0].min(1), base_q[:, :, 1].min(1), base_q[:, :, 0].max(1), base_q[:, :, 1].max(1)], 1)]
            if len(base_q) else []
        )
        B_new_acc = []
        keep_new = []
        for nq in new_q:
            nx0, ny0, nx1, ny1 = float(nq[:, 0].min()), float(nq[:, 1].min()), float(nq[:, 0].max()), float(nq[:, 1].max())
            nw_q = max(1.0, nx1 - nx0); nh_q = max(1.0, ny1 - ny0)
            na = nw_q * nh_q
            dup = False
            for bx0, by0, bx1, by1 in B_base:
                iw = max(0.0, min(nx1, bx1) - max(nx0, bx0))
                ih = max(0.0, min(ny1, by1) - max(ny0, by0))
                if iw > 0.0 and ih > 0.0:
                    ba = max(1.0, (bx1 - bx0) * (by1 - by0))
                    if (iw * ih) / min(na, ba) >= 0.72:
                        dup = True
                        break
            if not dup:
                for bx0, by0, bx1, by1 in B_new_acc:
                    iw = max(0.0, min(nx1, bx1) - max(nx0, bx0))
                    ih = max(0.0, min(ny1, by1) - max(ny0, by0))
                    if iw > 0.0 and ih > 0.0:
                        ba = max(1.0, (bx1 - bx0) * (by1 - by0))
                        inter = iw * ih
                        if inter / max(1.0, na + ba - inter) >= 0.72:
                            dup = True
                            break
            if not dup:
                keep_new.append(nq)
                B_new_acc.append((nx0, ny0, nx1, ny1))
        if not keep_new:
            return base_q if len(base_q) < len(Q1) else None
        new_q = np.stack(keep_new, 0).astype(np.float32)
    return np.concatenate([base_q, new_q], 0).astype(np.float32)


def _u8_pct(arr, q):
    """uint8 小配列の線形補間パーセンタイルを高速算出する。"""
    v = np.sort(arr.ravel())
    n = v.size
    if n == 0:
        return 0.0
    idx = (q * 0.01) * (n - 1)
    lo = int(idx)
    hi = lo + 1 if lo + 1 < n else lo
    f = idx - lo
    return float(v[lo]) * (1.0 - f) + float(v[hi]) * f


def _has_vline_sep(g, gx0, gx1, gy0, gy1, ch):
    H, W = g.shape[:2]
    if gx1 > gx0 and gy1 - gy0 >= 8:
        strip = g[gy0:gy1, gx0:gx1]
        bg_s = _u8_pct(strip, 85)
        if float(((strip < bg_s - 26.0).mean(0)).max()) >= 0.78:
            return True
        ext_y = max(4, int(round(0.35 * ch)))
        ey0 = max(0, gy0 - ext_y)
        ey1 = min(H, gy1 + ext_y)
        if ey1 - ey0 >= gy1 - gy0 + 4:
            strip_ext = g[ey0:ey1, gx0:gx1]
            bg_ext = _u8_pct(strip_ext, 85)
            if float(((strip_ext < bg_ext - 10.0).mean(0)).max()) >= 0.76:
                return True
    return False


def _merge_quad_along_axis(q_host, q_sub):
    dx = float(q_host[1, 0] - q_host[0, 0])
    dy = float(q_host[1, 1] - q_host[0, 1])
    L = math.hypot(dx, dy)
    ux, uy = (dx / L, dy / L) if L > 1e-3 else (1.0, 0.0)
    vx, vy = -uy, ux
    pts = np.concatenate([q_host, q_sub], 0)
    us = pts[:, 0] * ux + pts[:, 1] * uy
    vs = pts[:, 0] * vx + pts[:, 1] * vy
    u0, u1 = float(us.min()), float(us.max())
    v0, v1 = float(vs.min()), float(vs.max())
    return np.array([
        [u0 * ux + v0 * vx, u0 * uy + v0 * vy],
        [u1 * ux + v0 * vx, u1 * uy + v0 * vy],
        [u1 * ux + v1 * vx, u1 * uy + v1 * vy],
        [u0 * ux + v1 * vx, u0 * uy + v1 * vy],
    ], np.float32)


def coalesce_inline_boxes(g, Q):
    """分離した先頭/末尾アイコン小枠を隣接水平行へ統合し、高密度ダンプ等の細切れ水平小枠も罫線跨ぎ無しで結合する。"""
    if len(Q) < 2:
        return Q
    H, W = g.shape[:2]
    B = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    bw = B[:, 2] - B[:, 0]; bh = B[:, 3] - B[:, 1]
    is_sq = (bw <= 72.0) & (bw >= 0.55 * bh) & (bw <= 2.15 * bh) & (bh >= 10.0)
    is_hl = (bw >= 2.0 * bh) & (bh >= 10.0)
    if is_sq.any() and is_hl.any():
        Q = Q.copy()
        absorbed = np.zeros(len(Q), bool)
        hl_idxs = np.where(is_hl)[0]
        B_hl = B[hl_idxs].copy()
        hh_hl = (B_hl[:, 3] - B_hl[:, 1]).copy()
        hcy_hl = (0.5 * (B_hl[:, 1] + B_hl[:, 3])).copy()
        for s in np.where(is_sq)[0]:
            s = int(s)
            sx0, sy0, sx1, sy1 = float(B[s, 0]), float(B[s, 1]), float(B[s, 2]), float(B[s, 3])
            sh = sy1 - sy0; scy = 0.5 * (sy0 + sy1)
            hr = sh / np.maximum(hh_hl, 1.0)
            mh = np.minimum(sh, hh_hl)
            g_lead = B_hl[:, 0] - sx1
            g_trail = sx0 - B_hl[:, 2]
            ok_lead = (g_lead >= -0.65 * mh) & (g_lead <= 0.58 * mh)
            ok_trail = (g_trail >= -0.65 * mh) & (g_trail <= 0.58 * mh)
            cand_pos = np.flatnonzero((hr >= 0.62) & (hr <= 1.55) & (np.abs(scy - hcy_hl) <= 0.30 * mh) & (ok_lead | ok_trail))
            if not len(cand_pos):
                continue
            cand_list = []
            for p_i in cand_pos.tolist():
                c_g = []
                if ok_lead[p_i]: c_g.append(float(g_lead[p_i]))
                if ok_trail[p_i]: c_g.append(float(g_trail[p_i]))
                gap = min(c_g, key=abs)
                cand_list.append((abs(gap), p_i, gap, gap == g_lead[p_i]))
            cand_list.sort(key=lambda z: (z[0], z[1]))
            best_pos = None
            for _, p_i, gap, is_lead in cand_list:
                hx0, hy0, hx1, hy1 = float(B_hl[p_i, 0]), float(B_hl[p_i, 1]), float(B_hl[p_i, 2]), float(B_hl[p_i, 3])
                hh = float(hh_hl[p_i])
                e0 = min(sx1, hx0) if is_lead else min(hx1, sx0)
                e1 = max(sx1, hx0) if is_lead else max(hx1, sx0)
                gx0 = max(0, int(math.floor(e0)) - 2)
                gx1 = min(W, int(math.ceil(e1)) + 2)
                gy0 = max(0, int(math.floor(min(sy0, hy0))))
                gy1 = min(H, int(math.ceil(max(sy1, hy1))))
                if _has_vline_sep(g, gx0, gx1, gy0, gy1, hh):
                    continue
                if gap >= -2.0:
                    ax0, ay0, ax1, ay1 = max(0, int(sx0)), max(0, int(sy0)), min(W, int(math.ceil(sx1))), min(H, int(math.ceil(sy1)))
                    bx0, by0, bx1, by1 = max(0, int(hx0)), max(0, int(hy0)), min(W, int(math.ceil(hx1))), min(H, int(math.ceil(hy1)))
                    if ax1 - ax0 >= 4 and ay1 - ay0 >= 4 and bx1 - bx0 >= 4 and by1 - by0 >= 4:
                        bga = _u8_pct(g[ay0:ay1, ax0:ax1], 78)
                        bgb = _u8_pct(g[by0:by1, bx0:bx1], 78)
                        if abs(bga - bgb) >= 10.0:
                            continue
                best_pos = p_i; break
            if best_pos is not None:
                best_h = int(hl_idxs[best_pos])
                merged_q = _merge_quad_along_axis(Q[best_h], Q[s])
                Q[best_h] = merged_q
                nb = [float(merged_q[:, 0].min()), float(merged_q[:, 1].min()), float(merged_q[:, 0].max()), float(merged_q[:, 1].max())]
                B[best_h] = nb; B_hl[best_pos] = nb
                hh_hl[best_pos] = nb[3] - nb[1]
                hcy_hl[best_pos] = 0.5 * (nb[1] + nb[3])
                absorbed[s] = True
        if absorbed.any():
            Q = Q[~absorbed]
            if len(Q) < 2:
                return Q
            B = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
            bw = B[:, 2] - B[:, 0]; bh = B[:, 3] - B[:, 1]

    is_horiz = (bw >= 0.75 * bh) & (bh >= 8.0)
    # 細切れ枠が多くない通常ページでは枠形状を一切変えない(既存回帰ゼロ保証)
    short_cnt = int(((bw < 3.2 * bh) & is_horiz).sum())
    if len(Q) < 90 and short_cnt < 18:
        return Q
    bx0_a = B[:, 0]; by0_a = B[:, 1]; bx1_a = B[:, 2]; by1_a = B[:, 3]
    cy_a = 0.5 * (by0_a + by1_a)
    horiz_idxs = np.flatnonzero(is_horiz)
    h_ord = np.argsort(cy_a[horiz_idxs], kind="stable")
    h_sorted = horiz_idxs[h_ord]
    h_cy_vals = cy_a[h_sorted]
    lo_all = np.searchsorted(h_cy_vals, cy_a - 0.32 * bh - 1e-5, side="left")
    hi_all = np.searchsorted(h_cy_vals, cy_a + 0.32 * bh + 1e-5, side="right")
    order_i = np.argsort(bx0_a, kind="stable")
    used = np.zeros(len(Q), bool)
    out = []
    for idx_a in order_i:
        i = int(idx_a)
        if used[i]:
            continue
        if not is_horiz[i]:
            used[i] = True; out.append(Q[i]); continue
        used[i] = True
        cx0, cy0, cx1, cy1 = float(bx0_a[i]), float(by0_a[i]), float(bx1_a[i]), float(by1_a[i])
        ch = cy1 - cy0; cy_i = 0.5 * (cy0 + cy1)
        # Y帯インデックスから同じ行の右側隣接候補のみを抽出
        sl = h_sorted[int(lo_all[i]):int(hi_all[i])]
        cands = []
        if len(sl):
            bh_sl = bh[sl]
            m_ok = (~used[sl]) & (np.abs(cy_i - cy_a[sl]) <= 0.32 * np.minimum(ch, bh_sl)) & (bh_sl >= 0.68 * max(ch, 1.0)) & (bh_sl <= 1.45 * max(ch, 1.0))
            if m_ok.any():
                sl_ok = sl[m_ok]
                gaps0 = bx0_a[sl_ok] - cx1
                if ((gaps0 >= -0.65 * ch) & (gaps0 <= 0.85 * ch)).any():
                    if len(sl_ok) > 1:
                        sl_ok = np.sort(sl_ok)
                        cands = sl_ok[np.argsort(bx0_a[sl_ok], kind="stable")].tolist()
                    else:
                        cands = sl_ok.tolist()
        merged = False
        bga_cache = None
        for j in cands:
            jx0, jy0, jx1, jy1 = float(bx0_a[j]), float(by0_a[j]), float(bx1_a[j]), float(by1_a[j])
            gap = jx0 - cx1
            if gap < -0.65 * ch or gap > 0.85 * ch:
                if gap > 0.85 * ch:
                    break
                continue
            max_span = 72.0 * ch if gap <= 0.25 * ch else 48.0 * ch
            if (max(cx1, jx1) - min(cx0, jx0)) > max_span:
                break
            # 間隙に表の縦罫線(淡色グレー細線を含む)またはセル背景塗りの段差があれば別セルなので結合しない
            gx0 = max(0, int(math.floor(min(cx1, jx0))) - 2)
            gx1 = min(W, int(math.ceil(max(cx1, jx0))) + 2)
            gy0 = max(0, int(math.floor(min(cy0, jy0))))
            gy1 = min(H, int(math.ceil(max(cy1, jy1))))
            if _has_vline_sep(g, gx0, gx1, gy0, gy1, ch):
                continue
            if gap >= -2.0:
                ax0, ay0, ax1, ay1 = max(0, int(cx0)), max(0, int(cy0)), min(W, int(math.ceil(cx1))), min(H, int(math.ceil(cy1)))
                bx0, by0, bx1, by1 = max(0, int(jx0)), max(0, int(jy0)), min(W, int(math.ceil(jx1))), min(H, int(math.ceil(jy1)))
                if ax1 - ax0 >= 4 and ay1 - ay0 >= 4 and bx1 - bx0 >= 4 and by1 - by0 >= 4:
                    if bga_cache is None:
                        bga_cache = _u8_pct(g[ay0:ay1, ax0:ax1], 78)
                    bgb = _u8_pct(g[by0:by1, bx0:bx1], 78)
                    if abs(bga_cache - bgb) >= 10.0:
                        continue
            cx0, cy0 = min(cx0, jx0), min(cy0, jy0)
            cx1, cy1 = max(cx1, jx1), max(cy1, jy1)
            ch = cy1 - cy0
            bga_cache = None
            used[j] = True; merged = True
        if merged:
            out.append(np.array([[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]], np.float32))
        else:
            out.append(Q[i])
    return np.stack(out, 0).astype(np.float32) if out else Q


def merge_vertical_fragments(g, Q):
    """余白90度回転シリアルや縦書き見出しが同一 X 帯で複数の小枠に縦分裂した際、間に横罫線が無いことを確認して1本の縦長枠に統合する。"""
    if len(Q) < 2:
        return Q
    H, W = g.shape[:2]
    B = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    bw = B[:, 2] - B[:, 0]; bh = B[:, 3] - B[:, 1]
    # 単字正方〜縦長断片(<= 60px & bw <= 1.22*bh)のみを対象にし、横書き2〜3文字の表セルや短語の誤った縦結合を防ぐ
    elig = (bw <= 60.0) & (bw <= 1.22 * bh)
    if int(elig.sum()) < 2:
        return Q
    cxs = 0.5 * (B[:, 0] + B[:, 2])
    cys = 0.5 * (B[:, 1] + B[:, 3])
    is_hcell = bw >= 1.15 * bh
    is_hline = bw >= 2.0 * bh
    hcell_idxs = np.flatnonzero(is_hcell)
    hline_idxs = np.flatnonzero(is_hline)
    row_flanked = np.zeros(len(Q), bool)
    if len(hcell_idxs) or len(hline_idxs):
        hc_ord = np.argsort(cys[hcell_idxs], kind="stable")
        hc_sorted = hcell_idxs[hc_ord]; hc_cy = cys[hc_sorted]
        hl_ord = np.argsort(cys[hline_idxs], kind="stable")
        hl_sorted = hline_idxs[hl_ord]; hl_cy = cys[hl_sorted]
        for idx_e in np.where(elig)[0]:
            ie = int(idx_e)
            he = max(float(bh[ie]), 8.0)
            cy_e = float(cys[ie])
            if len(hc_sorted):
                l0 = int(np.searchsorted(hc_cy, cy_e - 0.45 * he - 1e-5, side="left"))
                l1 = int(np.searchsorted(hc_cy, cy_e + 0.45 * he + 1e-5, side="right"))
                sub_hc = hc_sorted[l0:l1]
                sub_hc = sub_hc[sub_hc != ie]
                if len(sub_hc) >= 2:
                    has_l = bool(((B[sub_hc, 2] <= B[ie, 0] + 0.5 * he) & (B[ie, 0] - B[sub_hc, 2] <= 8.5 * he)).any())
                    has_r = bool(((B[sub_hc, 0] >= B[ie, 2] - 0.5 * he) & (B[sub_hc, 0] - B[ie, 2] <= 8.5 * he)).any())
                    if has_l and has_r:
                        row_flanked[ie] = True
                        continue
            if len(hl_sorted):
                l0 = int(np.searchsorted(hl_cy, cy_e - 0.38 * he - 1e-5, side="left"))
                l1 = int(np.searchsorted(hl_cy, cy_e + 0.38 * he + 1e-5, side="right"))
                sub_hl = hl_sorted[l0:l1]
                sub_hl = sub_hl[sub_hl != ie]
                if len(sub_hl):
                    gl = B[ie, 0] - B[sub_hl, 2]
                    gr = B[sub_hl, 0] - B[ie, 2]
                    if bool((((gl >= -0.65 * he) & (gl <= 1.60 * he)) | ((gr >= -0.65 * he) & (gr <= 1.60 * he))).any()):
                        row_flanked[ie] = True
    elig = elig & (~row_flanked)
    if int(elig.sum()) < 2:
        return Q
    idxs = np.where(elig)[0].tolist()
    idxs.sort(key=lambda i: float(B[i, 1]))
    used = set()
    keep_mask = np.ones(len(Q), bool)
    added = []
    for pos_a, i in enumerate(idxs):
        if i in used:
            continue
        grp = [i]
        gx0, gy0, gx1, gy1 = float(B[i, 0]), float(B[i, 1]), float(B[i, 2]), float(B[i, 3])
        gw = gx1 - gx0
        max_w_cap = max(gw, 60.0) * 1.35 * 1.65
        for j in idxs[pos_a + 1:]:
            if j in used:
                continue
            jx0, jy0, jx1, jy1 = float(B[j, 0]), float(B[j, 1]), float(B[j, 2]), float(B[j, 3])
            v_gap = jy0 - gy1
            if v_gap > max_w_cap:
                break
            jw = jx1 - jx0
            ov_x = min(gx1, jx1) - max(gx0, jx0)
            if ov_x < 0.65 * min(gw, jw) or max(gw, jw) > 1.55 * min(gw, jw):
                continue
            if abs(0.5 * (jx0 + jx1) - 0.5 * (gx0 + gx1)) > 0.38 * max(gw, jw):
                continue
            gh_cur = gy1 - gy0
            jh_cur = jy1 - jy0
            max_v_gap = (0.55 if (gh_cur < 1.25 * gw and jh_cur < 1.25 * jw) else 1.35) * max(gw, jw)
            if v_gap < -0.45 * min(gh_cur, jh_cur) or v_gap > max_v_gap:
                continue
            # 境界に表の横罫線(淡色グレー細線を含む)があれば別セルなので統合しない
            sy0 = max(0, int(math.floor(min(gy1, jy0))) - 2)
            sy1 = min(H, int(math.ceil(max(gy1, jy0))) + 2)
            sx0 = max(0, int(math.floor(min(gx0, jx0))) - 4)
            sx1 = min(W, int(math.ceil(max(gx1, jx1))) + 4)
            if sy1 > sy0 and sx1 - sx0 >= 10:
                strip = g[sy0:sy1, sx0:sx1]
                bg_s = float(np.percentile(strip, 85))
                if float(((strip < bg_s - 26.0).mean(1)).max()) >= 0.78:
                    continue
                ext_x = max(8, int(round(0.75 * max(gw, jw))))
                ex0 = max(0, int(math.floor(min(gx0, jx0))) - ext_x)
                ex1 = min(W, int(math.ceil(max(gx1, jx1))) + ext_x)
                ey0 = max(0, sy0 - 4)
                ey1 = min(H, sy1 + 4)
                if ex1 - ex0 >= 16 and ey1 - ey0 >= sy1 - sy0 + 4:
                    block = g[ey0:ey1, ex0:ex1]
                    bg_col = np.percentile(block, 82, axis=0)
                    sub_b = g[sy0:sy1, ex0:ex1]
                    if float(((sub_b < (bg_col[None, :] - 9.0)).mean(1)).max()) >= 0.76:
                        continue
            grp.append(j)
            gx0, gy0 = min(gx0, jx0), min(gy0, jy0)
            gx1, gy1 = max(gx1, jx1), max(gy1, jy1)
            gw = gx1 - gx0
        has_tall_piece = any(float(bh[gi]) >= 1.45 * max(float(bw[gi]), 1.0) for gi in grp)
        if (len(grp) >= 3 or (len(grp) == 2 and has_tall_piece)) and (gy1 - gy0) > 2.0 * (gx1 - gx0) and (gy1 - gy0) > 54.0:
            used.update(grp)
            for gi in grp:
                keep_mask[gi] = False
            added.append(np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]], np.float32))
    if not added:
        return Q
    return np.concatenate([Q[keep_mask], np.stack(added, 0)], 0).astype(np.float32)


def quad_overlap_metrics(qa, qb, tall=False):
    """傾斜スキャンでも上下隣接行が AABB で誤重複しないよう、重なり区間の中点における局所上端・下端(縦枠は左端・右端)補間で重なり量を算出する。"""
    if not tall:
        xa0 = min(float(qa[0][0]), float(qa[3][0])); xa1 = max(float(qa[1][0]), float(qa[2][0]))
        xb0 = min(float(qb[0][0]), float(qb[3][0])); xb1 = max(float(qb[1][0]), float(qb[2][0]))
        iw = min(xa1, xb1) - max(xa0, xb0)
        if iw <= 0.0:
            return None
        xm = 0.5 * (max(xa0, xb0) + min(xa1, xb1))
        ta = min(1.0, max(0.0, (xm - float(qa[0][0])) / max(float(qa[1][0]) - float(qa[0][0]), 1.0)))
        ya0 = float(qa[0][1]) + ta * (float(qa[1][1]) - float(qa[0][1]))
        ya1 = float(qa[3][1]) + ta * (float(qa[2][1]) - float(qa[3][1]))
        if ya1 < ya0:
            ya0, ya1 = ya1, ya0
        tb = min(1.0, max(0.0, (xm - float(qb[0][0])) / max(float(qb[1][0]) - float(qb[0][0]), 1.0)))
        yb0 = float(qb[0][1]) + tb * (float(qb[1][1]) - float(qb[0][1]))
        yb1 = float(qb[3][1]) + tb * (float(qb[2][1]) - float(qb[3][1]))
        if yb1 < yb0:
            yb0, yb1 = yb1, yb0
        ih = min(ya1, yb1) - max(ya0, yb0)
        if ih <= 0.0:
            return None
        ha = max(1.0, ya1 - ya0); hb = max(1.0, yb1 - yb0)
        aa = max(1.0, (xa1 - xa0) * ha); ab = max(1.0, (xb1 - xb0) * hb)
        return iw, ih, iw * ih, aa, ab, ha, hb, abs(0.5 * (ya0 + ya1) - 0.5 * (yb0 + yb1))
    ya0 = min(float(qa[0][1]), float(qa[1][1])); ya1 = max(float(qa[2][1]), float(qa[3][1]))
    yb0 = min(float(qb[0][1]), float(qb[1][1])); yb1 = max(float(qb[2][1]), float(qb[3][1]))
    ih = min(ya1, yb1) - max(ya0, yb0)
    if ih <= 0.0:
        return None
    ym = 0.5 * (max(ya0, yb0) + min(ya1, yb1))
    ta = min(1.0, max(0.0, (ym - float(qa[0][1])) / max(float(qa[3][1]) - float(qa[0][1]), 1.0)))
    xa0 = float(qa[0][0]) + ta * (float(qa[3][0]) - float(qa[0][0]))
    xa1 = float(qa[1][0]) + ta * (float(qa[2][0]) - float(qa[1][0]))
    if xa1 < xa0:
        xa0, xa1 = xa1, xa0
    tb = min(1.0, max(0.0, (ym - float(qb[0][1])) / max(float(qb[3][1]) - float(qb[0][1]), 1.0)))
    xb0 = float(qb[0][0]) + tb * (float(qb[3][0]) - float(qb[0][0]))
    xb1 = float(qb[1][0]) + tb * (float(qb[2][0]) - float(qb[1][0]))
    if xb1 < xb0:
        xb0, xb1 = xb1, xb0
    iw = min(xa1, xb1) - max(xa0, xb0)
    if iw <= 0.0:
        return None
    wa = max(1.0, xa1 - xa0); wb = max(1.0, xb1 - xb0)
    aa = max(1.0, (ya1 - ya0) * wa); ab = max(1.0, (yb1 - yb0) * wb)
    return iw, ih, iw * ih, aa, ab, wa, wb, abs(0.5 * (xa0 + xa1) - 0.5 * (xb0 + xb1))


def dedup_detected_boxes(Q):
    """認識(crop)前はほぼ完全一致の重複枠(IoU >= 0.85)のみを統合する。
    外側の膨張ノイズ枠が内側のタイトな正しい文字枠を認識前に潰さないよう、包含・部分重複の判定は主認識の確信度算出後に行う。"""
    n = len(Q)
    if n < 2:
        return Q
    B = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)
    bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
    tall = (bh > 1.6 * bw) & (bh > 48.0)
    kept = []
    for i in range(n):
        ti = bool(tall[i])
        x0, y0, x1, y1 = float(B[i, 0]), float(B[i, 1]), float(B[i, 2]), float(B[i, 3])
        dup = False
        for k in kept:
            if bool(tall[k]) != ti:
                continue
            if x1 <= float(B[k, 0]) or float(B[k, 2]) <= x0 or y1 <= float(B[k, 1]) or float(B[k, 3]) <= y0:
                continue
            m = quad_overlap_metrics(Q[i], Q[k], tall=ti)
            if m is None:
                continue
            _, _, inter, ai, ak, _, _, _ = m
            if inter / max(1.0, ai + ak - inter) >= 0.85:
                dup = True
                break
        if not dup:
            kept.append(i)
    if len(kept) == n:
        return Q
    return Q[kept]


class PPDet:
    """比較用: PP-OCRv5 の検出(rapidocr)。"""
    def __init__(self, threads=4, limit=1280):
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import OCRVersion, ModelType
        self.eng = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.use_rec": False, "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE, "EngineConfig.onnxruntime.intra_op_num_threads": threads, **({"Det.limit_side_len": limit, "Det.limit_type": "max"} if limit else {})})

    def __call__(self, bgr): res = self.eng(bgr, use_det=True, use_cls=False, use_rec=False); return np.zeros((0, 4, 2), np.float32) if res.boxes is None else np.asarray(res.boxes, np.float32)


# ---------- 行の切り抜き・前処理 ----------
TRIM = os.environ.get("TRIM") == "1"


def tidy(a):
    """上下の端にある罫線と左右の端の縦線を消す。"""
    h, w = a.shape
    if h < 10 or w < 10: return a
    thr = min(cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], 200); b = a < thr
    if not b.any() or b.all(): return a
    k = max(1, int(0.3 * h)); rows = (b.mean(1) > 0.75) & b[:, :2].any(1) & b[:, -2:].any(1); rows[k:h - k] = False
    if w >= int(1.6 * h):
        k2 = max(1, int(0.15 * w)); cols = (b.mean(0) > 0.92) & b[:2].any(0) & b[-2:].any(0); cols[k2:w - k2] = False
    else:
        cols = np.zeros(w, bool)
    if rows.any() or cols.any():
        bg = int(np.median(a[~b])); a = a.copy()
        if rows.any(): rows = np.convolve(rows, np.ones(3), "same") > 0; a[rows] = bg; b[rows] = False
        if cols.any(): cols = np.convolve(cols, np.ones(3), "same") > 0; a[:, cols] = bg; b[:, cols] = False
    if not TRIM: return a
    r = b.sum(1); idx = np.where(r > 0)[0]
    if len(idx) == 0: return a
    gap = max(1, int(0.15 * h)); runs = []; s = p = idx[0]
    for y in idx[1:]:
        if y - p > gap: runs.append((s, p)); s = y
        p = y
    runs.append((s, p)); y0, y1 = max(runs, key=lambda q: r[q[0]:q[1] + 1].sum()); m = max(1, int(0.12 * (y1 - y0 + 1))); cx = np.where(b[y0:y1 + 1].any(0))[0]
    if len(cx) == 0 or y1 - y0 < 4: return a
    mx = max(2, int(0.25 * (y1 - y0 + 1))); out = a[max(0, y0 - m):min(h, y1 + m + 1), max(0, cx[0] - mx):min(w, cx[-1] + mx + 1)]
    return out if out.shape[0] >= 6 and out.shape[1] >= 6 else a


def _detect_paper_homography(bgr_or_gray):
    """外周3辺以上に暗い机・黒背景が写り込んだスマホ斜め撮影画像で、白紙四角形の台形歪みを射影補正する。
    通常のスキャン画像では一切発火しない。→ (warped_bgr, H_inv) または (None, None)。"""
    H, W = bgr_or_gray.shape[:2]
    if H < 320 or W < 320:
        return None, None
    g = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY) if bgr_or_gray.ndim == 3 else bgr_or_gray
    f = min(1.0, 400.0 / max(H, W))
    sw, sh = max(32, int(round(W * f))), max(32, int(round(H * f)))
    gs = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
    core = gs[sh // 5:sh - sh // 5, sw // 5:sw - sw // 5]
    if core.size < 64:
        return None, None
    paper_v = float(np.percentile(core, 78))
    if paper_v < 145.0:
        return None, None
    bd = max(3, int(round(0.025 * min(sw, sh))))
    borders = [gs[:bd, :], gs[sh - bd:, :], gs[:, :bd], gs[:, sw - bd:]]
    dark_meds = [float(np.median(b_s)) for b_s in borders if float(np.median(b_s)) < paper_v - 58.0]
    if len(dark_meds) < 3:
        return None, None
    b_med = float(np.median(dark_meds))
    thr = max(58.0, min(paper_v - 55.0, b_med + 0.35 * (paper_v - b_med)))
    mask = (cv2.GaussianBlur(gs, (5, 5), 0) >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c_big = max(cnts, key=cv2.contourArea)
    area_r = float(cv2.contourArea(c_big)) / float(sw * sh)
    if area_r < 0.22 or area_r > 0.96:
        return None, None
    hull = cv2.convexHull(c_big)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.015, 0.025, 0.04, 0.06):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32) / f
            break
    if quad is None:
        return None, None
    quad = order(quad)
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_lft = float(np.linalg.norm(quad[3] - quad[0]))
    h_rgt = float(np.linalg.norm(quad[2] - quad[1]))
    ow = int(round(max(w_top, w_bot)))
    oh = int(round(max(h_lft, h_rgt)))
    if ow < 160 or oh < 160:
        return None, None
    # 台形収束または傾きが実質的に存在するときのみ射影補正
    keystone = abs(w_top - w_bot) / max(w_top, w_bot, 1.0) + abs(h_lft - h_rgt) / max(h_lft, h_rgt, 1.0)
    if keystone < 0.025 and area_r > 0.88:
        return None, None
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    Minv = cv2.getPerspectiveTransform(dst, quad)
    warped = cv2.warpPerspective(bgr_or_gray, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, Minv


def preprocess_page_gray(g, bgr=None):
    """ページ単位の劣化適応補正:
      (1) 完全2値(1-bit FAX)画像の1px走査線欠損ブリッジ
      (2) 両面裏写り(光学濃度が明確な二峰性を持つページのみ)のゴースト抑制
      (3) 強い片側照明影グラデーション(紙面背景包絡線 p90>=208 & p10<=136)の平坦化"""
    H, W = g.shape[:2]
    if H < 64 or W < 64:
        return g
    out = g
    # (1) 1-bit Bilevel FAX scanline 1px dropout bridge (256階調ヒストグラムで全画素ブール配列確保を回避)
    hist_g = cv2.calcHist([out], [0], None, [256], [0, 256]).ravel()
    tot_px = float(W * H)
    non_bg_cnt = float(hist_g[:238].sum())
    mid_cnt = float(hist_g[25:231].sum()) if non_bg_cnt > 0 else 0.0
    if non_bg_cnt > 0 and (mid_cnt / tot_px) <= 0.015 and (mid_cnt / non_bg_cnt) <= 0.12:
        dark_frac = float(hist_g[:129].sum()) / tot_px
        if 0.002 <= dark_frac <= 0.25:
            b = out <= 128
            # 上下または左右の両隣が黒画素の 1px 白抜けのみ埋める
            fill_v = (~b[1:-1, :]) & b[:-2, :] & b[2:, :]
            fill_h = (~b[:, 1:-1]) & b[:, :-2] & b[:, 2:]
            if fill_v.any() or fill_h.any():
                b2 = b.copy()
                b2[1:-1, :] |= fill_v
                b2[:, 1:-1] |= fill_h
                out = np.where(b2, np.uint8(0), np.uint8(255))
        return out

    # 背景包絡線 (1/8 縮小モルフォロジー CLOSE + ガウシアン)
    f_env = min(0.25, 320.0 / max(H, W))
    ew, eh = max(16, int(round(W * f_env))), max(16, int(round(H * f_env)))
    gs = cv2.resize(out, (ew, eh), interpolation=cv2.INTER_AREA)
    env_s = cv2.GaussianBlur(cv2.morphologyEx(gs, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), (0, 0), 2.5)
    core_e = env_s[eh // 8:eh - eh // 8, ew // 8:ew - ew // 8]
    flattened = False
    if core_e.size >= 32:
        p10, p90 = float(np.percentile(core_e, 10)), float(np.percentile(core_e, 90))
        # (3) 強い片側照明影グラデーション平坦化 (輝度 240 → 85 等)。白紙上の離散的な濃色/有彩色カードは平坦化しない
        if p90 >= 208.0 and 45.0 <= p10 <= 136.0 and (p90 - p10) >= 75.0:
            mid_env = float(((core_e > p10 + 22.0) & (core_e < p90 - 22.0)).mean())
            dark_sat_ok = True
            if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == out.shape[:2]:
                cs_e = cv2.resize(bgr, (ew, eh), interpolation=cv2.INTER_AREA)
                cb_e, cg_e, cr_e = cv2.split(cs_e)
                sat_e = cv2.subtract(cv2.max(cv2.max(cb_e, cg_e), cr_e), cv2.min(cv2.min(cb_e, cg_e), cr_e))
                core_sat = sat_e[eh // 8:eh - eh // 8, ew // 8:ew - ew // 8]
                dark_m = core_e <= (p10 + 16.0)
                if dark_m.any() and float(core_sat[dark_m].mean()) >= 30.0:
                    dark_sat_ok = False
            if mid_env >= 0.20 and dark_sat_ok:
                bg_full = cv2.resize(env_s, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                out = np.clip(out.astype(np.float32) * 246.0 / np.maximum(bg_full, 45.0), 0, 255).astype(np.uint8)
                flattened = True

    # (2) 両面印刷の裏写り抑制 (表面濃文字 d>=0.52 と裏写り薄文字 0.11<=d<=0.27 の明確な二峰性がある場合のみ)
    # 通常の黒文字ページでは INTER_AREA 縮小の平均化で濃文字が中間濃度に薄まるため、最小値保持縮小(3x3 erode)でピーク中間濃度ゴーストの有無を事前判定する
    csum_h = np.cumsum(cv2.calcHist([out], [0], None, [256], [0, 256]).ravel() if flattened else hist_g)
    paper_p = float(np.searchsorted(csum_h, 0.82 * float(csum_h[-1])))
    has_mid_ghost = False
    if paper_p >= 215.0:
        env_f = np.maximum(env_s.astype(np.float32), 60.0)
        od_pre = (env_s.astype(np.float32) - gs.astype(np.float32)) / env_f
        if float(((od_pre >= 0.09) & (od_pre <= 0.30)).mean()) >= 0.0045:
            out_half = out[::2, ::2]
            gs_pk_pre = cv2.resize(cv2.erode(out_half, np.ones((3, 3), np.uint8)), (ew, eh), interpolation=cv2.INTER_AREA)
            od_pk_pre = (env_s.astype(np.float32) - gs_pk_pre.astype(np.float32)) / env_f
            has_mid_ghost = float(((od_pk_pre >= 0.10) & (od_pk_pre <= 0.31)).mean()) >= 0.0020
    if has_mid_ghost:
        f_b = min(1.0, 1200.0 / max(H, W))
        bw_s, bh_s = max(32, int(round(W * f_b))), max(32, int(round(H * f_b)))
        gb = cv2.resize(out, (bw_s, bh_s), interpolation=cv2.INTER_AREA) if f_b < 1.0 else out
        bg_loc = (
            cv2.GaussianBlur(cv2.morphologyEx(gb, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)), (0, 0), 3.0).astype(np.float32)
            if flattened
            else cv2.resize(env_s, (bw_s, bh_s), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        )
        inv_bg = np.float32(1.0) / np.maximum(bg_loc, 60.0)
        od = (bg_loc - gb.astype(np.float32)) * inv_bg
        fg_all = (od >= 0.11).astype(np.uint8)
        n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(fg_all, connectivity=8)
        if n_cc >= 25:
            lim_cc = min(n_cc, 1500)
            sub_st = st_cc[1:lim_cc]
            valid_cc = (sub_st[:, 4] >= 6) & (sub_st[:, 4] <= 2500) & (sub_st[:, 2] >= 3) & (sub_st[:, 2] <= 160) & (sub_st[:, 3] >= 3) & (sub_st[:, 3] <= 160)
            v_ids = np.flatnonzero(valid_cc) + 1
            if len(v_ids) >= 24:
                # gb_pk <= gb より od_pk >= od が全画素で成り立つため、max(od) > 0.28 の成分は max(od_pk) <= 0.28 になり得ない。
                # 先に od 上で <= 0.28 の候補成分数が 12 個以上あるかを確認し、通常の黒文字ページでの原寸 erode を省略する。
                peaks_od = np.array([
                    float(od[st_cc[k, 1]:st_cc[k, 1] + st_cc[k, 3], st_cc[k, 0]:st_cc[k, 0] + st_cc[k, 2]][
                        lab_cc[st_cc[k, 1]:st_cc[k, 1] + st_cc[k, 3], st_cc[k, 0]:st_cc[k, 0] + st_cc[k, 2]] == k
                    ].max())
                    for k in v_ids
                ], np.float32)
                if int((peaks_od <= 0.28).sum()) >= 12:
                    # 縮小時の INTER_AREA 平均化で極小文字(3.8〜7pt)の細線が薄まり裏写りゴースト帯(0.12..0.28)へ誤分類されるのを防ぐため、ピーク濃度計測には 2x2 最小値保持縮小を使う
                    if f_b < 0.85:
                        gb_pk = cv2.resize(cv2.erode(out, np.ones((2, 2), np.uint8)), (bw_s, bh_s), interpolation=cv2.INTER_AREA)
                        od_pk = (bg_loc - gb_pk.astype(np.float32)) * inv_bg
                        pk_a = np.array([
                            float(od_pk[st_cc[k, 1]:st_cc[k, 1] + st_cc[k, 3], st_cc[k, 0]:st_cc[k, 0] + st_cc[k, 2]][
                                lab_cc[st_cc[k, 1]:st_cc[k, 1] + st_cc[k, 3], st_cc[k, 0]:st_cc[k, 0] + st_cc[k, 2]] == k
                            ].max())
                            for k in v_ids
                        ], np.float32)
                    else:
                        pk_a = peaks_od
                    n_ghost = int(((pk_a >= 0.12) & (pk_a <= 0.28)).sum())
                    n_mid = int(((pk_a > 0.29) & (pk_a < 0.47)).sum())
                    n_front = int((pk_a >= 0.50).sum())
                    if n_front >= 10 and n_ghost >= 12 and n_mid <= max(2, int(0.10 * (n_front + n_ghost))):
                        # 二峰性裏写り確定: 表面濃インクと彩度画素の 5px ハローを保護し、低濃度ゴースト画素を紙色へ引き上げる
                        bg_f = cv2.resize(bg_loc, (W, H), interpolation=cv2.INTER_LINEAR) if f_b < 1.0 else bg_loc
                        od_f = (bg_f - out.astype(np.float32)) / np.maximum(bg_f, 60.0)
                        grad3 = cv2.subtract(cv2.dilate(out, np.ones((3, 3), np.uint8)), cv2.erode(out, np.ones((3, 3), np.uint8)))
                        keep_core = ((od_f >= 0.34) | ((od_f >= 0.13) & (grad3 >= 42))).astype(np.uint8)
                        if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == out.shape[:2]:
                            bb, bg_, br = cv2.split(bgr)
                            sat_f = cv2.subtract(cv2.max(cv2.max(bb, bg_), br), cv2.min(cv2.min(bb, bg_), br))
                            keep_core |= (sat_f >= 32).astype(np.uint8)
                        halo = cv2.dilate(keep_core, np.ones((9, 9), np.uint8)) > 0
                        ghost = (od_f > 0.04) & (od_f < 0.31) & (~halo)
                        if ghost.any():
                            out = out.copy()
                            out[ghost] = np.clip(bg_f[ghost], 0, 255).astype(np.uint8)
    return out


def _adaptive_dense_and_aspect_limits(g, base_det_limit, base_tf_long):
    """ページの縦横比・解像度・3×2局所タイルの小文字密度から、最適な (det_limit, tf_long) を算出する。"""
    H, W = g.shape[:2]
    det_lim = int(base_det_limit)
    tf_lim = int(base_tf_long)
    m_max = max(H, W)
    m_min = max(1, min(H, W))
    asp = m_max / float(m_min)

    # (A) 横長・縦長ページ (1.65:1 以上の横長管理台帳〜12:1 パノラマ、1:6〜1:10 縦長レシート):
    #     短辺側にも30行以上の細字が並ぶため、短辺有効解像度(~1568px)を維持して _bands_x / _bands タイル検出を起動する
    if asp >= 2.15:
        det_lim = max(det_lim, min(4480, int(round(base_det_limit * math.sqrt(asp * 0.78)))))
        tf_lim = max(tf_lim, min(3200, int(round(base_tf_long * math.sqrt(asp * 0.75)))))
    if asp >= 1.65 and m_min >= 680:
        short_keep = min(m_min, 1344)
        det_lim = max(det_lim, min(4160, int(round(short_keep * asp))))
        tf_lim = max(tf_lim, min(2880, int(round(min(m_min, 1120) * asp))))
    elif W > H and W >= 2200:
        det_lim = max(det_lim, min(1920, W))

    # (B) 4-in-1 集約印刷・極小注記混在ページ・高密度元帳 (局所タイルの小文字密度を実測し、本当に小文字があるページのみ検出解像度を引き上げる)
    if det_lim < 1792 and m_max >= 1150:
        s = min(1.0, 1280.0 / m_max)
        gs = cv2.resize(g, (max(16, int(round(W * s))), max(16, int(round(H * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else g
        hs, ws = gs.shape
        _, b = cv2.threshold(gs, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        on = (b > 0).astype(np.uint8); n_on = int(on.sum())
        noise = float(((on > 0) & (cv2.boxFilter(on, cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) <= 2)).sum() / n_on) if n_on else 0.0
        if noise < 0.08:
            st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
            if len(st) >= 45:
                cx = st[:, 0].astype(np.float32) + 0.5 * st[:, 2].astype(np.float32)
                cy = st[:, 1].astype(np.float32) + 0.5 * st[:, 3].astype(np.float32)
                cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]
                big = np.maximum(cw, ch); thin = np.minimum(cw, ch)
                ok = (big >= 2.5) & (big <= 60) & (ar >= 4) & (big <= 6 * thin + 4)
                n_ok = int(ok.sum())
                sm_t = (big < 7.0) | ((ch <= 6.5) & (cw <= 22.0) & (cw >= 1.35 * ch))
                non_rule = ok & (cw <= 3.5 * np.maximum(ch, 1.0))
                if n_ok >= 45:
                    for bi in range(6):
                        by0, by1 = bi * hs / 6.0, (bi + 1) * hs / 6.0
                        mb = ok & (cy >= by0) & (cy < by1)
                        if int(mb.sum()) >= 22 and float(sm_t[mb].mean()) >= 0.55 and float(np.median(big[mb])) <= 6.8:
                            mb_nr = non_rule & (cy >= by0) & (cy < by1)
                            p85_h = float(np.percentile(ch[mb_nr], 85)) if int(mb_nr.sum()) >= 10 else 8.0
                            # 通常10pt漢字の部首分裂(p85_h > 10.5)では誤拡大せず、細字注記帯も過剰な 2048 ではなく 1664(極小<=7.5pxのみ1920)に抑える
                            if p85_h <= 10.5:
                                cap_lim = 1920 if p85_h <= 7.5 else 1664
                                det_lim = max(det_lim, min(cap_lim, max(1600, m_max)))
                                break
                if n_ok >= 180:
                    glob_sm = float(sm_t[ok].mean())
                    med_big = float(np.median(big[ok]))
                    ny, nx = (3, 2) if hs >= ws else (2, 3)
                    dense_tiles = 0
                    single_quad_4in1 = False
                    for ty in range(ny):
                        y0, y1 = ty * hs / ny, (ty + 1) * hs / ny
                        for tx in range(nx):
                            x0, x1 = tx * ws / nx, (tx + 1) * ws / nx
                            m = ok & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
                            cnt_m = int(m.sum())
                            if cnt_m >= 100 and float(sm_t[m].mean()) >= 0.48:
                                dense_tiles += 1
                                if cnt_m >= 180 and float(np.median(big[m])) <= 7.5:
                                    single_quad_4in1 = True
                    if (med_big <= 9.5 and (dense_tiles >= 2 or n_ok >= 950)) or single_quad_4in1 or (n_ok >= 1100 and glob_sm >= 0.45):
                        if n_ok >= 950 or single_quad_4in1:
                            det_lim = max(det_lim, min(1920, max(1600, m_max)))
                            tf_lim = max(tf_lim, min(1440, max(1280, m_max)))
                        else:
                            det_lim = max(det_lim, min(1600, m_max))
    return det_lim, tf_lim


def prepare_active_view(bgr_or_gray, pol="median", base_det_limit=1280, base_tf_long=1024):
    """スマホ台形射影補正・裏写り/強照明影/1-bit FAX補正・大きな余白クロップ・低DPI拡大・極端縦横比/高密度スケール適応を一括で行う。"""
    H0, W0 = bgr_or_gray.shape[:2]
    if H0 < 48 or W0 < 48:
        g0 = ocr_to_gray(bgr_or_gray, pol) if bgr_or_gray.ndim == 3 else bgr_or_gray
        return dict(is_active=False, work_bgr=bgr_or_gray, work_g=g0, rx0=0, ry0=0, sx=1.0, sy=1.0,
                    ys_scale=1.0, det_limit=int(base_det_limit), tf_long=int(base_tf_long), orig_w=W0, orig_h=H0, h_inv=None)

    # 1. 暗い机背景のスマホ斜め撮影なら白紙四角形をホモグラフィ正面補正
    persp_img, h_inv = _detect_paper_homography(bgr_or_gray)
    persp_src = persp_img if persp_img is not None else bgr_or_gray
    Hp, Wp = persp_src.shape[:2]
    # 標準縦横比(< 1.65)の超高DPI画像(>2600px)、または余白貼付でない全面文書の高DPI画像(216dpi PDF等: >2450px)は色変換前に 2048〜2400px へ事前縮小し、2400px以下の極小潰れ貼付帳票(09/10/11等)は原寸を完全保持する
    pre_sx = 1.0; pre_sy = 1.0; pre_down = False
    m_hp = max(Hp, Wp)
    if m_hp > 2450 and (m_hp / float(max(1, min(Hp, Wp)))) < 1.65:
        target_pre = 2400.0 if m_hp > 2600 else 2048.0
        allow_pre = m_hp > 2600
        if not allow_pre:
            # 1/8 縮小で文書領域が紙面の 55% 以上を占める標準全面ページのみ 216dpi->2048px 正規化を適用(余白の大きい縮小貼付スリップは除外)
            gs_p = cv2.resize(persp_src if persp_src.ndim == 2 else cv2.cvtColor(persp_src, cv2.COLOR_BGR2GRAY), (max(16, Wp // 8), max(16, Hp // 8)), interpolation=cv2.INTER_AREA)
            ys_p, xs_p = np.nonzero(gs_p < max(40, int(np.percentile(gs_p, 85)) - 28))
            if len(xs_p) >= 40:
                sp_w = float(np.percentile(xs_p, 99)) - float(np.percentile(xs_p, 1))
                sp_h = float(np.percentile(ys_p, 99)) - float(np.percentile(ys_p, 1))
                allow_pre = (sp_w * sp_h) >= 0.55 * float(gs_p.shape[0] * gs_p.shape[1])
        if allow_pre:
            sc_pre = target_pre / float(m_hp)
            nw_p = max(48, int(round(Wp * sc_pre)))
            nh_p = max(48, int(round(Hp * sc_pre)))
            src_img = cv2.resize(persp_src, (nw_p, nh_p), interpolation=cv2.INTER_AREA)
            pre_sx = Wp / float(nw_p); pre_sy = Hp / float(nh_p); pre_down = True
        else:
            src_img = persp_src
    else:
        src_img = persp_src
    g_raw = ocr_to_gray(src_img, pol) if src_img.ndim == 3 else src_img
    g = preprocess_page_gray(g_raw, src_img if src_img.ndim == 3 else None)
    H, W = g.shape[:2]

    f = min(1.0, 640.0 / max(H, W))
    gs = cv2.resize(g, (max(1, int(round(W * f))), max(1, int(round(H * f)))), interpolation=cv2.INTER_AREA)
    if int(gs.max()) - int(gs.min()) < 15:
        det_l, tf_l = _adaptive_dense_and_aspect_limits(g, base_det_limit, base_tf_long)
        return dict(is_active=bool(h_inv is not None or pre_down), work_bgr=src_img, work_g=g, persp_bgr=persp_src, rx0=0, ry0=0, sx=pre_sx, sy=pre_sy,
                    ys_scale=1.0, det_limit=det_l, tf_long=tf_l, orig_w=W0, orig_h=H0, h_inv=h_inv, up_s=1.0)

    gb = cv2.blur(gs, (3, 3))
    b = cv2.adaptiveThreshold(gb, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    # 粗二値マスク単体で既にページ面積の 55% 以上に文字・罫線が広がっている場合、追加画素(細字・彩度)を足しても ar < 0.50 にはなり得ないためクロップ探索を即終了
    b0_cl = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((2, 7), np.uint8))
    n0_cc, l0_cc, s0_cc, _ = cv2.connectedComponentsWithStats(b0_cl, connectivity=8)
    skip_crop_probe = False
    if n0_cc > 1:
        lut0 = np.zeros(n0_cc, np.uint8)
        lut0[1:][(s0_cc[1:, 4] >= 16) & ((s0_cc[1:, 2] >= 6) | (s0_cc[1:, 3] >= 6))] = 255
        ys0, xs0 = np.nonzero(lut0[l0_cc])
        if len(xs0) >= 60:
            w0_span = (float(np.percentile(xs0, 99.0)) - float(np.percentile(xs0, 1.0))) / f
            h0_span = (float(np.percentile(ys0, 99.0)) - float(np.percentile(ys0, 1.0))) / f
            if (w0_span * h0_span) >= 0.55 * float(W * H):
                skip_crop_probe = True

    rx0, ry0, rx1, ry1 = 0, 0, W, H
    cropped = False
    ar = 1.0
    if not skip_crop_probe:
        # 欄外の極小注記行(3.5〜6pt)が 640px 縮小 + 3x3 ブラーで消えてクロップ除外されるのを防ぐ(孤立1px砂嵐ノイズは除外)
        b_fine = cv2.adaptiveThreshold(gs, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 19, 10)
        f_on = (b_fine > 0).astype(np.uint8)
        f_conn = ((f_on > 0) & (cv2.boxFilter(f_on, cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 2)).astype(np.uint8) * 255
        f_line = cv2.morphologyEx(f_conn, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        nf_cc, lf_cc, sf_cc, _ = cv2.connectedComponentsWithStats(f_line, connectivity=8)
        if nf_cc > 1:
            lf_lut = np.zeros(nf_cc, np.uint8)
            lf_lut[1:][(sf_cc[1:, 4] >= 12) & (sf_cc[1:, 2] >= 10) & (sf_cc[1:, 3] <= 18)] = 255
            b = b | lf_lut[lf_cc]
        if src_img.ndim == 3:
            cs_s = cv2.resize(src_img, (gs.shape[1], gs.shape[0]), interpolation=cv2.INTER_AREA)
            cb, cg, cr = cv2.split(cs_s)
            sat_s = cv2.subtract(cv2.max(cv2.max(cb, cg), cr), cv2.min(cv2.min(cb, cg), cr))
            b = b | (((sat_s >= 32) & (gs < 235)).astype(np.uint8) * 255)
        b_cl = (cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((2, 7), np.uint8))
                | cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((7, 2), np.uint8)))
        n_cc, lab, st, _ = cv2.connectedComponentsWithStats(b_cl, connectivity=8)
        if n_cc > 1:
            lut = np.zeros(n_cc, np.uint8)
            lut[1:][(st[1:, 4] >= 10) & ((st[1:, 2] >= 5) | (st[1:, 3] >= 5))] = 255
            keep = lut[lab]
        else:
            keep = np.zeros_like(b)
        ys, xs = np.nonzero(keep)
        if len(xs) >= 20:
            pad = int(round(0.025 * max(H, W)))
            cx0 = max(0, int(np.percentile(xs, 0.2) / f) - pad)
            cy0 = max(0, int(np.percentile(ys, 0.2) / f) - pad)
            cx1 = min(W, int(np.percentile(xs, 99.8) / f) + pad)
            cy1 = min(H, int(np.percentile(ys, 99.8) / f) + pad)
            cw_a, ch_a = cx1 - cx0, cy1 - cy0
            ar = (cw_a * ch_a) / float(W * H)
            if ar < 0.50 and cw_a >= 80 and ch_a >= 48:
                rx0, ry0, rx1, ry1 = cx0, cy0, cx1, cy1
                cropped = True

    roi_g = np.ascontiguousarray(g[ry0:ry1, rx0:rx1]) if cropped else g
    roi_bgr = np.ascontiguousarray(src_img[ry0:ry1, rx0:rx1]) if cropped else src_img
    rw, rh = roi_g.shape[1], roi_g.shape[0]
    ys_scale = 1.0

    work_g, work_bgr = roi_g, roi_bgr
    up_s = 1.0
    if max(W, H) < 1080:
        up_s = min(2.25, 1280.0 / max(rw, rh, 1))
    elif cropped and ar < 0.14 and max(rw, rh) < 640:
        up_s = min(2.25, 1120.0 / max(rw, rh, 1))
    elif min(W, H) <= 260 and max(W, H) >= 800:
        up_s = min(1.75, 360.0 / max(min(W, H), 1))

    # 3. 横長縦潰れ表(09/10/11等: 文字高さ自体が med_h<=9.5 または幅比 <=0.0068 に潰れている場合のみ)の縦デ・スクワッシュ
    asp_roi = rw / max(float(rh), 1.0)
    if cropped and up_s <= 1.12 and rw > rh and asp_roi >= 2.15 and rw >= 600:
        b_roi = cv2.adaptiveThreshold(roi_g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        lines_hv = (cv2.morphologyEx(b_roi, cv2.MORPH_OPEN, np.ones((1, 21), np.uint8))
                    | cv2.morphologyEx(b_roi, cv2.MORPH_OPEN, np.ones((21, 1), np.uint8)))
        chars_b = b_roi & ~lines_hv
        n_c, _, st_c, _ = cv2.connectedComponentsWithStats(chars_b, connectivity=8)
        chs = [int(st_c[i, 3]) for i in range(1, n_c)
               if st_c[i, 4] >= 8 and 3 <= st_c[i, 2] <= 80 and 3 <= st_c[i, 3] <= 80]
        if len(chs) >= 15:
            med_h = float(np.median(chs))
            if med_h <= 9.5 or med_h <= 0.0068 * rw:
                ys_scale = float(np.clip(0.42 * asp_roi, 1.35, 1.75))

    # 3b. FHD/WQHD 横長スクリーンショット等の低解像度ワイド入力画像(入力全体 aspect >= 1.65 & 短辺 < 1450 & 小文字多数)の等方拡大
    asp_full = max(W, H) / max(float(min(W, H)), 1.0)
    if up_s <= 1.12 and ys_scale <= 1.05 and asp_full >= 1.65 and min(W, H) < 1450:
        b_chk = cv2.adaptiveThreshold(roi_g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        l_hv = (cv2.morphologyEx(b_chk, cv2.MORPH_OPEN, np.ones((1, 21), np.uint8))
                | cv2.morphologyEx(b_chk, cv2.MORPH_OPEN, np.ones((21, 1), np.uint8)))
        ch_b = b_chk & ~l_hv
        n_cc_w, _, st_w, _ = cv2.connectedComponentsWithStats(ch_b, connectivity=8)
        ax_idx = 3 if rw >= rh else 2
        chs_w = [int(st_w[i, ax_idx]) for i in range(1, n_cc_w)
                 if st_w[i, 4] >= 6 and 3 <= st_w[i, 2] <= 80 and 3 <= st_w[i, 3] <= 80]
        if len(chs_w) >= 40:
            med_hw = float(np.median(chs_w))
            if med_hw <= 14.5:
                t_up = float(np.clip(19.0 / max(med_hw, 6.0), 1.30, 2.25))
                up_s = min(t_up, 4480.0 / max(rw, rh, 1))

    if up_s > 1.12:
        nw_u = max(32, int(round(rw * up_s)))
        nh_u = max(32, int(round(rh * up_s)))
        work_g = cv2.resize(work_g, (nw_u, nh_u), interpolation=cv2.INTER_CUBIC)
        work_bgr = cv2.resize(work_bgr, (nw_u, nh_u), interpolation=cv2.INTER_CUBIC)
    elif ys_scale > 1.0:
        nh2 = max(32, int(round(rh * ys_scale)))
        work_g = cv2.resize(work_g, (rw, nh2), interpolation=cv2.INTER_CUBIC)
        work_bgr = cv2.resize(work_bgr, (rw, nh2), interpolation=cv2.INTER_CUBIC)

    wh2, ww2 = work_g.shape[:2]
    det_limit, tf_long = _adaptive_dense_and_aspect_limits(work_g, base_det_limit, base_tf_long)
    if ys_scale > 1.0:
        max_px_det = float(base_det_limit) * (float(base_det_limit) * 0.72)
        det_limit = max(det_limit, int(min(2240, max(base_det_limit, round(math.sqrt(max_px_det * ww2 / max(wh2, 1)))))))
        if max(ww2, wh2) >= 2200:
            det_limit = max(det_limit, min(1920, max(ww2, wh2)))
        max_px_tf = float(base_tf_long) * (float(base_tf_long) * 0.72)
        tf_long = max(tf_long, int(min(1920, max(base_tf_long, round(math.sqrt(max_px_tf * ww2 / max(wh2, 1)))))))

    is_act = bool(cropped or up_s > 1.12 or ys_scale > 1.0 or h_inv is not None or pre_down)
    return dict(
        is_active=is_act, work_bgr=work_bgr, work_g=work_g, persp_bgr=persp_src,
        rx0=rx0 * pre_sx, ry0=ry0 * pre_sy, sx=(rw / float(ww2)) * pre_sx, sy=(rh / float(wh2)) * pre_sy,
        ys_scale=ys_scale * up_s, raw_ys_scale=ys_scale, det_limit=det_limit, tf_long=tf_long,
        orig_w=W0, orig_h=H0, h_inv=h_inv, up_s=up_s,
    )


def map_quad_view(q, view):
    """ActiveView 座標系の四角形を元画像座標系(逆ホモグラフィを含む)へ写像する。"""
    if not view or not view.get("is_active"):
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q]
    rx0, ry0, sx, sy = view["rx0"], view["ry0"], view["sx"], view["sy"]
    pts = [[rx0 + float(p[0]) * sx, ry0 + float(p[1]) * sy] for p in q]
    h_inv = view.get("h_inv")
    if h_inv is not None:
        arr = np.array(pts, np.float32).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(arr, h_inv).reshape(-1, 2).tolist()
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts]


def map_box_view(box, view):
    """ActiveView 座標系の軸平行矩形 [x0, y0, x1, y1] を元画像座標系の矩形へ写像する(押印枠用)。"""
    if not view or not view.get("is_active"):
        return [int(round(v)) for v in box]
    x0, y0, x1, y1 = [float(v) for v in box]
    q = map_quad_view([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], view)
    xs = [p[0] for p in q]; ys = [p[1] for p in q]
    W0, H0 = int(view.get("orig_w", 999999)), int(view.get("orig_h", 999999))
    return [max(0, int(round(min(xs)))), max(0, int(round(min(ys)))), min(W0, int(round(max(xs)))), min(H0, int(round(max(ys))))]


def ocr_to_gray(bgr, pol="median"):
    """OCR専用のグレースケール変換(押印検出には使わない)。
    (1) 黒インクを含む蛍光ペン帯のみ透過させ、白紙上の色文字や色バッジ上の白抜き文字の漂白を防ぐ。
    (2) pol=='color' のとき、3x3 局所色包絡線 [bg_lo, bg_hi] との差分で色矩形エッジに偽輪郭を作らず色文字・等輝度文字のコントラストを復元する。"""
    if bgr.ndim == 2: return bgr
    Y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = Y.shape
    if pol != "color": return Y

    sw, sh_d = max(16, w // 8), max(16, h // 8)
    sm = cv2.resize(bgr[:sh_d * 8, :sw * 8], (sw, sh_d), interpolation=cv2.INTER_AREA) if (w >= sw * 8 and h >= sh_d * 8 and max(w, h) >= 3200) else cv2.resize(bgr, (sw, sh_d), interpolation=cv2.INTER_AREA)
    sb, sg, sr = cv2.split(sm)
    sm_max = cv2.max(cv2.max(sb, sg), sr)
    sm_min = cv2.min(cv2.min(sb, sg), sr)
    sat = cv2.subtract(sm_max, sm_min)
    sm_y = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)

    # (1) 蛍光ペン強調帯の局所透過 (黒文字インクを含み白紙過多でない帯のみ透過)
    hl_cand = ((sm_max >= 170) & (sat >= 48) & (sm_y >= 95)).astype(np.uint8) * 255
    if cv2.countNonZero(hl_cand) >= 12:
        dark_achrom = (sm_max < 105) & (sat < 42)
        white_bg = (sm_min >= 225) & (sat < 20)
        hl_cl = cv2.morphologyEx(hl_cand, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
        n_hl, lab_hl, st_hl, _ = cv2.connectedComponentsWithStats(hl_cl, connectivity=8)
        valid_hl = np.zeros_like(hl_cl)
        any_hl = False
        for k in range(1, n_hl):
            hx, hy, hw, hh, harea = st_hl[k]
            if harea >= 14 and hw >= 1.45 * max(hh, 1):
                if float(dark_achrom[hy:hy + hh, hx:hx + hw].mean()) >= 0.025 and float(white_bg[hy:hy + hh, hx:hx + hw].mean()) < 0.45:
                    valid_hl[lab_hl == k] = 255
                    any_hl = True
        if any_hl:
            dil_hl = cv2.dilate(valid_hl, np.ones((3, 5), np.uint8))
            bx, by, bw_h, bh_h = cv2.boundingRect(dil_hl)
            sh_s, sw_s = dil_hl.shape
            fx0 = max(0, int(bx * w // sw_s)); fy0 = max(0, int(by * h // sh_s))
            fx1 = min(w, int(((bx + bw_h) * w + sw_s - 1) // sw_s)); fy1 = min(h, int(((by + bh_h) * h + sh_s - 1) // sh_s))
            hl_full = cv2.resize(dil_hl[by:by + bh_h, bx:bx + bw_h], (max(1, fx1 - fx0), max(1, fy1 - fy0)), interpolation=cv2.INTER_NEAREST) > 0
            roi = bgr[fy0:fy1, fx0:fx1]
            rb, rg, rr = cv2.split(roi)
            mx_r = cv2.max(cv2.max(rb, rg), rr)
            mn_r = cv2.min(cv2.min(rb, rg), rr)
            hl_bg = hl_full & (mx_r >= 155) & (cv2.subtract(mx_r, mn_r) >= 36)
            if hl_bg.any():
                Y = Y.copy()
                y_sub = Y[fy0:fy1, fx0:fx1]
                y_sub[hl_bg] = np.maximum(y_sub[hl_bg], mx_r[hl_bg])

    if cv2.countNonZero((sat >= 24).astype(np.uint8)) < 4:
        return Y

    # (2) ステップ境界に不感な 3x3 色包絡線 [bg_lo, bg_hi] による色文字・等輝度文字コントラスト復元
    f_bg = min(0.22, 320.0 / max(h, w, 1))
    bw_s, bh_s = max(16, int(round(w * f_bg))), max(16, int(round(h * f_bg)))
    bg_src = cv2.resize(sm, (bw_s, bh_s), interpolation=cv2.INTER_AREA) if (sm.shape[1] >= bw_s and sm.shape[0] >= bh_s) else cv2.resize(bgr, (bw_s, bh_s), interpolation=cv2.INTER_AREA)
    bg_s = cv2.medianBlur(bg_src, 7)
    k3 = np.ones((3, 3), np.uint8)
    bg_lo_s = cv2.erode(bg_s, k3)
    bg_hi_s = cv2.dilate(bg_s, k3)
    sm_sat_m = cv2.resize((sat >= 28).astype(np.uint8), (bw_s, bh_s), interpolation=cv2.INTER_NEAREST) > 0
    bg_sy = cv2.cvtColor(bg_s, cv2.COLOR_BGR2GRAY)
    b_l, g_l, r_l = cv2.split(bg_lo_s)
    b_h, g_h, r_h = cv2.split(bg_hi_s)
    env_span = cv2.subtract(cv2.max(cv2.max(b_h, g_h), r_h), cv2.min(cv2.min(b_l, g_l), r_l))
    act_m = (sm_sat_m | (bg_sy < 225) | (env_span >= 24)).astype(np.uint8)
    if not cv2.countNonZero(act_m):
        return Y
    bx, by, bw_d, bh_d = cv2.boundingRect(act_m)
    bx0 = max(0, bx - 2); by0 = max(0, by - 2)
    bx1 = min(bw_s, bx + bw_d + 2); by1 = min(bh_s, by + bh_d + 2)
    fx0 = max(0, int(bx0 * w // bw_s)); fy0 = max(0, int(by0 * h // bh_s))
    fx1 = min(w, int((bx1 * w + bw_s - 1) // bw_s)); fy1 = min(h, int((by1 * h + bh_s - 1) // bh_s))
    rw = max(1, fx1 - fx0); rh = max(1, fy1 - fy0)
    bb_s, bg_c_s, br_s = cv2.split(bg_s)
    sat_bg_s = cv2.subtract(cv2.max(cv2.max(bb_s, bg_c_s), br_s), cv2.min(cv2.min(bb_s, bg_c_s), br_s))
    lo_sub = bg_lo_s[by0:by1, bx0:bx1]
    hi_sub = bg_hi_s[by0:by1, bx0:bx1]
    bgy_sub = bg_sy[by0:by1, bx0:bx1]
    sbg_sub = sat_bg_s[by0:by1, bx0:bx1]
    y_roi_full = Y[fy0:fy1, fx0:fx1]
    bgr_roi_full = bgr[fy0:fy1, fx0:fx1]
    sx_r = bw_s / float(w); sy_r = bh_s / float(h)
    w_flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    sbg_row_max = sat_bg_s[:, bx0:bx1].max(axis=1) if bx1 > bx0 else np.zeros(bh_s, np.uint8)
    # 紙全体が黄ばみ・色紙で大半の帯が有彩色の場合は一括リサイズ、白紙主体ページでは有彩色帯のみオンデマンド補間
    use_bulk_roi = float((sbg_row_max >= 21).mean()) >= 0.40
    if use_bulk_roi:
        if rw * rh >= 0.65 * w * h:
            lo_roi = cv2.resize(bg_lo_s, (w, h), interpolation=cv2.INTER_LINEAR)[fy0:fy1, fx0:fx1]
            hi_roi = cv2.resize(bg_hi_s, (w, h), interpolation=cv2.INTER_LINEAR)[fy0:fy1, fx0:fx1]
            bg_y_roi = cv2.resize(bg_sy, (w, h), interpolation=cv2.INTER_LINEAR)[fy0:fy1, fx0:fx1]
            sat_bg_roi = cv2.resize(sat_bg_s, (w, h), interpolation=cv2.INTER_LINEAR)[fy0:fy1, fx0:fx1]
        else:
            M_roi = np.array([[sx_r, 0.0, (fx0 + 0.5) * sx_r - 0.5 - bx0], [0.0, sy_r, (fy0 + 0.5) * sy_r - 0.5 - by0]], dtype=np.float64)
            lo_roi = cv2.warpAffine(lo_sub, M_roi, (rw, rh), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
            hi_roi = cv2.warpAffine(hi_sub, M_roi, (rw, rh), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
            bg_y_roi = cv2.warpAffine(bgy_sub, M_roi, (rw, rh), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
            sat_bg_roi = cv2.warpAffine(sbg_sub, M_roi, (rw, rh), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
    else:
        lo_roi = hi_roi = bg_y_roi = sat_bg_roi = None

    def _proc_range(r0, r1):
        sh = min(16, max(1, r1 - r0))
        a3 = np.empty((sh, rw, 3), np.uint8); b3 = np.empty((sh, rw, 3), np.uint8)
        u1 = np.empty((sh, rw), np.uint8); u2 = np.empty((sh, rw), np.uint8)
        u3 = np.empty((sh, rw), np.uint8); u4 = np.empty((sh, rw), np.uint8)
        u5 = np.empty((sh, rw), np.uint8); u6 = np.empty((sh, rw), np.uint8)
        mnc = np.empty((sh, rw), np.uint8)
        db = np.empty((sh, rw), np.uint8); dg = np.empty((sh, rw), np.uint8); dr = np.empty((sh, rw), np.uint8)
        bc = np.empty((sh, rw), np.uint8); gc = np.empty((sh, rw), np.uint8); rc = np.empty((sh, rw), np.uint8)
        hl_loc = []; rl_loc = []
        for s0 in range(r0, r1, sh):
            s1 = min(r1, s0 + sh); ch = s1 - s0
            Bc, Gc, Rc = bc[:ch], gc[:ch], rc[:ch]
            satp, Mn = u4[:ch], mnc[:ch]
            bgr_st = bgr_roi_full[s0:s1]
            # 画素彩度と背景彩度がともに 22 未満の無彩色帯(白黒文字行・余白)は補間拡大と20段の比較演算を丸ごと省略(ビット完全一致)
            cv2.split(bgr_st, [Bc, Gc, Rc])
            cv2.max(Bc, Gc, dst=satp); cv2.max(satp, Rc, dst=satp)
            cv2.min(Bc, Gc, dst=Mn); cv2.min(Mn, Rc, dst=Mn)
            cv2.subtract(satp, Mn, dst=satp)
            by_a = max(0, int((fy0 + s0) * bh_s // h) - 1)
            by_b = min(bh_s, int(((fy0 + s1) * bh_s + h - 1) // h) + 2)
            if int(satp.max()) < 22 and (by_b <= by_a or int(sbg_row_max[by_a:by_b].max()) < 21):
                continue
            if use_bulk_roi:
                lo_st, hi_st, bgy_st, sbg_st = lo_roi[s0:s1], hi_roi[s0:s1], bg_y_roi[s0:s1], sat_bg_roi[s0:s1]
            else:
                M_st = np.array([[sx_r, 0.0, (fx0 + 0.5) * sx_r - 0.5 - bx0],
                                 [0.0, sy_r, (fy0 + s0 + 0.5) * sy_r - 0.5 - by0]], dtype=np.float64)
                lo_st = cv2.warpAffine(lo_sub, M_st, (rw, ch), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
                hi_st = cv2.warpAffine(hi_sub, M_st, (rw, ch), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
                bgy_st = cv2.warpAffine(bgy_sub, M_st, (rw, ch), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
                sbg_st = cv2.warpAffine(sbg_sub, M_st, (rw, ch), flags=w_flags, borderMode=cv2.BORDER_REPLICATE)
            A3, B3 = a3[:ch], b3[:ch]
            dc, dcm, dy, t1, t2 = u1[:ch], u2[:ch], u3[:ch], u5[:ch], u6[:ch]
            Db, Dg, Dr = db[:ch], dg[:ch], dr[:ch]
            y_st = y_roi_full[s0:s1]
            cv2.subtract(bgr_st, hi_st, dst=A3)
            cv2.subtract(lo_st, bgr_st, dst=B3)
            cv2.max(A3, B3, dst=A3)
            cv2.split(A3, [Db, Dg, Dr])
            cv2.max(Db, Dg, dst=dc); cv2.max(dc, Dr, dst=dc)
            cv2.min(Db, Dg, dst=dcm); cv2.min(dcm, Dr, dst=dcm)
            cv2.subtract(dc, dcm, dst=t1); cv2.compare(t1, 14, cv2.CMP_GE, dst=t1)
            cv2.max(satp, sbg_st, dst=satp)
            cv2.compare(satp, 22, cv2.CMP_GE, dst=satp)
            cv2.bitwise_and(t1, satp, dst=t1)
            cv2.absdiff(y_st, bgy_st, dst=dy)
            cv2.compare(dy, 52, cv2.CMP_LT, dst=satp)
            cv2.compare(dc, 32, cv2.CMP_GE, dst=dcm); cv2.bitwise_and(satp, dcm, dst=satp)
            cv2.subtract(dy, dc, dst=dcm); cv2.compare(dcm, 8, cv2.CMP_LT, dst=dcm); cv2.bitwise_and(satp, dcm, dst=satp)
            cv2.compare(bgy_st, 190, cv2.CMP_GE, dst=dcm)
            cv2.compare(y_st, bgy_st, cv2.CMP_LT, dst=t2); cv2.bitwise_and(dcm, t2, dst=dcm)
            cv2.subtract(Gc, Mn, dst=t2); cv2.compare(t2, 40, cv2.CMP_GE, dst=t2); cv2.bitwise_and(dcm, t2, dst=dcm)
            cv2.compare(dy, 145, cv2.CMP_LT, dst=t2); cv2.bitwise_and(dcm, t2, dst=dcm)
            cv2.compare(dc, 90, cv2.CMP_GE, dst=t2); cv2.bitwise_and(dcm, t2, dst=dcm)
            cv2.subtract(dc, dy, dst=t2); cv2.compare(t2, 32, cv2.CMP_GE, dst=t2); cv2.bitwise_and(dcm, t2, dst=dcm)
            cv2.bitwise_or(satp, dcm, dst=satp)
            cv2.bitwise_and(satp, t1, dst=satp)
            pts = cv2.findNonZero(satp)
            if pts is not None and pts.size > 0:
                pts2 = pts.reshape(-1, 2)
                xs = pts2[:, 0]; ys = pts2[:, 1]
                bgy_p = bgy_st[ys, xs]
                red_i = (bgy_p >= 195) & ((Rc[ys, xs].astype(np.int16) - Gc[ys, xs]) >= 18)
                hl_loc.append((ys + s0, xs, y_st[ys, xs], bgy_p, dc[ys, xs], red_i))
                if red_i.any():
                    rl_loc.append((ys[red_i] + s0, xs[red_i]))
        return hl_loc, rl_loc

    if rw * rh < 1_000_000 or rh < 128 or os.environ.get("OCR_GRAY_THREADS", "0") != "1":
        hits, red_pts = _proc_range(0, rh)
    else:
        nw = min(6, max(2, os.cpu_count() or 4), rh // 32)
        step = (rh + nw - 1) // nw
        pool = _get_gray_pool()
        futs = [pool.submit(_proc_range, i * step, min(rh, (i + 1) * step)) for i in range(nw) if i * step < rh]
        hits = []; red_pts = []
        for f in futs:
            hl_loc, rl_loc = f.result()
            hits.extend(hl_loc)
            red_pts.extend(rl_loc)
    if not hits:
        return Y
    seal_roi = None
    if red_pts:
        k_v = np.ones((33, 1), np.uint8)
        k_h = np.ones((1, 55), np.uint8)
        gh, gw = (rh + 31) // 32, (rw + 55) // 56
        grid = np.zeros((gh, gw), np.uint8)
        for ry_p, rx_p in red_pts:
            grid[ry_p // 32, rx_p // 56] = 1
        n_rc, _, st_rc, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        if n_rc - 1 <= 200:
            seal_roi = np.zeros((rh, rw), bool)
            for cid in range(1, n_rc):
                gx, gy, gcw, gch, _ = st_rc[cid]
                iy0 = int(gy * 32); iy1 = min(rh, int((gy + gch) * 32))
                ix0 = int(gx * 56); ix1 = min(rw, int((gx + gcw) * 56))
                py0 = max(0, iy0 - 16); py1 = min(rh, iy1 + 16)
                px0 = max(0, ix0 - 27); px1 = min(rw, ix1 + 27)
                pb = bgr_roi_full[py0:py1, px0:px1]
                pb0, pb1, pb2 = cv2.split(pb)
                mx_p = cv2.max(cv2.max(pb0, pb1), pb2)
                mn_p = cv2.min(cv2.min(pb0, pb1), pb2)
                dark_p = ((mx_p < 105) & (cv2.subtract(mx_p, mn_p) < 42)).astype(np.uint8)
                if cv2.countNonZero(dark_p):
                    near_p = cv2.dilate(cv2.dilate(dark_p, k_v), k_h)
                    seal_roi[iy0:iy1, ix0:ix1] |= (near_p[iy0 - py0:iy1 - py0, ix0 - px0:ix1 - px0] > 0)
        else:
            pb0, pb1, pb2 = cv2.split(bgr_roi_full)
            mx_p = cv2.max(cv2.max(pb0, pb1), pb2)
            mn_p = cv2.min(cv2.min(pb0, pb1), pb2)
            dark_p = ((mx_p < 105) & (cv2.subtract(mx_p, mn_p) < 42)).astype(np.uint8)
            seal_roi = cv2.dilate(cv2.dilate(dark_p, k_v), k_h) > 0
    ys_list = []; xs_list = []; yi_list = []; bgy_list = []; dc_list = []
    for ys_h, xs_h, yi_h, bgy_h, dc_h, red_h in hits:
        if seal_roi is not None and red_h.any():
            keep_h = ~(red_h & seal_roi[ys_h, xs_h])
            if not keep_h.any():
                continue
            ys_h = ys_h[keep_h]; xs_h = xs_h[keep_h]
            yi_h = yi_h[keep_h]; bgy_h = bgy_h[keep_h]; dc_h = dc_h[keep_h]
        ys_list.append(ys_h); xs_list.append(xs_h)
        yi_list.append(yi_h); bgy_list.append(bgy_h); dc_list.append(dc_h)
    if not ys_list:
        return Y
    ys_i = ys_list[0] if len(ys_list) == 1 else np.concatenate(ys_list)
    xs_i = xs_list[0] if len(xs_list) == 1 else np.concatenate(xs_list)
    yi_v = (yi_list[0] if len(yi_list) == 1 else np.concatenate(yi_list)).astype(np.int16)
    bgy_v = (bgy_list[0] if len(bgy_list) == 1 else np.concatenate(bgy_list)).astype(np.int16)
    dc_v = (dc_list[0] if len(dc_list) == 1 else np.concatenate(dc_list)).astype(np.int16)
    out = Y.copy()
    out[fy0:fy1, fx0:fx1][ys_i, xs_i] = np.where(
        yi_v > bgy_v + 10,
        np.minimum(255, yi_v + dc_v),
        np.maximum(0, bgy_v - ((dc_v * 11) // 8)),
    ).astype(np.uint8)
    return out


def _polar(a, pol="median"):
    """白抜き文字(暗い地に明るい字)なら白黒を返す。外周に白枠を含む濃紺セルや太字白抜き文字のストローク潰れを防ぐ。"""
    if pol == "minority": t = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]; return 255 - a if (a <= t).mean() > 0.5 else a
    if pol != "color": return 255 - a if np.median(a) < 110 else a
    h, w = a.shape
    if h < 6 or w < 6 or float(np.median(a)) >= 185.0: return a
    iy0, iy1 = int(round(h * 0.12)), max(int(round(h * 0.12)) + 1, int(round(h * 0.88)))
    ix0, ix1 = (int(round(w * 0.08)), max(int(round(w * 0.08)) + 1, int(round(w * 0.92)))) if w >= 24 else (0, w)
    core = a[iy0:iy1, ix0:ix1]
    if core.size < 16: core = a
    hist = np.bincount(core.ravel() >> 3, minlength=32).astype(np.float32)
    sm_h = np.convolve(hist, np.array([0.25, 0.5, 0.25], np.float32), mode="same")
    pk = int(sm_h.argmax())
    if pk >= 27 and float(np.median(core)) < 165.0 and sm_h[:23].max() > 0:
        pk = int(sm_h[:23].argmax())
    lo_b, hi_b = max(0, (pk - 1) * 8), min(255, (pk + 2) * 8)
    in_pk = core[(core >= lo_b) & (core <= hi_b)]
    B = float(np.median(in_pk)) if in_pk.size else float(pk * 8 + 4)
    dark_tail = float((core < B - 28.0).mean()); bright_tail = float((core > B + 28.0).mean())
    inv = (B < 175.0) and (bright_tail >= 0.03) and (bright_tail > dark_tail * 1.25)
    if not inv:
        if B >= 205.0 or dark_tail < 0.02: return a
        return np.clip(a.astype(np.float32) * min(2.3, 242.0 / max(B, 65.0)), 0, 255).astype(np.uint8)
    work = a.copy(); fill_v = int(round(B))
    bmask = (work > B + 24.0).astype(np.uint8)
    n_cc, labels, _, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
    if n_cc > 1:
        tc_a = np.bincount(labels[0, :], minlength=n_cc)
        bc_a = np.bincount(labels[h - 1, :], minlength=n_cc)
        lc_a = np.bincount(labels[:, 0], minlength=n_cc)
        rc_a = np.bincount(labels[:, w - 1], minlength=n_cc)
        erase_c = (
            (lc_a >= max(4, int(0.45 * h))) | (rc_a >= max(4, int(0.45 * h)))
            | (tc_a >= max(6, int(0.28 * w))) | (bc_a >= max(6, int(0.28 * w)))
            | ((tc_a + bc_a + lc_a + rc_a) >= max(8, int(0.60 * h)))
        )
        erase_c[0] = False
        if erase_c.any():
            work[erase_c[labels]] = fill_v
    bright_px = core[core > B + 24.0]
    w_ink = max(float(np.percentile(bright_px, 90)) if bright_px.size else 255.0, B + 35.0)
    norm = np.clip((work.astype(np.float32) - B) / (w_ink - B), 0.0, 1.0)
    return np.clip(255.0 - norm * 235.0, 0, 255).astype(np.uint8)


def _finish(a, trim_v=False):
    a = tidy(a)
    ph, pw = a.shape
    if trim_v and ph >= 18:
        ink_rows = np.where((a < 200).mean(1) >= 0.02)[0]
        if len(ink_rows) >= 6:
            y_a = max(0, int(ink_rows[0]) - 3)
            y_b = min(ph, int(ink_rows[-1]) + 4)
            if y_b - y_a >= 12 and (y_b - y_a) < ph - 3:
                a = a[y_a:y_b, :]
    elif ph >= 36 and pw >= 0.7 * ph:
        bg = float(np.percentile(a, 85))
        if bg >= 195.0:
            b_ink = a < min(200.0, bg - 42.0)
            rmean = b_ink.mean(1)
            rcnt = b_ink.sum(1)
            eb = max(2, int(0.28 * ph))
            valid_r = (rcnt >= 2) & (rmean >= 0.012)
            valid_r[:eb] &= (rmean[:eb] < 0.58)
            valid_r[ph - eb:] &= (rmean[ph - eb:] < 0.58)
            ys = np.where(valid_r)[0]
            if len(ys) >= 4:
                ih = int(ys[-1] - ys[0] + 1)
                if 11 <= ih <= int(0.65 * ph):
                    pv = max(3, int(round(0.16 * ih)))
                    ya = max(0, int(ys[0]) - pv)
                    yb = min(ph, int(ys[-1]) + 1 + pv)
                    sub_a = a[ya:yb, :].copy()
                    sh_s = sub_a.shape[0]
                    bg_i = int(round(bg))
                    for ry in (0, 1, 2, sh_s - 3, sh_s - 2, sh_s - 1):
                        if 0 <= ry < sh_s and float((sub_a[ry] < bg - 10.0).mean()) >= 0.65:
                            sub_a[ry, :] = bg_i
                    a = sub_a
    nw = int(np.clip(round(a.shape[1] * 32 / max(a.shape[0], 1)), 16, 4800))
    return cv2.resize(a, (nw, 32), interpolation=cv2.INTER_AREA if a.shape[0] >= 32 else cv2.INTER_CUBIC)


def _warp(g, q, short_pad):
    q = np.asarray(q, np.float32)
    dx0, dy0 = float(q[1, 0] - q[0, 0]), float(q[1, 1] - q[0, 1])
    dx1, dy1 = float(q[2, 0] - q[3, 0]), float(q[2, 1] - q[3, 1])
    dx2, dy2 = float(q[3, 0] - q[0, 0]), float(q[3, 1] - q[0, 1])
    dx3, dy3 = float(q[2, 0] - q[1, 0]), float(q[2, 1] - q[1, 1])
    w = max(math.hypot(dx0, dy0), math.hypot(dx1, dy1)); h = max(math.hypot(dx2, dy2), math.hypot(dx3, dy3))
    if h < 6 or w < 6: return None, w, h
    pad = 0.08 * (min(w, h) if short_pad else h); ow, oh = int(w + 2 * pad), int(h + 2 * pad)
    if ow < 1 or oh < 1: return None, w, h
    if abs(dy0) < 0.05 and abs(dy1) < 0.05 and abs(dx2) < 0.05 and abs(dx3) < 0.05 and dx0 > 0 and dy2 > 0:
        sx, sy = float(q[0, 0]) - pad, float(q[0, 1]) - pad; ix, iy = int(round(sx)), int(round(sy))
        if abs(sx - ix) < 0.15 and abs(sy - iy) < 0.15 and abs(w - (ow - 2 * pad)) < 0.5:
            H, W = g.shape[:2]; cx0, cy0 = max(0, ix), max(0, iy); cx1, cy1 = min(W, ix + ow), min(H, iy + oh)
            if cx1 > cx0 and cy1 > cy0:
                sub = g[cy0:cy1, cx0:cx1]; top, bot = cy0 - iy, (iy + oh) - cy1; left, right = cx0 - ix, (ix + ow) - cx1
                if top or bot or left or right: return cv2.copyMakeBorder(sub, top, bot, left, right, cv2.BORDER_REPLICATE), w, h
                return np.ascontiguousarray(sub), w, h
    H, W = g.shape[:2]; m = int(math.ceil(pad)) + 2
    x0 = max(0, int(math.floor(float(q[:, 0].min()))) - m); y0 = max(0, int(math.floor(float(q[:, 1].min()))) - m)
    x1 = min(W, int(math.ceil(float(q[:, 0].max()))) + m + 1); y1 = min(H, int(math.ceil(float(q[:, 1].max()))) + m + 1)
    if x1 > x0 and y1 > y0:
        ql = q - np.array([x0, y0], np.float32); M = cv2.getPerspectiveTransform(ql, np.array([[pad, pad], [w + pad, pad], [w + pad, h + pad], [pad, h + pad]], np.float32))
        return cv2.warpPerspective(g[y0:y1, x0:x1], M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), w, h
    M = cv2.getPerspectiveTransform(q, np.array([[pad, pad], [w + pad, pad], [w + pad, h + pad], [pad, h + pad]], np.float32))
    return cv2.warpPerspective(g, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), w, h


def is_tall(q):
    """縦に長い枠か(crop が横に倒す枠)。"""
    q = np.asarray(q, np.float32)
    w = max(math.hypot(float(q[1, 0] - q[0, 0]), float(q[1, 1] - q[0, 1])), math.hypot(float(q[2, 0] - q[3, 0]), float(q[2, 1] - q[3, 1])))
    h = max(math.hypot(float(q[3, 0] - q[0, 0]), float(q[3, 1] - q[0, 1])), math.hypot(float(q[2, 0] - q[1, 0]), float(q[2, 1] - q[1, 1])))
    return bool(h > 1.6 * w and h > 48)


def project_color_crop_u8(bgr_crop, gray_crop, pol="median"):
    """色文字・色背景の切り抜きに対し、RGB 3D空間での線形色軸射影(背景=明、文字=暗)を適用した未リサイズ uint8 画像を返す。
    Returns: (img_u8_or_None, trim_v, skip_empty)"""
    h, w = gray_crop.shape[:2]
    if pol != "color" or bgr_crop is None or bgr_crop.ndim != 3 or h < 6 or w < 6:
        return _polar(gray_crop, pol), float(np.median(gray_crop)) < 165.0, False
    cb, cg, cr_c = cv2.split(bgr_crop)
    sat = cv2.subtract(cv2.max(cv2.max(cb, cg), cr_c), cv2.min(cv2.min(cb, cg), cr_c))
    if float((sat >= 28).mean()) < 0.02:
        return _polar(gray_crop, pol), float(np.median(gray_crop)) < 165.0, False

    iy0 = int(round(h * 0.16))
    iy1 = max(iy0 + 1, int(round(h * 0.84)))
    if w >= 20:
        ix0 = int(round(w * 0.04))
        ix1 = max(ix0 + 1, int(round(w * 0.96)))
    else:
        ix0, ix1 = 0, w
    core = bgr_crop[iy0:iy1, ix0:ix1].reshape(-1, 3).astype(np.float32)
    if core.shape[0] < 8:
        return _polar(gray_crop, pol), float(np.median(gray_crop)) < 165.0, False

    ci = core.astype(np.int32)
    q_idx = (ci[:, 0] >> 4) + ((ci[:, 1] >> 4) << 4) + ((ci[:, 2] >> 4) << 8)
    top_bin = int(np.bincount(q_idx, minlength=4096).argmax())
    c_bg0 = np.median(core[q_idx == top_bin], axis=0)
    d0 = np.linalg.norm(core - c_bg0, axis=1)
    in_bg = d0 <= 26.0
    c_bg = np.median(core[in_bg], axis=0) if int(in_bg.sum()) >= 8 else c_bg0

    bg_lum = float(0.114 * c_bg[0] + 0.587 * c_bg[1] + 0.299 * c_bg[2])
    bg_sat = float(c_bg.max() - c_bg.min())
    core_mx = core.max(1)
    core_mn = core.min(1)
    dark_neutral = float(((core_mx < 105.0) & ((core_mx - core_mn) < 40.0)).mean())
    if bg_lum >= 180.0 and dark_neutral >= 0.018:
        # 白地上の黒文字＋朱肉印影・蛍光ペン重なり: maxチャネル透過または原グレースケールで黒文字のみ保持
        base = cv2.max(cv2.max(cb, cg), cr_c) if bg_sat >= 35.0 else gray_crop
        return _polar(base, pol), False, False

    fg_thr = max(28.0, float(np.percentile(d0, 88)))
    fg_m = d0 >= fg_thr
    if int(fg_m.sum()) < 6:
        if bg_sat >= 35.0 or bg_lum < 180.0:
            return None, False, True
        return _polar(gray_crop, pol), False, False
    c_fg = np.median(core[fg_m], axis=0)
    vec = c_fg - c_bg
    dist = float(np.linalg.norm(vec))
    if dist < 26.0:
        if bg_sat >= 35.0 or bg_lum < 180.0:
            return None, False, True
        return _polar(gray_crop, pol), False, False

    u = vec / dist
    proj = ((bgr_crop.astype(np.float32) - c_bg) @ u) / dist
    gray_lin = np.clip(248.0 - np.clip(proj, -0.08, 1.08) * 224.0, 0, 255).astype(np.uint8)

    mb = max(2, min(h // 3, int(round(0.11 * h))))
    mb_x = max(2, min(w // 4, int(round(0.11 * h))))
    if h > 2 * mb and w > 2 * mb_x:
        bmask = (gray_lin < 185).astype(np.uint8)
        n_cc, lab, st, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        if n_cc > 1:
            interior = np.zeros((h, w), bool)
            interior[mb:h - mb, mb_x:w - mb_x] = True
            in_cnt = np.bincount(lab[interior], minlength=n_cc)
            tot_cnt = st[:, 4]
            edge_mask = np.zeros(n_cc, bool)
            edge_mask[np.unique(lab[0, :])] = True
            edge_mask[np.unique(lab[h - 1, :])] = True
            edge_mask[np.unique(lab[:, 0])] = True
            edge_mask[np.unique(lab[:, w - 1])] = True
            top_b = lab[:mb, :]
            bot_b = lab[h - mb:, :]
            lft_b = lab[:, :mb_x]
            rgt_b = lab[:, w - mb_x:]
            min_lr = max(4, int(0.45 * h))
            min_tb = max(6, int(0.28 * w))
            min_vh = max(6, int(0.72 * h))
            min_hw = max(10, int(0.35 * w))
            max_vw = max(3, mb_x + 1)
            max_hh = max(3, mb + 1)
            erase = np.zeros(n_cc, bool)
            for cid in range(1, n_cc):
                area_c = int(tot_cnt[cid])
                if area_c == 0 or not edge_mask[cid]:
                    continue
                comp_w = int(st[cid, cv2.CC_STAT_WIDTH])
                comp_h = int(st[cid, cv2.CC_STAT_HEIGHT])
                is_vborder = comp_w <= max_vw and comp_h >= min_vh
                is_hborder = comp_h <= max_hh and comp_w >= min_hw
                if not (is_vborder or is_hborder):
                    continue
                in_c = int(in_cnt[cid])
                if in_c == 0:
                    erase[cid] = True
                elif in_c < 0.35 * area_c:
                    lr_rows = max(int((lft_b == cid).any(1).sum()), int((rgt_b == cid).any(1).sum()))
                    tb_cols = max(int((top_b == cid).any(0).sum()), int((bot_b == cid).any(0).sum()))
                    if (is_vborder and lr_rows >= min_lr) or (is_hborder and tb_cols >= min_tb):
                        erase[cid] = True
            if erase.any():
                gray_lin[erase[lab]] = 248

    inner_g = gray_lin[iy0:iy1, ix0:ix1]
    if inner_g.size == 0 or float(np.percentile(inner_g, 96)) - float(np.percentile(inner_g, 4)) < 38.0:
        return None, False, True
    return gray_lin, (bg_lum < 165.0 or bg_sat >= 35.0), False


def crop_color_linear(bgr_crop, gray_crop, pol="median"):
    """色文字・色背景の切り抜きを線形色軸射影して高さ 32px に正規化する。空帯の場合は None を返す。"""
    proj_u8, trim_v, skip = project_color_crop_u8(bgr_crop, gray_crop, pol=pol)
    if skip or proj_u8 is None:
        return None
    return _finish(proj_u8, trim_v=trim_v)


def _bbox_has_chroma(bgr, q, pad=4):
    """3チャンネル透視変換(_warp)の前に、矩形範囲内に有彩色画素(sat >= 26)が実質存在するか O(N) で即判定する。"""
    H, W = bgr.shape[:2]
    x0 = max(0, int(math.floor(float(min(q[0][0], q[1][0], q[2][0], q[3][0])))) - pad)
    y0 = max(0, int(math.floor(float(min(q[0][1], q[1][1], q[2][1], q[3][1])))) - pad)
    x1 = min(W, int(math.ceil(float(max(q[0][0], q[1][0], q[2][0], q[3][0])))) + pad)
    y1 = min(H, int(math.ceil(float(max(q[0][1], q[1][1], q[2][1], q[3][1])))) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    sub = bgr[y0:y1:2, x0:x1:2] if ((x1 - x0) >= 24 and (y1 - y0) >= 16) else bgr[y0:y1, x0:x1]
    b_c, g_c, r_c = cv2.split(sub)
    sat = cv2.subtract(cv2.max(cv2.max(b_c, g_c), r_c), cv2.min(cv2.min(b_c, g_c), r_c))
    return cv2.countNonZero((sat >= 26).astype(np.uint8)) >= max(2, int(0.012 * sat.size))


def crop(g, q, pol="median", short_pad=False, bgr=None):
    """四角形 q(4 点)の行を、高さ 32 の白黒画像にする。縦長枠では常に短辺基準の余白(short_pad=True)を使い隣接列・バーコード混入を防ぐ。"""
    tall = is_tall(q)
    use_short = bool(short_pad or tall)
    a, w, h = _warp(g, q, use_short)
    if a is None: return None
    if tall: a = cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if pol == "color" and bgr is not None and bgr.ndim == 3 and _bbox_has_chroma(bgr, q):
        b_w, _, _ = _warp(bgr, q, use_short)
        if b_w is not None:
            if tall: b_w = cv2.rotate(b_w, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return crop_color_linear(b_w, a, pol)
    was_dark = float(np.median(a)) < 165.0
    return _finish(_polar(a, pol), trim_v=was_dark)


def restack(a):
    """縦組みの列の画像(地が明るい、字が暗い)→ 字ごとに切って横に並べ直した画像。
    多画・上下分離漢字(「二」「三」「告」「令」「会」「決」「議」等)の内部空白保持と、広字間表題(1.3p〜2.2p)の適応ピッチ分割に対応する。"""
    t = min(float(cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]), 210.0)
    ink = a < t; xs = np.where(ink.any(0))[0]; ys = np.where(ink.any(1))[0]
    if len(xs) < 3 or len(ys) < 3: return None
    x0, x1, top, bot = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1; p = x1 - x0
    if p < 4 or bot - top < 1.5 * p: return None
    sub_ink = ink[:, x0:x1]
    prof = sub_ink.sum(1).astype(np.float32)

    # 1. 連続インク行の素片を取り出し、同一漢字内の水平画間ギャップ(二・三・告・令・会等)をスパン制約でマージ
    on = np.where(prof > 0)[0]
    if len(on) == 0: return None
    raw_runs = []; s_y = p_y = int(on[0])
    for yy in on[1:]:
        yy = int(yy)
        if yy > p_y + 1:
            raw_runs.append([s_y, p_y + 1]); s_y = yy
        p_y = yy
    raw_runs.append([s_y, p_y + 1])

    blocks = [raw_runs[0]]
    for ny0, ny1 in raw_runs[1:]:
        py0, py1 = blocks[-1]
        gap = ny0 - py1
        comb_h = ny1 - py0
        if (gap <= 0.56 * p and comb_h <= 0.90 * p) or (gap <= 0.28 * p and comb_h <= 1.12 * p):
            blocks[-1][1] = ny1
        else:
            blocks.append([ny0, ny1])

    # 単字サイズブロックの中心間隔から実ピッチを推定(字間空き見出し対応)
    single_cs = [0.5 * (b0 + b1) for b0, b1 in blocks if 0.35 * p <= (b1 - b0) <= 1.25 * p]
    diffs = [single_cs[i + 1] - single_cs[i] for i in range(len(single_cs) - 1) if 0.70 * p <= (single_cs[i + 1] - single_cs[i]) <= 2.35 * p]
    pitch = float(np.median(diffs)) if len(diffs) >= 2 else float(p)
    split_ref = max(float(p), min(pitch, 1.35 * p))

    # 2. 接触した縦長ブロックのみインク極小谷で分割
    final_spans = []
    for b0, b1 in blocks:
        bh = b1 - b0
        if bh <= 1.38 * p:
            final_spans.append((b0, b1))
        else:
            y = b0
            while b1 - y > 1.38 * p:
                lo = int(round(y + 0.65 * p))
                hi = min(b1 - 2, int(round(y + 1.32 * split_ref)))
                if lo > hi:
                    break
                cand = np.arange(lo, hi + 1)
                y_cut = int(cand[(prof[cand] * 4.0 + np.abs(cand - (y + p)) / max(float(p), 1.0)).argmin()])
                final_spans.append((y, y_cut))
                y = y_cut
            if b1 > y:
                final_spans.append((y, b1))

    bg = int(np.median(a)); cells = []
    for s0, s1 in final_spans:
        sub_c = a[s0:s1, x0:x1]
        sub_b = sub_ink[s0:s1, :]
        ry = np.where(sub_b.any(1))[0]; rx = np.where(sub_b.any(0))[0]
        if len(ry) == 0 or len(rx) == 0:
            continue
        c = sub_c[int(ry[0]):int(ry[-1]) + 1, :]
        ch, cw = c.shape
        if ch < 2:
            continue
        # アスペクト比を壊さず p×p セルの中央に配置
        if ch > p or cw > p:
            sc = min(float(p) / max(ch, 1), float(p) / max(cw, 1))
            nh_c = max(2, min(p, int(round(ch * sc))))
            nw_c = max(2, min(p, int(round(cw * sc))))
            c = cv2.resize(c, (nw_c, nh_c), interpolation=cv2.INTER_AREA)
            ch, cw = c.shape
        pt = (p - ch) // 2; pb = p - ch - pt
        pl = (p - cw) // 2; pr = p - cw - pl
        if pt or pb or pl or pr:
            c = cv2.copyMakeBorder(c, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=bg)
        cells += [c, np.full((p, max(2, p // 10)), bg, np.uint8)]
    return cv2.copyMakeBorder(np.concatenate(cells, 1), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=bg) if cells else None


def crop_restack(g, q, pol="median", bgr=None):
    """縦に長い枠 q を、縦組みの列とみて「字ごとに切って横に並べ直した」行画像(高さ 32)にする。"""
    if not is_tall(q): return None
    a, w, h = _warp(g, q, True)
    if a is None: return None
    if pol == "color" and bgr is not None and bgr.ndim == 3:
        b_w, _, _ = _warp(bgr, q, True)
        if b_w is not None:
            proj_u8, _, skip = project_color_crop_u8(b_w, a, pol=pol)
            if skip or proj_u8 is None:
                return None
            st = restack(proj_u8)
            return None if st is None else _finish(st)
    st = restack(_polar(a, pol)); return None if st is None else _finish(st)


_VF = [(re.compile("(?<=[ァ-ヺ])[Il|](?![A-Za-z0-9])"), "ー"), (re.compile("(?<=[ァ-ヺ])1(?=[ァ-ヺ]|$)"), "ー")]


def fix_vertical(s):
    """縦組みの列を並べ直して読んだ行の直し: 縦組みの長音「ー」は縦の棒なので、カタカナの後ろの I・l・|・1 を「ー」にする。"""
    for p, r in _VF: s = p.sub(r, s)
    return s


# ---------- 読み取り ----------
_K = "ァ-ヺー"; _J = "一-龥"
_RULES = [(re.compile(p), r) for p, r in [
    (f"(?<=[{_K}])一(?=[{_K}]|$|[\\s、。・,.:)(/A-Za-z0-9-])", "ー"), (f"(?<=[{_J}])ー(?=[{_J}])", "一"), (f"^ー(?=[{_J}])", "一"),
    (f"(?<![{_J}])口(?=[{_K}])", "ロ"), (f"(?<=[{_K}])口(?![{_J}])", "ロ"), (f"(?<=[{_J}])ロ(?![{_K}])", "口"),
    (f"(?<![{_J}])力(?=[{_K}])", "カ"), (f"(?<=[{_K}])力(?![{_J}])", "カ"), (f"(?<=[{_J}])カ(?![{_K}月所国年条回])", "力"),
    (f"(?<=[{_K}])二(?=[{_K}])", "ニ"), (f"(?<=[{_K}])工(?=[{_K}])", "エ"), (f"(?<![{_K}])エ(?=[事場程数期法学業作])", "工"), (f"(?<=[{_J}])エ(?![{_K}])", "工"),
    (f"(?<=[{_K}])夕(?=[{_K}]|$)", "タ"), (f"(?<=[{_K}])卜(?![{_J}])", "ト"), (f"(?<=[{_K}])八(?=[{_K}])", "ハ"),
    (f"(?<![ぁ-ん])べ(?=[{_K}])", "ベ"), (f"(?<=[{_K}])べ(?![ぁ-ん])", "ベ"), (f"(?<![ぁ-ん])ぺ(?=[{_K}])", "ペ"), (f"(?<=[{_K}])ぺ(?![ぁ-ん])", "ペ"),
    (f"(?<=[ぁ-ん])ベ(?![{_K}])", "べ"), (f"(?<![{_K}])ベ(?=[ぁ-ん])", "べ")]]


def fix_kana(s):
    for p, r in _RULES: s = p.sub(r, s)
    return s


_O1 = re.compile(r"(?<=[0-9])[Oo](?=[0-9.,/:\-]|$|[^A-Za-z])"); _O2 = re.compile(r"(?<=[A-Z0-9])O(?=0)"); _O3 = re.compile(r"(?<![A-Za-z])([A-Z]{2,})O([0-9])(?![0-9A-Za-z])"); _O4 = re.compile(r"(?<![A-Za-z0-9])([A-Z])O([0-9]{2})(?![0-9A-Za-z])")


def fix_o0(s):
    if "O" not in s and "o" not in s: return s
    for _ in range(3):
        t = _O2.sub("0", _O1.sub("0", s))
        if t == s: break
        s = t
    return _O4.sub(lambda m: m.group(1) + "0" + m.group(2), _O3.sub(lambda m: m.group(1) + "0" + m.group(2), s))


_K2 = "ァ-ヺー"
_RULES2 = [(re.compile(p), r) for p, r in [
    (f"(?<=[{_K2}])夕(?![刊方食日暮焼陽立凪飯映闇涼顔景])", "タ"), (f"(?<![今昨明毎朝])夕(?=[{_K2}])", "タ"),
    (f"(?<![{_K2}])ー(?=[一-龥つ])", "一"), ("(?<=[にをがはもでとの、])ー$", "一"),
    (f"ヘ(?![{_K2}])", "へ"),
    (f"(?<=[ぁ-ん])カ(?![{_K2}月所国年条回])", "力"), ("(?<=ン[グドト])カ(?=[をがはも、。」)の強]|$)", "力"), ("(?<=ション)カ(?=[をがはも、。」)の強]|$)", "力"),
    ("(?<=[0-9])力(?=[年月所国条])", "カ"),
    (f"(?<![一-龥])工(?=[{_K2}])", "エ"), ("(?<=ゼ)口", "ロ"), ("(?<=窓)ロ", "口"), ("(?<=切り)ロ", "口"), (f"(?<![{_K2}])ニ(?=[つ人])", "二"),
    ("(?<![A-Za-z0-9])([A-Z]{2,4})0(?![A-Za-z0-9.,%-])", "\\1O"), ("(?<![A-Za-z0-9])C00(?![A-Za-z0-9.,%-])", "COO"),
    ("(?<=[0-9]{2})O(?![a-z])", "0"), ("^O(?=[件円名人社個])", "0"),
    ("(?<=[A-Z])l(?![a-z])", "I"), ("(?<![A-Za-z])l(?=oT)", "I")]]


def fix_kana2(s):
    for p, r in _RULES2: s = p.sub(r, s)
    return s


_SEMI = str.maketrans("パピプペポ", "バビブベボ")
_plain = lambda t: t.translate(_SEMI)
_KRUN = re.compile("[ァ-ヺー]{3,}")


def word_table(words=None):
    seen = {}
    for w in words or []: seen.setdefault(_plain(w), set()).add(w)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1 and len(k) >= 4}


def fix_words(s, table=None):
    if not table: return s
    def one(m):
        t = m.group(0); k = _plain(t); out = list(t)
        for kw, w in table.items():
            i = k.find(kw)
            while i >= 0: out[i:i + len(w)] = w; i = k.find(kw, i + len(kw))
        return "".join(out)
    return _KRUN.sub(one, s)


FIXES = {"kana": fix_kana, "o0": fix_o0, "kana2": fix_kana2, "words": fix_words}


def _pb_varint(v):
    out = bytearray()
    v = int(v)
    if v < 0:
        v += 1 << 64
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _pb_field(num, wire, payload):
    tag = _pb_varint((num << 3) | wire)
    return (tag + _pb_varint(payload)) if wire == 0 else (tag + _pb_varint(len(payload)) + payload)


def _make_gemm_onnx_bytes(W, b, k_top=9):
    """外部 onnx パッケージに依存せず、ORT MLAS の AVX2/AVX-512 Gemm + TopK + LogSumExp 正規化を1グラフに融合した protobuf を生成する。
    Python 側へ巨大な [M, N] ロジット行列(数十MB)を返さず、上位 k_top トークンと exp 和のみを C++ 内で完結させる。"""
    W = np.ascontiguousarray(W, dtype="<f4")
    b = np.ascontiguousarray(b, dtype="<f4")
    K, N = W.shape
    k_eff = min(max(2, int(k_top)), N)
    mk_t = lambda nm, a, dt=1: b"".join(_pb_field(1, 0, d) for d in a.shape) + _pb_field(2, 0, dt) + _pb_field(8, 2, nm) + _pb_field(9, 2, a.tobytes())
    def mk_vi(nm, dt, dims):
        d_pb = b"".join(_pb_field(1, 2, _pb_field(2, 2, d) if isinstance(d, bytes) else _pb_field(1, 0, int(d))) for d in dims)
        return _pb_field(1, 2, nm) + _pb_field(2, 2, _pb_field(1, 2, _pb_field(1, 0, dt) + _pb_field(2, 2, d_pb)))
    mk_ai = lambda nm, val: _pb_field(1, 2, nm) + _pb_field(3, 0, val) + _pb_field(20, 0, 2)
    n_gemm = _pb_field(1, 2, b"x") + _pb_field(1, 2, b"W") + _pb_field(1, 2, b"b") + _pb_field(2, 2, b"y") + _pb_field(4, 2, b"Gemm")
    n_topk = (
        _pb_field(1, 2, b"y") + _pb_field(1, 2, b"k_t") + _pb_field(2, 2, b"tv") + _pb_field(2, 2, b"ti") + _pb_field(4, 2, b"TopK")
        + _pb_field(5, 2, mk_ai(b"axis", 1)) + _pb_field(5, 2, mk_ai(b"largest", 1)) + _pb_field(5, 2, mk_ai(b"sorted", 1))
    )
    n_slice = _pb_field(1, 2, b"tv") + _pb_field(1, 2, b"s0") + _pb_field(1, 2, b"s1") + _pb_field(1, 2, b"ax1") + _pb_field(2, 2, b"mx") + _pb_field(4, 2, b"Slice")
    n_sub = _pb_field(1, 2, b"y") + _pb_field(1, 2, b"mx") + _pb_field(2, 2, b"d") + _pb_field(4, 2, b"Sub")
    n_exp = _pb_field(1, 2, b"d") + _pb_field(2, 2, b"e") + _pb_field(4, 2, b"Exp")
    n_rsum = _pb_field(1, 2, b"e") + _pb_field(1, 2, b"ax1") + _pb_field(2, 2, b"sum_z") + _pb_field(4, 2, b"ReduceSum") + _pb_field(5, 2, mk_ai(b"keepdims", 0))
    nodes = b"".join(_pb_field(1, 2, nd) for nd in (n_gemm, n_topk, n_slice, n_sub, n_exp, n_rsum))
    inits = (
        _pb_field(5, 2, mk_t(b"W", W, 1))
        + _pb_field(5, 2, mk_t(b"b", b, 1))
        + _pb_field(5, 2, mk_t(b"k_t", np.array([k_eff], dtype="<i8"), 7))
        + _pb_field(5, 2, mk_t(b"s0", np.array([0], dtype="<i8"), 7))
        + _pb_field(5, 2, mk_t(b"s1", np.array([1], dtype="<i8"), 7))
        + _pb_field(5, 2, mk_t(b"ax1", np.array([1], dtype="<i8"), 7))
    )
    outs = (
        _pb_field(12, 2, mk_vi(b"ti", 7, [b"M", k_eff]))
        + _pb_field(12, 2, mk_vi(b"tv", 1, [b"M", k_eff]))
        + _pb_field(12, 2, mk_vi(b"sum_z", 1, [b"M"]))
    )
    graph = nodes + _pb_field(2, 2, b"head_fused") + inits + _pb_field(11, 2, mk_vi(b"x", 1, [b"M", K])) + outs
    return _pb_field(1, 0, 8) + _pb_field(7, 2, graph) + _pb_field(8, 2, _pb_field(2, 0, 13))


def _straighten_line(a):
    """一貫した線形傾きを持つ長文行(h=32, w>=192)のみ8区間重心フィットで水平化・縦解像度を回復する。"""
    h, w = a.shape
    if h != 32 or w < 192:
        return a
    step = w // 8
    ink = a[:, :8 * step].reshape(h, 8, step) < 140
    mass = ink.sum(axis=2)
    counts = mass.sum(axis=0)
    if counts.min() < 16:
        return a
    centers = (np.arange(h) @ mass) / counts
    if np.ptp(centers) < 5:
        return a
    left, right = np.triu_indices(8, 2)
    drift = 8 * np.median((centers[right] - centers[left]) / (right - left))
    if not 6 <= abs(drift) <= min(24, 0.07 * w):
        return a
    slope = drift / (8 * step)
    intercept = np.median(centers - drift * (np.arange(8) + 0.5) / 8)
    if np.count_nonzero(np.abs(centers - intercept - slope * step * (np.arange(8) + 0.5)) < 2) < 6:
        return a
    y, x = np.nonzero(a < 140)
    offset = y - slope * x
    lo, hi = np.percentile(offset, (2, 98))
    height = hi - lo + 1
    if not 7 <= height <= 21 or height > 0.82 * (y.max() - y.min() + 1):
        return a
    scale = min(2.5, 23 / height, 4800 / w)
    mat = np.array([[scale, 0, 0], [-scale * slope, scale, 15.5 - scale * (lo + hi) / 2]])
    return cv2.warpAffine(a, mat, (round(w * scale), 32), flags=cv2.INTER_CUBIC, borderValue=255)


class LineReader:
    """行画像(高さ 32、白黒)の一覧 → (文字の一覧, 自信の一覧)。"""
    def __init__(self, onnx, threads=4, fix=False, pool=None, words=None, straighten=False):
        self.pool = pool; self.straighten = bool(straighten)
        # BiGRU + QDQ 1次元系列モデルは intra_op 並列だと各時刻バリア(Linux VM futex)の同期コストが支配的になるため、
        # 複数スレッド利用時は intra_op=1 に固定し、独立した幅バケットを LPT 分割してバケット並列実行する。
        self._bworkers = max(1, int(threads or 1))
        self._bpool = _get_bucket_pool() if self._bworkers >= 2 else None
        intra_th = 1 if (self._bworkers >= 2 or pool is not None) else self._bworkers
        so = ort_opts(intra_th, arena=True)
        self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
        with open(os.path.join(os.path.dirname(os.path.abspath(onnx)), "chars.txt"), encoding="utf-8") as vocab:
            self.chars = vocab.read().rstrip("\n")
        self.fix = fix
        tb = word_table(words); self.fixes = [(lambda s_, f=FIXES[k]: f(s_, tb)) if k == "words" else FIXES[k] for k in (("kana", "o0") if fix is True else (fix or ()))]
        self.head = None; self.head_sess = None; self._head_k = 9; self.nc = [0, 0]
        if [o.name for o in self.sess.get_outputs()] == ["emb", "zb"]:
            md = self.sess.get_modelmeta().custom_metadata_map
            mdir = os.path.dirname(os.path.abspath(onnx))
            with np.load(os.path.join(mdir, md.get("head", "line_head.npz"))) as h:
                W_h = h["W"].astype(np.float32, copy=True)
                b_h = h["b"].astype(np.float32, copy=True)
                tau = float(md.get("tau", h["tau"]))
            dp = os.path.join(mdir, "line_head_delta.json")
            if not os.path.isfile(dp) and os.path.basename(mdir) == "g4_clean":
                dp = os.path.join(os.path.dirname(mdir), "g4_clean_qat_int8", "line_head_delta.json")
            if os.path.isfile(dp):
                import base64, json as _json
                with open(dp, encoding="utf-8") as f_delta:
                    d_obj = _json.load(f_delta)
                if d_obj.get("model", os.path.basename(mdir)) == os.path.basename(mdir):
                    rows_d = d_obj["rows"]
                    sc_d = np.asarray(d_obj["scales"], dtype=np.float32)[:, None]
                    q_d = np.frombuffer(base64.b64decode(d_obj["q_dW_b64"]), dtype=np.int8).reshape(len(rows_d), int(d_obj["dim"]))
                    W_h[rows_d] += q_d.astype(np.float32) * sc_d
                    b_h[rows_d] += np.asarray(d_obj["db"], dtype=np.float32)
            W_t = np.ascontiguousarray(W_h.T, dtype=np.float32)
            b_v = np.ascontiguousarray(b_h, dtype=np.float32)
            self.head = (W_t, b_v, tau)
            self.head_sess = ort.InferenceSession(_make_gemm_onnx_bytes(W_t, b_v, k_top=self._head_k), ort_opts(intra_th, arena=True), providers=["CPUExecutionProvider"])

    @property
    def frac(self): return self.nc[0] / max(self.nc[1], 1)

    def _fix(self, s):
        for f in self.fixes: s = f(s)
        return s

    def __call__(self, crops): out, conf, self.raw = self.run(crops); return out, conf

    def run(self, crops, return_margin=False, return_topk=0):
        n_crops = len(crops)
        if not n_crops:
            res = ([], np.zeros(0), [])
            if return_margin and return_topk: return (*res, np.zeros(0, np.float32), [])
            if return_margin: return (*res, np.zeros(0, np.float32))
            if return_topk: return (*res, [])
            return res
        if self.straighten:
            crops = [_straighten_line(c) for c in crops]
        widths = [c.shape[1] for c in crops]
        out = [""] * n_crops; conf = np.zeros(n_crops); raw_ = [None] * n_crops; margins = np.zeros(n_crops, np.float32) if return_margin else None; topks = [None] * n_crops if return_topk else None
        order_ = np.argsort(widths, kind="stable")
        pad = 8 if self.head is not None else 0
        base_bks = []; idx = 0; PIX_BUDGET = 32768; MAX_B = 64; MAX_WASTE = 0.16
        while idx < n_crops:
            s = idx; sum_w = widths[order_[idx]]; w0 = (sum_w + pad + 15) // 16 * 16; w_cur = w0; idx += 1
            while idx < n_crops and (idx - s) < MAX_B:
                wi = widths[order_[idx]]; nw = (wi + pad + 15) // 16 * 16; cnt = idx - s + 1
                if cnt * nw > PIX_BUDGET: break
                if nw > w_cur and ((cnt >= 4 and (cnt * nw - (sum_w + wi)) > MAX_WASTE * (sum_w + wi)) or nw - w0 >= 256): break
                sum_w += wi; w_cur = nw; idx += 1
            base_bks.append((order_[s:idx], w_cur))
        exec_pool = self.pool if self.pool is not None else self._bpool
        nw_eff = max(self._bworkers, 4 if self.pool is not None else 1) if exec_pool is not None else 1
        if nw_eff >= 2 and n_crops >= 2:
            tot_bw = sum(len(ids) * w for ids, w in base_bks)
            target_bw = max(512, tot_bw // (nw_eff * 2))
            buckets = []
            for ids, w in base_bks:
                max_b = max(1, target_bw // max(w, 16))
                if len(ids) > max_b:
                    n_ch = (len(ids) + max_b - 1) // max_b
                    for ci in range(n_ch):
                        sub = ids[ci * len(ids) // n_ch : (ci + 1) * len(ids) // n_ch]
                        if len(sub):
                            # 親バケット幅 w を維持することでスレッド数に依存しない完全決定論的な BiGRU 出力を保証する
                            buckets.append((sub, w))
                else:
                    buckets.append((ids, w))
            buckets.sort(key=lambda bw: -(len(bw[0]) * bw[1]))
        else:
            buckets = base_bks
        inv255 = np.float32(1.0 / 255.0)

        def one(bucket):
            ids, w = bucket; x = np.ones((len(ids), 1, 32, w), np.float32)
            for k, i in enumerate(ids): np.multiply(crops[i], inv255, out=x[k, 0, :, :widths[i]], casting="unsafe")
            o = self.sess.run(None, {"image": x})
            mg = None; f_emb = None; raw_lg = None; x_act_keep = None; act_idx = None
            ti_act = None; tv_act = None; lse_act = None; st_act = 0; st_tot = 0
            if self.head is not None:
                f, zb = o; f_emb = f; W, b, tau = self.head; T = zb.shape[1]; lg = np.zeros(zb.shape, np.int64); pm = np.ones(zb.shape, np.float32)
                m = zb > tau
                ns = [min(T, (widths[i] * T + w - 1) // w + 1) for i in ids]
                for k, n in enumerate(ns): m[k, n:] = False
                n_act = int(m.sum()); st_act = n_act; st_tot = sum(ns)
                if n_act:
                    x_act = np.ascontiguousarray(f.transpose(0, 2, 1)[m], dtype=np.float32)
                    if self.head_sess is not None:
                        ti_act, tv_act, sum_z = self.head_sess.run(None, {"x": x_act})
                        lg[m] = ti_act[:, 0]
                        pm[m] = np.float32(1.0) / sum_z
                        if return_margin:
                            mg = np.full(zb.shape, np.float32(1e9), np.float32)
                            mg[m] = tv_act[:, 0] - tv_act[:, 1]
                        if return_topk:
                            if int(return_topk) > self._head_k - 1:
                                x_act_keep = x_act
                            act_idx = np.full(zb.shape, -1, np.int32)
                            act_idx[m] = np.arange(n_act, dtype=np.int32)
                            lse_act = tv_act[:, 0] + np.log(sum_z)
                    else:
                        z = x_act @ W + b
                        if return_topk:
                            x_act_keep = x_act
                            act_idx = np.full(zb.shape, -1, np.int32)
                            act_idx[m] = np.arange(n_act, dtype=np.int32)
                        if return_margin:
                            top2 = np.partition(z, -2, axis=1)[:, -2:]
                            mg = np.full(zb.shape, np.float32(1e9), np.float32); mg[m] = top2[:, 1] - top2[:, 0]
                            mx = top2[:, 1:2]; j = z.argmax(1)
                        else:
                            j = z.argmax(1); mx = z[np.arange(n_act), j][:, None]
                        z -= mx; np.exp(z, out=z); sum_z = z.sum(1); lg[m] = j; pm[m] = np.float32(1.0) / sum_z
                        if return_topk:
                            lse_act = mx[:, 0] + np.log(sum_z)
            elif len(o) == 2: lg, pm = o
            else:
                raw = o[0]; raw_lg = raw
                if return_margin:
                    top2 = np.partition(raw, -2, axis=1)[:, -2:, :]
                    mg = top2[:, 1, :] - top2[:, 0, :]
                    mx = top2[:, 1:2, :]
                else:
                    mx = raw.max(1, keepdims=True)
                e = np.exp(raw - mx); pm = (e / e.sum(1, keepdims=True)).max(1); lg = raw.argmax(1)
            T = lg.shape[1]
            for k, i in enumerate(ids):
                n = min(T, (widths[i] * T + w - 1) // w + 1); row = lg[k][:n]; nb = row > 0; first = nb.copy(); first[1:] &= row[1:] != row[:-1]; t = [self.chars[c - 1] for c in row[first]]
                raw_[i] = (row, pm[k][:n]); txt_s = self._fix("".join(t)); out[i] = txt_s; conf[i] = float(pm[k][:n][nb].mean()) if nb.any() else 0.0
                if return_margin:
                    margins[i] = float(mg[k][:n][nb].min()) if (mg is not None and nb.any()) else 0.0
                if return_topk:
                    pos = np.nonzero(first)[0]
                    if len(self.fixes) == 0 and len(pos) == len(txt_s) and len(pos) > 0 and (f_emb is not None or raw_lg is not None):
                        K = int(return_topk); t_bests = []
                        for p0 in pos:
                            ch_id = int(row[p0]); p1 = int(p0) + 1
                            while p1 < n and row[p1] == ch_id: p1 += 1
                            tb = int(p0) + int(np.argmax(pm[k][p0:p1]))
                            t_bests.append((tb, float(pm[k][tb]), ch_id))
                        unc_i = [ri for ri, (_, p1v, _) in enumerate(t_bests) if p1v < 0.96]
                        if not unc_i:
                            topks[i] = None
                        else:
                            tk = [([cid], [0.0], p1v) for _, p1v, cid in t_bests]
                            if act_idx is not None:
                                W_h0, b_h0, _ = self.head
                                use_fused_tk = (ti_act is not None) and (K <= self._head_k - 1)
                                for ri in unc_i:
                                    tb, p1v, _ = t_bests[ri]
                                    ai = int(act_idx[k, tb])
                                    if ai >= 0 and use_fused_tk:
                                        r_i = ti_act[ai]; r_v = tv_act[ai]; lse = float(lse_act[ai])
                                        km = r_i != 0
                                        ti_sel = r_i[km][:K]; tv_sel = r_v[km][:K]
                                        tk[ri] = ([int(x) for x in ti_sel], [float(vx - lse) for vx in tv_sel], p1v)
                                        continue
                                    if ai >= 0 and x_act_keep is not None:
                                        v = x_act_keep[ai] @ W_h0 + b_h0; lse = float(lse_act[ai])
                                    else:
                                        v = f_emb[k, :, tb] @ W_h0 + b_h0
                                        mxv = float(v.max()); lse = mxv + float(np.log(np.exp(v - mxv).sum()))
                                    ti = np.argpartition(v[1:], -K)[-K:] + 1
                                    ti = ti[np.argsort(-v[ti])]
                                    tk[ri] = ([int(x) for x in ti], [float(v[x] - lse) for x in ti], p1v)
                            else:
                                t_unc = [t_bests[ri][0] for ri in unc_i]
                                V_mat = raw_lg[k, :, t_unc].T
                                for u_pos, ri in enumerate(unc_i):
                                    v = V_mat[u_pos]; p1v = t_bests[ri][1]
                                    mxv = float(v.max()); lse = mxv + float(np.log(np.exp(v - mxv).sum()))
                                    ti = np.argpartition(v[1:], -K)[-K:] + 1
                                    ti = ti[np.argsort(-v[ti])]
                                    tk[ri] = ([int(x) for x in ti], [float(v[x] - lse) for x in ti], p1v)
                            topks[i] = tk
                    else:
                        topks[i] = None
            return st_act, st_tot
        if exec_pool is not None and len(buckets) > 1:
            # 同時実行数を指定スレッド数(nw_eff)に抑える: 処理量の多い順に最も空いている組へ割り当て(LPT)、各組は直列に実行する。
            # プールの空きワーカー数だけ同時に走ると、指定より多くのコアを使い、押印・補完の並行処理と取り合いになる。
            n_grp = min(nw_eff, len(buckets)); groups = [[] for _ in range(n_grp)]; loads = [0] * n_grp
            for bk in buckets:
                gi = loads.index(min(loads)); groups[gi].append(bk); loads[gi] += len(bk[0]) * bk[1]
            run_g = lambda grp: [one(bk) for bk in grp]
            futs = [exec_pool.submit(run_g, grp) for grp in groups[1:]]
            stats_b = run_g(groups[0]) + [st for f in futs for st in f.result()]
        else:
            stats_b = [one(b) for b in buckets]
        for sa, st in stats_b:
            self.nc[0] += sa; self.nc[1] += st
        if return_margin and return_topk: return (out, conf, raw_, margins, topks)
        if return_margin: return (out, conf, raw_, margins)
        if return_topk: return (out, conf, raw_, topks)
        return (out, conf, raw_)


def read_page(g, boxes, reader, t=None, info=None, pol="median"):
    """g: 白黒のページ画像、boxes: 行の四角形(4 点)の一覧 → [{box, text, conf}](段組認識読み順)。"""
    Q = np.asarray(boxes, np.float32).reshape(-1, 4, 2)
    if len(Q) == 0: return []
    t0 = time.time(); bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q
    if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q, pol) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k] for k in keep]; t1 = time.time()
    if not keep: return []
    rd, cf = reader(cs); flip = lambda c: np.ascontiguousarray(c[::-1, ::-1]); o = np.argsort([-c.shape[1] for c in cs], kind="stable"); probe = o[np.unique(np.linspace(0, len(o) - 1, min(24, len(o))).round().astype(int))].tolist(); _, cf2 = reader([flip(cs[k]) for k in probe])
    up = (cf2 - cf[probe]).mean() > 0.03 and (cf2 > cf[probe]).mean() >= 0.6
    if up: cs = [flip(c) for c in cs]; rd, cf = reader(cs)
    if info is not None: info.update(side=bool(side), up=bool(up))
    low = [k for k in range(len(cs)) if cf[k] < 0.6 and cs[k].shape[1] >= 48]
    if low:
        r2, c2 = reader([flip(cs[k]) for k in low])
        for k, a, b in zip(low, r2, c2):
            if b > cf[k] + 0.15 and len(a) >= 2: rd[k] = a; cf[k] = b
    if t is not None: t[1] += t1 - t0; t[2] += time.time() - t1
    out = [{"box": [[round(float(v), 1) for v in p] for p in Q[k]], "text": r, "conf": round(float(c), 3)} for k, r, c in zip(keep, rd, cf) if r]
    rot = (1 if side else 0) + (2 if up else 0)
    try:
        from page_pool import reading_order, rot_pts
        if rot == 0:
            return reading_order(out)
        H_p, W_p = g.shape[:2]
        tmp = [{"box": rot_pts(o["box"], rot, W_p, H_p).tolist(), "_orig": o} for o in out]
        return [x["_orig"] for x in reading_order(tmp)]
    except Exception:
        key = [lambda b: (b[:, 1].min(), b[:, 0].min()), lambda b: (-b[:, 0].max(), b[:, 1].min()), lambda b: (-b[:, 1].max(), -b[:, 0].max()), lambda b: (b[:, 0].min(), -b[:, 1].max())][rot]
        return sorted(out, key=lambda o: (round(key(np.array(o["box"]))[0] / 12), key(np.array(o["box"]))[1]))


class OcrPipe:
    def __init__(self, line_onnx, det_onnx, threads=4, det_limit=1280, pol="median", two_scale=False):
        self.read = LineReader(line_onnx, threads); self.det = PPDet(threads, det_limit) if det_onnx == "pp" else LineDet(det_onnx, threads, det_limit); self.pol = pol; self.two_scale = two_scale; self.t = [0.0, 0.0, 0.0]

    def __call__(self, bgr):
        g = ocr_to_gray(bgr, self.pol) if bgr.ndim == 3 else bgr
        g = preprocess_page_gray(g, bgr if bgr.ndim == 3 else None)
        t = time.time(); boxes = self.det(g)
        if self.two_scale == "stuck" and isinstance(self.det, LineDet):
            sp = split_stuck(self.det, g, boxes); boxes = sp if sp is not None else boxes
            boxes = coalesce_inline_boxes(g, boxes)
        self.t[0] += time.time() - t
        return read_page(g, boxes, self.read, self.t, pol=self.pol)


if __name__ == "__main__":
    pipe = OcrPipe(sys.argv[1], sys.argv[2])
    for f in sys.argv[3:]:
        t = time.time(); res = pipe(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)); print(f"== {f}: {len(res)} 行, {time.time() - t:.2f} 秒")
        for o in res: print("  ", o["text"])
        json.dump(res, open(f.rsplit(".", 1)[0] + ".ocr.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("内訳(秒): 検出 %.2f, 切り抜き %.2f, 読み取り %.2f" % tuple(pipe.t))
