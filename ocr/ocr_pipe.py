"""軽量 OCR(CPU、onnxruntime と OpenCV だけで動く): ページ画像 → 行ごとの (位置, 文字, 自信)。
  行の検出 = 自作の検出モデル(det.onnx)。読み取り = 自作の行モデル(line_fast.onnx と、同じ場所の chars.txt)。PP-OCRv5 などの外部の OCR 部品は使わない。
usage(単体): python ocr_pipe.py LINE.onnx DET.onnx IMAGE [IMAGE ...]   → 読んだ行を表示し、IMAGE と同じ場所に *.ocr.json を書く
  DET.onnx の代わりに pp と書くと、検出だけ PP-OCRv5(rapidocr が必要)を使う(比較用)。"""
import json, math, os, re, sys, time
import numpy as np, cv2, onnxruntime as ort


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
    """onnxruntime のセッション設定。計算の合間にスレッドが空回りして待つ動き(既定で有効)を止める。止めると CPU の使用量が大きく減る(待ち時間はほぼ変わらない)。ORT_SPIN=1 で今までどおり。
    計算に使ったメモリは毎回返す(メモリ 8GB の PC でも動くように。OCR_LOWMEM=0 で、全モデルで取っておく動きに戻る)。
    既定(OCR_LOWMEM=1)では、行など小さな固定高さモデル(arena=True)のみ共有かつ上限付きの環境アリーナを使い、巨大なページ全体の検出モデルだけ毎回返して最大メモリを抑えつつ速度を取り戻す。"""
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
    """核の地図 → 行の四角形の一覧([N, 4, 2]、検出にかけた画像の画素)と、それぞれの確からしさ。
    核 = 各行の中央の帯(高さの 50%)。かたまりごとに最小の外接長方形を取り、短い辺の方向を「行の高さ」(モデルが予測した高さ。核の太さの 1.6〜2.8 倍に収める)に広げ、長い辺の方向を核の切り詰め分だけ伸ばす。
    pad は読み取り用の余白(高さに対する割合)。raw=True なら余白なし(インクの外接四角形の予測)。"""
    m = (prob > th).astype(np.uint8); n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1: return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float64); hs = np.bincount(lab.ravel(), weights=hmap.ravel(), minlength=n) / np.maximum(cnt, 1) * 32.0; ps = np.bincount(lab.ravel(), weights=prob.ravel(), minlength=n) / np.maximum(cnt, 1); out = []; sc = []
    for k in range(1, n):
        if cnt[k] < min_area: continue
        x, y, w, h = stats[k, :4]; ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k); pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        if len(pts) >= 3 and min(w, h) > 1: (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
        else: (cx, cy), (a, b), ang = (x + (w - 1) / 2, y + (h - 1) / 2), (w - 1, h - 1), 0.0
        a += 1; b += 1; t = np.deg2rad(ang); u = np.array([np.cos(t), np.sin(t)]); v = np.array([-u[1], u[0]])   # a は u 方向、b は v 方向の長さ(地図の升目)
        if b > a: a, b = b, a; u, v = v, -u
        a *= s; b *= s; H = float(np.clip(hs[k], 1.6 * b, 2.8 * b)); L = a + 0.5 * H if a + 0.5 * H >= 1.25 * H else a / 0.6
        if not raw: L += 2 * pad_x * H; H *= 1 + 2 * pad_y
        c = (np.array([cx, cy]) + 0.5) * s; out.append(order(np.array([c - L / 2 * u - H / 2 * v, c + L / 2 * u - H / 2 * v, c + L / 2 * u + H / 2 * v, c - L / 2 * u + H / 2 * v]))); sc.append(ps[k])
    return np.array(out, np.float32).reshape(-1, 4, 2), np.array(sc, np.float32)


class LineDet:
    """ページ画像 → 行の四角形(元の画像の画素、[N, 4, 2])。"""
    def __init__(self, onnx, threads=4, limit=1280, th=0.3, pad_x=None, pad_y=None):   # しきい値と余白は、検証データの開発用の半分で選んだ値
        so = ort_opts(threads); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); self.limit = limit; self.th = th
        self.pad_x = float(os.environ.get("PADX", 0.2)) if pad_x is None else pad_x; self.pad_y = float(os.environ.get("PADY", 0.08)) if pad_y is None else pad_y

    def __call__(self, g, return_score=False, up=1.0, limit=None):
        """up: 探すときの画像を、ふだんの何倍の大きさにするか(2.0 なら、元の画像の 2 倍までは拡大もする。小さい字・縦組みの列を拾い直す 2 回目の検出用)。"""
        if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        lim = self.limit if limit is None else int(limit)
        h, w = g.shape; r = up * min(1.0, lim / max(h, w)); nw, nh = max(32, int(round(w * r / 32)) * 32), max(32, int(round(h * r / 32)) * 32); a = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC if r > 1 else cv2.INTER_LINEAR)
        if up > 1.0 and nw * nh > 1.15 * lim ** 2: Q, sc = self._bands(a, limit=lim)   # 拡大して探すときは、メモリを抑えるために横長の帯に分ける
        else: Q, sc = self._one(a)
        Q = Q * np.array([w / nw, h / nh], np.float32); return (Q, sc) if return_score else Q

    def local(self, g, rects, up=2.0, limit=None):
        """ページの一部(rects = [(x0, y0, x1, y1)]、元の画像の画素)だけを、up 倍の大きさで探す(detect.two_scale = "local" の 2 回目)。→ 範囲ごとの枠 [[N, 4, 2], …](元の画像の画素)"""
        lim = self.limit if limit is None else int(limit)
        H, W = g.shape; r = up * min(1.0, lim / max(H, W)); out = []
        for x0, y0, x1, y1 in rects:
            c = g[y0:y1, x0:x1]; h, w = c.shape; nw, nh = max(96, int(round(w * r / 32)) * 32), max(96, int(round(h * r / 32)) * 32); a = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC if r > 1 else cv2.INTER_LINEAR)
            Q, _ = self._bands(a, limit=lim) if nw * nh > 1.15 * lim ** 2 else self._one(a); out.append(Q * np.array([w / nw, h / nh], np.float32) + np.array([x0, y0], np.float32))
        return out

    def _one(self, a):
        o = self.sess.run(None, {"image": (a.astype(np.float32) / 255.0)[None, None]})[0][0]; return boxes_from_map(o[0], o[1], th=self.th, pad_x=self.pad_x, pad_y=self.pad_y)

    def _bands(self, a, ov=256, limit=None):
        """大きい画像を、上下に重なり(ov 画素)のある横長の帯に分けて探す(1 回に使うメモリを、ふだんの検出と同じくらいに抑える)。
        横書きの行は帯の境目で切れない(重なりの中で、どちらかの帯に丸ごと入る)。境目で切れた枠(縦に長い列)は、上下の切れ端をつなぐ。"""
        lim = self.limit if limit is None else int(limit)
        nh, nw = a.shape; n = 2
        while True:
            bh = int(np.ceil((nh + (n - 1) * ov) / n / 32)) * 32
            if bh * nw <= 1.15 * lim ** 2 or bh <= 2 * ov: break
            n += 1
        y0s = [int(round(k * (nh - bh) / (n - 1) / 32)) * 32 for k in range(n)]; whole = []; cut = []; S = []
        for k, y0 in enumerate(y0s):
            Q, sc = self._one(a[y0:y0 + bh])
            for q, c in zip(Q, sc):
                q = q + np.array([0, y0], np.float32); mt = q[:, 1].min() - y0 if k > 0 else 1e9; mb = y0 + bh - q[:, 1].max() if k < n - 1 else 1e9   # 帯の境目までの距離
                (cut if min(mt, mb) <= 8 else whole).append((q, float(c), k, mt <= 8, mb <= 8, min(mt, mb)))
        bb = lambda q: (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()); hit = lambda q, b: b[0] <= q[:, 0].mean() <= b[2] and b[1] <= q[:, 1].mean() <= b[3]; out = []; B = []
        for q, c, k, _, _, _ in sorted(whole, key=lambda x: -x[5]):   # 重なりの中で両方の帯が見つけた枠は、境目から遠い方(切れている心配が無い方)を残す
            b = bb(q)
            if any(k2 != k and (hit(q, b2) or hit(q2, b)) for (q2, b2, k2) in B): continue
            B.append((q, b, k)); out.append(q); S.append(c)
        cut = [x for x in cut if not any(hit(x[0], b2) or hit(q2, bb(x[0])) for (q2, b2, _) in B)]; used = set()   # 切れた枠でも、隣の帯に丸ごとの枠があれば要らない
        for i, (q, c, k, top, bot, _) in enumerate(cut):
            if i in used: continue
            b = list(bb(q)); k1 = k
            for j, (q2, c2, k2, top2, bot2, _) in enumerate(cut):   # 下で切れた枠と、次の帯の上で切れた枠をつなぐ(横の重なりが半分以上)
                if j in used or j == i or k2 != k1 + 1 or not (bot and top2): continue
                b2 = bb(q2)
                if min(b[2], b2[2]) - max(b[0], b2[0]) >= 0.5 * min(b[2] - b[0], b2[2] - b2[0]): b = [min(b[0], b2[0]), min(b[1], b2[1]), max(b[2], b2[2]), max(b[3], b2[3])]; used.add(j); k1 = k2; bot = bot2
            used.add(i)
            if k1 == k and b[3] - b[1] < ov - 16: continue   # つなぐ相手が無い、背の低い切れ端: 本物の行なら隣の帯に丸ごと入っているはずなので、捨てる
            out.append(np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32)); S.append(c)
        return (np.stack(out).astype(np.float32), np.array(S, np.float32)) if out else (np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32))


def merge_scales(Q1, Q2):
    """行の枠を 2 つの大きさで探した結果をまとめる。Q1 = ふだんの大きさ(基本)、Q2 = 2 倍の大きさで探した枠。→ まとめた枠 [N, 4, 2]。
    ふつうの字は Q1 のまま使い(Q2 の枠に替えると、枠の取り方の違いで読みが変わる)、Q1 が苦手な 3 つの場合だけ Q2 から取る:
      (1) 行がくっついた枠: Q1 の枠の中に、Q2 の枠が縦に 2 段以上あるとき、Q2 の枠に差し替える(小さい字)
      (2) 縦組みの列: Q2 が見つけた縦に長い枠は、その中に中心がある Q1 の枠(列の切れ端)と差し替える
      (3) Q1 に無い枠: どの Q1 の枠とも重ならない Q2 の枠を足す"""
    if len(Q1) == 0: return Q2
    if len(Q2) == 0: return Q1
    bb = lambda Q: np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1); ctr = lambda B: np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    B1, B2 = bb(Q1), bb(Q2); c1, c2 = ctr(B1), ctr(B2); h2 = B2[:, 3] - B2[:, 1]; side = lambda Q: (np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1), np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)); (w1, hh1), (w2, hh2) = side(Q1), side(Q2)
    ins = lambda c, B: (c[None, :, 0] >= B[:, None, 0]) & (c[None, :, 0] <= B[:, None, 2]) & (c[None, :, 1] >= B[:, None, 1]) & (c[None, :, 1] <= B[:, None, 3])   # [枠, 点]
    in1 = ins(c2, B1); keep1 = np.ones(len(Q1), bool); add = set()
    for i in range(len(Q1)):   # (1)
        F = np.where(in1[i])[0]
        if len(F) < 2: continue
        hm = float(np.median(h2[F])); rows = 1 + int((np.diff(np.sort(c2[F, 1])) > 0.6 * hm).sum())
        if rows >= 2 and (B1[i, 3] - B1[i, 1]) >= 1.6 * hm and float((B2[F, 2] - B2[F, 0]).sum()) / max(B1[i, 2] - B1[i, 0], 1.0) / rows >= 0.5: keep1[i] = False; add.update(F.tolist())
    in2 = ins(c1, B2)
    for j in np.where((hh2 > 1.6 * w2) & (hh2 > 48))[0]:   # (2)
        I = np.where(in2[j])[0]
        if len(I) and (w1[I] > 2.0 * w2[j]).any(): continue   # 横に長い Q1 の枠と重なるときは触らない
        if len(I) == 1 and hh1[I[0]] >= 0.9 * hh2[j]: continue   # Q1 も同じ列を見つけている
        if len(I) or not in1[:, j].any(): keep1[I] = False; add.add(int(j))
    for j in np.where(~in1.any(0) & ~in2.any(1))[0]: add.add(int(j))   # (3)
    return np.concatenate([Q1[keep1], Q2[sorted(add)]]).astype(np.float32) if add else Q1


def _two_rows(g, q, lo=0.02, hi=0.08, part=0.14):
    """枠の中に、字の行が上下に 2 段あるか(行と行の間に、横いっぱいの空きがあるか)。下線や、隣の行の切れ端(背が低い)は数えない。"""
    x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int); a = g[max(y0, 0):y1, max(x0, 0):x1]
    if a.shape[0] < 12 or a.shape[1] < 12: return False
    d = np.abs(a.astype(np.int16) - int(np.median(a))); row = (d > max(25.0, 0.5 * float(np.percentile(d, 98)))).mean(1); H = len(row); emp = row <= lo; y = int(0.2 * H)   # 行ごとの「字の画素の割合」
    while y < int(0.8 * H):
        if not emp[y]: y += 1; continue
        e = y
        while e < H and emp[e]: e += 1
        if e < H and e - y >= 2 and row[:y].max(initial=0) >= hi and row[e:].max(initial=0) >= hi and min(int((row[:y] > lo).sum()), int((row[e:] > lo).sum())) >= max(5, part * H): return True
        y = e
    return False


def need_second(g, Q):
    """2 回目の検出(2 倍の大きさ)が要りそうなページか。ふだんの大きさで見つけた枠 Q から決める(detect.two_scale = "auto" のとき使う)。→ 理由("vertical" / "stuck")か None
      vertical: 縦に長い枠がある(縦組みの列。ふだんの大きさでは列が切れ切れになりやすい。2 回目の効果の 9 割がこれ)
      stuck   : 行が 2 段くっついた枠がある(小さい字の行。枠の中を見て、行と行の間の空きを探す)
    どちらも無いページは、2 回目で変わる語がほとんど無い(統合報告書 120 ページで、良くなった 503 語のうち 8 語)。決め方と実測は管理簿 7-21 節。"""
    if len(Q) == 0: return None
    w = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); h = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
    if ((h > 1.6 * w) & (h > 48)).any(): return "vertical"   # merge_scales の「縦に長い枠」と同じ決め方
    return "stuck" if any(_two_rows(g, q) for q in Q[(h >= 24) & (w > 1.5 * h)]) else None


def second_local(det, g, Q, mx=64, max_frac=0.5, limit=None):
    """2 回目の検出を、ページ全体ではなく、要る場所のまわりだけでやる(detect.two_scale = "local")。ふだんの大きさで見つけた枠 Q から場所を決める。
    → 2 倍の大きさで見つけた枠 [N, 4, 2](merge_scales の Q2 に渡す)。場所が無ければ None、場所がページの max_frac を超えたら "full"(全体を探す方が速い)
      縦に長い枠 → その枠の幅(左右に mx 画素の余白)で、ページの上から下までの帯を探す(同じ列の続きや同じ並びの別の列は、ふだんの大きさでは切れ切れになっていることが多い)。
                   帯からは、元の縦に長い枠と同じ横の位置にある、縦に長い枠だけを使う(帯の端で切れた横書きの行や、縦に並んだ短い語が、1 つの枠に見えることがあるため)
      行がくっついていそうな枠(中に字の行が 2 段ある枠か、そのページの枠の高さの中央値の 1.5 倍以上・72 画素未満の横長の枠。それより大きい字は、2 倍にすると検出が崩れるので探し直さない)→ その枠と、まわりに高さの半分の余白を探す。
                   元の枠の中に中心がある枠だけを使う(まわりの行は、端で切れているので使わない)。大きい字の見出しも入るが、中が 1 段なら merge_scales が差し替えない"""
    if len(Q) == 0: return None
    H, W = g.shape; w = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); h = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); V = []; S = []
    for q in Q[(h > 1.6 * w) & (h > 48)]:
        r = [max(0, int(q[:, 0].min() - mx)), 0, min(W, int(np.ceil(q[:, 0].max() + mx))), H, [(q[:, 0].min(), q[:, 0].max())]]
        for o in V:   # 横の位置が重なる帯は、1 本にまとめる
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


def split_stuck(det, g, Q1, limit=None):
    """横長の枠のうち、中に横書き 2 段以上の行がくっついている枠(_two_rows)だけを局所 2 倍検出で分割する。分割できた枠が無ければ None。"""
    if len(Q1) == 0: return None
    H, W = g.shape; w = np.linalg.norm(Q1[:, 1] - Q1[:, 0], axis=1); h = np.linalg.norm(Q1[:, 3] - Q1[:, 0], axis=1)
    cand = [int(i) for i in np.where((h >= 24) & (w > 1.5 * h))[0] if _two_rows(g, Q1[i])]
    if not cand: return None
    rects = []; bounds = []
    for i in cand:
        q = Q1[i]; hh = float(h[i]); m = max(16.0, 0.5 * hh)
        b = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        rects.append([max(0, int(b[0] - m)), max(0, int(b[1] - m)), min(W, int(np.ceil(b[2] + m))), min(H, int(np.ceil(b[3] + m)))])
        bounds.append((i, b))
    L = det.local(g, rects, up=2.0, limit=limit); keep1 = np.ones(len(Q1), bool); added = []
    for (i, b), Q2 in zip(bounds, L):
        if len(Q2) < 2: continue
        cx, cy = Q2[:, :, 0].mean(1), Q2[:, :, 1].mean(1)
        F = np.where((cx >= b[0]) & (cx <= b[2]) & (cy >= b[1]) & (cy <= b[3]))[0]
        if len(F) < 2: continue
        sub = Q2[F]; B2 = np.stack([sub[:, :, 0].min(1), sub[:, :, 1].min(1), sub[:, :, 0].max(1), sub[:, :, 1].max(1)], 1)
        hm = float(np.median(B2[:, 3] - B2[:, 1])); rows = 1 + int((np.diff(np.sort(cy[F])) > 0.6 * hm).sum())
        if rows >= 2 and (b[3] - b[1]) >= 1.55 * hm and float((B2[:, 2] - B2[:, 0]).sum()) / max(b[2] - b[0], 1.0) / rows >= 0.45:
            keep1[i] = False; added.append(sub)
    return np.concatenate([Q1[keep1]] + added).astype(np.float32) if added else None


class PPDet:
    """比較用: PP-OCRv5 の検出(rapidocr)。"""
    def __init__(self, threads=4, limit=1280):
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import OCRVersion, ModelType
        self.eng = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.use_rec": False, "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE, "EngineConfig.onnxruntime.intra_op_num_threads": threads, **({"Det.limit_side_len": limit, "Det.limit_type": "max"} if limit else {})})

    def __call__(self, bgr): res = self.eng(bgr, use_det=True, use_cls=False, use_rec=False); return np.zeros((0, 4, 2), np.float32) if res.boxes is None else np.asarray(res.boxes, np.float32)


# ---------- 行の切り抜き ----------
TRIM = os.environ.get("TRIM") == "1"


def tidy(a):
    """箱が緩いと表の罫線や上下の行が写り込み、それを字として読んでしまう。上下の端にある罫線と左右の端の縦線を消し、字の帯だけに詰める。"""
    h, w = a.shape
    if h < 10 or w < 10: return a
    thr = min(cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], 200); b = a < thr
    if not b.any() or b.all(): return a
    k = max(1, int(0.3 * h)); rows = (b.mean(1) > 0.75) & b[:, :2].any(1) & b[:, -2:].any(1); rows[k:h - k] = False   # 「一」などを消さないよう、上下 3 割の範囲だけ見る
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


def prepare_active_view(bgr_or_gray, pol="median", base_det_limit=1280, base_tf_long=1024):
    """大きな余白を持つページで有効領域を自動検出し、横長の縦潰れ帯があれば縦方向デ・スクワッシュとピクセル予算適応スケールを行う。"""
    g = ocr_to_gray(bgr_or_gray, pol) if bgr_or_gray.ndim == 3 else bgr_or_gray
    H, W = g.shape[:2]
    ident = dict(is_active=False, work_bgr=bgr_or_gray, work_g=g, rx0=0, ry0=0, sx=1.0, sy=1.0,
                 ys_scale=1.0, det_limit=int(base_det_limit), tf_long=int(base_tf_long), orig_w=W, orig_h=H)
    if H < 64 or W < 64:
        return ident
    f = min(1.0, 640.0 / max(H, W))
    gs = cv2.resize(g, (max(1, int(round(W * f))), max(1, int(round(H * f)))), interpolation=cv2.INTER_AREA)
    if int(gs.max()) - int(gs.min()) < 15:
        return ident
    gb = cv2.blur(gs, (3, 3))
    b = cv2.adaptiveThreshold(gb, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    b_cl = (cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((2, 7), np.uint8))
            | cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((7, 2), np.uint8)))
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(b_cl, connectivity=8)
    keep = np.zeros_like(b)
    for i in range(1, n_cc):
        _, _, w, h, area = st[i]
        if area >= 16 and (w >= 7 or h >= 7):
            keep[lab == i] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) < 25:
        return ident
    pad = int(round(0.025 * max(H, W)))
    rx0 = max(0, int(np.percentile(xs, 0.2) / f) - pad)
    ry0 = max(0, int(np.percentile(ys, 0.2) / f) - pad)
    rx1 = min(W, int(np.percentile(xs, 99.8) / f) + pad)
    ry1 = min(H, int(np.percentile(ys, 99.8) / f) + pad)
    rw, rh = rx1 - rx0, ry1 - ry0
    ar = (rw * rh) / float(W * H)
    if ar >= 0.50 or rw < 96 or rh < 64:
        return ident

    work_g = np.ascontiguousarray(g[ry0:ry1, rx0:rx1])
    work_bgr = np.ascontiguousarray(bgr_or_gray[ry0:ry1, rx0:rx1])
    ys_scale = 1.0
    det_limit = int(base_det_limit)
    tf_long = int(base_tf_long)
    asp = rw / max(float(rh), 1.0)
    if rw > rh and asp >= 2.35 and rw >= 600:
        b_roi = cv2.adaptiveThreshold(work_g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        lines_hv = (cv2.morphologyEx(b_roi, cv2.MORPH_OPEN, np.ones((1, 21), np.uint8))
                    | cv2.morphologyEx(b_roi, cv2.MORPH_OPEN, np.ones((21, 1), np.uint8)))
        chars_b = b_roi & ~lines_hv
        n_c, _, st_c, _ = cv2.connectedComponentsWithStats(chars_b, connectivity=8)
        chs = [int(st_c[i, 3]) for i in range(1, n_c)
               if st_c[i, 4] >= 8 and 3 <= st_c[i, 2] <= 80 and 3 <= st_c[i, 3] <= 80]
        if len(chs) >= 15 and float(np.median(chs)) <= 24.0:
            ys_scale = float(np.clip(0.42 * asp, 1.35, 1.75))
            nh2 = max(32, int(round(rh * ys_scale)))
            work_g = cv2.resize(work_g, (rw, nh2), interpolation=cv2.INTER_CUBIC)
            work_bgr = cv2.resize(work_bgr, (rw, nh2), interpolation=cv2.INTER_CUBIC)
            wh2, ww2 = work_g.shape[:2]
            max_px_det = float(base_det_limit) * (float(base_det_limit) * 0.72)
            det_limit = int(min(2240, max(base_det_limit, round(math.sqrt(max_px_det * ww2 / max(wh2, 1))))))
            max_px_tf = float(base_tf_long) * (float(base_tf_long) * 0.72)
            tf_long = int(min(1920, max(base_tf_long, round(math.sqrt(max_px_tf * ww2 / max(wh2, 1))))))

    wh2, ww2 = work_g.shape[:2]
    return dict(
        is_active=True, work_bgr=work_bgr, work_g=work_g,
        rx0=rx0, ry0=ry0, sx=rw / float(ww2), sy=rh / float(wh2),
        ys_scale=ys_scale, det_limit=det_limit, tf_long=tf_long, orig_w=W, orig_h=H,
    )


def map_quad_view(q, view):
    """ActiveView 座標系の四角形を元画像座標系へ写像する。"""
    if not view.get("is_active"):
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q]
    rx0, ry0, sx, sy = view["rx0"], view["ry0"], view["sx"], view["sy"]
    return [[round(rx0 + float(p[0]) * sx, 1), round(ry0 + float(p[1]) * sy, 1)] for p in q]


def ocr_to_gray(bgr, pol="median"):
    """OCR専用のグレースケール変換(押印検出には使わない)。pol=='color' のとき、中〜暗色の色背景上で明度が近い色文字(等輝度付近)のみ局所色差をコントラストに反映する。"""
    if bgr.ndim == 2: return bgr
    Y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if pol != "color": return Y
    h, w = Y.shape
    sm = cv2.resize(bgr, (max(16, w // 8), max(16, h // 8)), interpolation=cv2.INTER_AREA)
    sat = sm.max(axis=2).astype(np.int16) - sm.min(axis=2).astype(np.int16)
    sm_y = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    if float(((sat > 40) & (sm_y < 205)).mean()) < 0.003: return Y
    bg_s = cv2.medianBlur(cv2.resize(bgr, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA), 15)
    bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    bg_y = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.int16); yi = Y.astype(np.int16)
    dy = np.abs(yi - bg_y); drgb = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    cond = (bg_y < 205) & (dy <= 28) & (drgb >= 75)
    if not cond.any(): return Y
    extra = np.where(cond, drgb - (dy * 2) - 30, 0)
    return np.where(yi > bg_y + 12, np.minimum(255, yi + extra), np.maximum(0, yi - extra)).astype(np.uint8)


def _polar(a, pol="median"):
    """白抜き文字(暗い地に明るい字)なら白黒を返す。pol = "median" / "minority" / "color"(色背景・中間色バナー対応)。"""
    if pol == "minority": t = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]; return 255 - a if (a <= t).mean() > 0.5 else a
    if pol != "color": return 255 - a if np.median(a) < 110 else a
    h, w = a.shape
    if h < 6 or w < 6 or float(np.median(a)) >= 185.0: return a
    iy0, iy1 = int(round(h * 0.12)), max(int(round(h * 0.12)) + 1, int(round(h * 0.88)))
    ix0, ix1 = (int(round(w * 0.08)), max(int(round(w * 0.08)) + 1, int(round(w * 0.92)))) if w >= 24 else (0, w)
    core = a[iy0:iy1, ix0:ix1]
    if core.size < 16: core = a
    hist = np.bincount(core.ravel() >> 3, minlength=32).astype(np.float32)
    pk = int(np.convolve(hist, np.array([0.25, 0.5, 0.25], np.float32), mode="same").argmax())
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
    for cid in range(1, n_cc):
        m = labels == cid
        tc, bc, lc, rc = int(m[0, :].sum()), int(m[h - 1, :].sum()), int(m[:, 0].sum()), int(m[:, w - 1].sum())
        if not (tc or bc or lc or rc): continue
        if (lc >= max(4, int(0.45 * h)) or rc >= max(4, int(0.45 * h))
                or tc >= max(6, int(0.28 * w)) or bc >= max(6, int(0.28 * w))
                or (tc + bc + lc + rc) >= max(8, int(0.60 * h))):
            work[m] = fill_v
    bright_px = core[core > B + 24.0]
    w_ink = max(float(np.percentile(bright_px, 90)) if bright_px.size else 255.0, B + 35.0)
    out = 255.0 - np.clip((work.astype(np.float32) - B) / (w_ink - B), 0.0, 1.0) * 235.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _finish(a): a = tidy(a); return cv2.resize(a, (int(np.clip(round(a.shape[1] * 32 / a.shape[0]), 16, 1600)), 32), interpolation=cv2.INTER_AREA)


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


def crop(g, q, pol="median", short_pad=False):
    """四角形 q(4 点)の行を、高さ 32 の白黒画像にする。小さすぎる箱は None。白抜き文字(暗い地に明るい字)は白黒を返す(決め方は pol)。
    short_pad: 余白を枠の短い辺から決める(既定は高さから。縦に長い枠では余白が大きくなり、隣の列が入る)。"""
    a, w, h = _warp(g, q, short_pad)
    if a is None: return None
    if h > 1.6 * w and h > 48: a = cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)   # 縦に長い箱は横に倒す
    return _finish(_polar(a, pol))


def restack(a):
    """縦組みの列の画像(地が明るい、字が暗い)→ 字ごとに切って横に並べ直した画像。字の大きさ = 列の字の幅とみて、その近くにある「字のすき間」で切る。切れなければ None。"""
    t = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]; ink = a < t; xs = np.where(ink.any(0))[0]; ys = np.where(ink.any(1))[0]
    if len(xs) < 3 or len(ys) < 3: return None
    x0, x1, top, bot = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1; p = x1 - x0; prof = ink[:, x0:x1].sum(1).astype(np.float32); cuts = [top]; y = top
    if p < 4 or bot - top < 1.6 * p: return None
    while bot - y > 1.4 * p:
        cand = np.arange(int(y + 0.65 * p), int(min(bot - 1, y + 1.3 * p)) + 1); y = int(cand[(prof[cand] * 4 + np.abs(cand - (y + p)) / p).argmin()]); cuts.append(y)   # 字の大きさに近く、インクの少ない行で切る
    cuts.append(bot); bg = int(np.median(a)); cells = []
    for i in range(len(cuts) - 1):
        c = a[cuts[i]:cuts[i + 1], x0:x1]
        if c.shape[0] < 2: continue
        if c.shape[0] < p: d = p - c.shape[0]; c = cv2.copyMakeBorder(c, d // 2, d - d // 2, 0, 0, cv2.BORDER_CONSTANT, value=bg)   # 句読点などの背の低い字は、上下に余白を足す
        elif c.shape[0] > p: c = cv2.resize(c, (p, p), interpolation=cv2.INTER_AREA)
        cells += [c, np.full((p, max(1, p // 12)), bg, np.uint8)]
    return cv2.copyMakeBorder(np.concatenate(cells, 1), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=bg) if cells else None


def crop_restack(g, q, pol="median"):
    """縦に長い枠 q を、縦組みの列とみて「字ごとに切って横に並べ直した」行画像(高さ 32)にする。縦に長くない枠、切れない枠は None。"""
    if not is_tall(q): return None
    a, w, h = _warp(g, q, True)
    if a is None: return None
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
    """形がほぼ同じで前後の字でしか見分けられない字を、前後から直す(カタカナの中の「一」は長音「ー」、カタカナの中の「口」は「ロ」、漢字に挟まれた「カ」は「力」など)。"""
    for p, r in _RULES: s = p.sub(r, s)
    return s


_O1 = re.compile(r"(?<=[0-9])[Oo](?=[0-9.,/:\-]|$|[^A-Za-z])"); _O2 = re.compile(r"(?<=[A-Z0-9])O(?=0)"); _O3 = re.compile(r"(?<![A-Za-z])([A-Z]{2,})O([0-9])(?![0-9A-Za-z])"); _O4 = re.compile(r"(?<![A-Za-z0-9])([A-Z])O([0-9]{2})(?![0-9A-Za-z])")


def fix_o0(s):
    """英字 O と数字 0 が同じ形の書体(MS ゴシック、BIZ UD ゴシックなど等幅のもの)向けに、前後の並びから O を 0 に直す。直すのは次の 4 つの場合だけ:
    (1) 数字のすぐ後ろの O(1O → 10) (2) すぐ後ろが 0 の O(SO03 → S003) (3) 英字 2 字以上 + O + 数字 1 字 で終わる語(WEBO1 → WEB01)
    (4) 英字 1 字 + O + 数字 2 字 だけの語(SO12 → S012)。 PO2504-0002 のように O の後ろが 0 以外で始まる 3 桁以上の数のときは O のまま。"""
    if "O" not in s and "o" not in s: return s
    for _ in range(3):
        t = _O2.sub("0", _O1.sub("0", s))
        if t == s: break
        s = t
    return _O4.sub(lambda m: m.group(1) + "0" + m.group(2), _O3.sub(lambda m: m.group(1) + "0" + m.group(2), s))


_K2 = "ァ-ヺー"
_RULES2 = [(re.compile(p), r) for p, r in [
    (f"(?<=[{_K2}])夕(?![刊方食日暮焼陽立凪飯映闇涼顔景])", "タ"), (f"(?<![今昨明毎朝])夕(?=[{_K2}])", "タ"),                       # デー夕 → データ、夕イミング → タイミング
    (f"(?<![{_K2}])ー(?=[一-龥つ])", "一"), ("(?<=[にをがはもでとの、])ー$", "一"),                                                # そのーつ → その一つ、対してー切 → 対して一切、行の終わりの「年にー」
    (f"ヘ(?![{_K2}])", "へ"),                                                                                                      # ステージヘと → ステージへと(後ろがカタカナでない「ヘ」は助詞)
    (f"(?<=[ぁ-ん])カ(?![{_K2}月所国年条回])", "力"), ("(?<=ン[グドト])カ(?=[をがはも、。」)の強]|$)", "力"), ("(?<=ション)カ(?=[をがはも、。」)の強]|$)", "力"),   # 個のカ → 個の力、マーケティングカを → …力を
    ("(?<=[0-9])力(?=[年月所国条])", "カ"),                                                                                        # 10力年 → 10カ年
    (f"(?<![一-龥])工(?=[{_K2}])", "エ"), ("(?<=ゼ)口", "ロ"), ("(?<=窓)ロ", "口"), ("(?<=切り)ロ", "口"), (f"(?<![{_K2}])ニ(?=[つ人])", "二"),
    ("(?<![A-Za-z0-9])([A-Z]{2,4})0(?![A-Za-z0-9.,%-])", "\\1O"), ("(?<![A-Za-z0-9])C00(?![A-Za-z0-9.,%-])", "COO"),            # CE0 → CEO、C00 → COO(英大文字 2〜4 字 + 0 で終わる語)
    ("(?<=[0-9]{2})O(?![a-z])", "0"), ("^O(?=[件円名人社個])", "0"),
    ("(?<=[A-Z])l(?![a-z])", "I"), ("(?<![A-Za-z])l(?=oT)", "I")]]                                                                # Al → AI、loT → IoT


def fix_kana2(s):
    """fix_kana に足す規則(統合報告書で見つかった、そっくりな字の取り違え。管理簿 7-19)。証跡ページでは確かめていないので、既定(audit)では使わない。"""
    for p, r in _RULES2: s = p.sub(r, s)
    return s


_SEMI = str.maketrans("パピプペポ", "バビブベボ")   # 濁点と半濁点の区別を無くした形(小さい字では ポ/ボ、プ/ブ、パ/バ を取り違えやすい)
_plain = lambda t: t.translate(_SEMI)
_KRUN = re.compile("[ァ-ヺー]{3,}")


def word_table(words=None):
    """分野の語(カタカナ語)の一覧 → 「濁点と半濁点の区別を無くした形」から正しい語を引く表。濁点と半濁点だけが違う読み(コーボレート、メンパー)を、この語に直すのに使う(fix_words)。
    区別を無くすと同じ形になる語が 2 つあるとき(ベース と ペース)は、どちらも直さない。4 字未満の語は使わない。
    一覧に入れてよいのは、濁点と半濁点を入れ替えた形が別の語(の一部)にならない語だけ(ベース を入れると スペース が スベース になる)。"""
    seen = {}
    for w in words or []: seen.setdefault(_plain(w), set()).add(w)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1 and len(k) >= 4}


def fix_words(s, table=None):
    """カタカナの並びの中で、分野の語と「濁点か半濁点かだけが違う」部分(ハ行)を、その語に直す(table = word_table の表。空なら何もしない)。"""
    if not table: return s
    def one(m):
        t = m.group(0); k = _plain(t); out = list(t)
        for kw, w in table.items():
            i = k.find(kw)
            while i >= 0: out[i:i + len(w)] = w; i = k.find(kw, i + len(kw))
        return "".join(out)
    return _KRUN.sub(one, s)


FIXES = {"kana": fix_kana, "o0": fix_o0, "kana2": fix_kana2, "words": fix_words}   # 読んだ後の直し(名前 → 関数)。どれを使うかは分野ごとの決めごと(domain.py の read.fixes)で選ぶ


class LineReader:
    """行画像(高さ 32、白黒)の一覧 → (文字の一覧, 自信の一覧)。line.onnx(確率の元を返す)と line_fast.onnx(字種の番号と自信を返す。速い)のどちらでも動く。"""
    def __init__(self, onnx, threads=4, fix=False, pool=None, words=None):
        """pool: スレッドの集まり(concurrent.futures)を渡すと、行のまとまり(32 本ずつ)を同時に読む。
        fix: 読んだ後の直し(規則)。False = なし(既定。2026-12-05 から。モデルが読んだ字をそのまま返す)、True = kana → o0 の順(2026-12-05 までの既定)、名前の一覧(例 ["kana"])= その順にかける。"""
        self.pool = pool; so = ort_opts(threads, arena=True);self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); self.chars = open(os.path.join(os.path.dirname(os.path.abspath(onnx)), "chars.txt"), encoding="utf-8").read().rstrip("\n"); self.fix = fix
        tb = word_table(words); self.fixes = [(lambda s_, f=FIXES[k]: f(s_, tb)) if k == "words" else FIXES[k] for k in (("kana", "o0") if fix is True else (fix or ()))]   # words: 分野の語(fix に "words" があるときだけ使う)
        self.head = None; self.nc = [0, 0]
        if [o.name for o in self.sess.get_outputs()] == ["emb", "zb"]:   # 門番の点数が tau を超えたコマだけ字種を判定し、残りは空白とする
            md = self.sess.get_modelmeta().custom_metadata_map; h = np.load(os.path.join(os.path.dirname(os.path.abspath(onnx)), md.get("head", "line_head.npz"))); self.head = (np.ascontiguousarray(h["W"].T), h["b"], float(md.get("tau", h["tau"])))   # 軽い読み手(生徒)は最後の層を先生と共有する。その置き場所と、門番のしきい値は ONNX の付帯情報にある

    @property
    def frac(self): return self.nc[0] / max(self.nc[1], 1)   # 字種の判定を計算したコマの割合

    def _fix(self, s):
        for f in self.fixes: s = f(s)
        return s

    def __call__(self, crops): out, conf, self.raw = self.run(crops); return out, conf

    def run(self, crops, return_margin=False, return_topk=0):
        """→ (文字の一覧, 自信の一覧, コマごとの (字種の番号, 自信) の一覧)。return_margin=True で最小 top-2 ロジット差、return_topk>0 で文字ごとの上位 K 候補も返す。複数のスレッドから同時に呼んでよい。"""
        n_crops = len(crops)
        if not n_crops:
            res = ([], np.zeros(0), [])
            if return_margin and return_topk: return (*res, np.zeros(0, np.float32), [])
            if return_margin: return (*res, np.zeros(0, np.float32))
            if return_topk: return (*res, [])
            return res
        widths = [c.shape[1] for c in crops]
        out = [""] * n_crops; conf = np.zeros(n_crops); raw_ = [None] * n_crops; margins = np.zeros(n_crops, np.float32) if return_margin else None; topks = [None] * n_crops if return_topk else None
        order_ = np.argsort(widths, kind="stable")
        pad = 8 if self.head is not None else 0
        buckets = []; idx = 0; PIX_BUDGET = 32768; MAX_B = 64; MAX_WASTE = 0.16
        while idx < n_crops:
            s = idx; sum_w = widths[order_[idx]]; w_cur = (sum_w + pad + 15) // 16 * 16; idx += 1
            while idx < n_crops and (idx - s) < MAX_B:
                wi = widths[order_[idx]]; nw = (wi + pad + 15) // 16 * 16; cnt = idx - s + 1
                if cnt * nw > PIX_BUDGET: break
                if nw > w_cur and cnt >= 4 and (cnt * nw - (sum_w + wi)) > MAX_WASTE * (sum_w + wi): break
                sum_w += wi; w_cur = nw; idx += 1
            buckets.append((order_[s:idx], w_cur))
        inv255 = np.float32(1.0 / 255.0)

        def one(bucket):   # 幅の近い行をピクセル予算でまとめて読む
            ids, w = bucket; x = np.ones((len(ids), 1, 32, w), np.float32)
            for k, i in enumerate(ids): np.multiply(crops[i], inv255, out=x[k, 0, :, :widths[i]], casting="unsafe")
            o = self.sess.run(None, {"image": x})
            mg = None; f_emb = None; raw_lg = None; z_act = None; act_idx = None
            if self.head is not None:
                f, zb = o; f_emb = f; W, b, tau = self.head; T = zb.shape[1]; lg = np.zeros(zb.shape, np.int64); pm = np.ones(zb.shape, np.float32)   # 門番が通さなかったコマは「自信のある空白」とみなす(振り分け v3 の入力を全コマ計算の版に近づける)
                m = zb > tau
                ns = [min(T, (widths[i] * T + w - 1) // w + 1) for i in ids]
                for k, n in enumerate(ns): m[k, n:] = False
                n_act = int(m.sum()); self.nc[0] += n_act; self.nc[1] += sum(ns)
                if n_act:
                    z = f.transpose(0, 2, 1)[m] @ W + b
                    if return_topk:
                        z_act = z.copy()
                        act_idx = np.full(zb.shape, -1, np.int32)
                        act_idx[m] = np.arange(n_act, dtype=np.int32)
                    if return_margin:
                        top2 = np.partition(z, -2, axis=1)[:, -2:]
                        mg = np.full(zb.shape, np.float32(1e9), np.float32); mg[m] = top2[:, 1] - top2[:, 0]
                        mx = top2[:, 1:2]
                    else:
                        mx = z.max(1, keepdims=True)
                    j = z.argmax(1); z -= mx; np.exp(z, out=z); sum_z = z.sum(1); lg[m] = j; pm[m] = np.float32(1.0) / sum_z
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
                n = min(T, (widths[i] * T + w - 1) // w + 1); row = lg[k][:n]; nb = row > 0; first = nb.copy(); first[1:] &= row[1:] != row[:-1]; t = [self.chars[c - 1] for c in row[first]]   # 同じ字種が続くコマは 1 字にまとめる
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
                            if z_act is not None and act_idx is not None:
                                for ri in unc_i:
                                    tb, p1v, _ = t_bests[ri]
                                    ai = int(act_idx[k, tb])
                                    if ai >= 0:
                                        v = z_act[ai]; lse = float(lse_act[ai])
                                    else:
                                        v = f_emb[k, :, tb] @ self.head[0] + self.head[1]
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
        if self.pool is not None and len(buckets) > 1: list(self.pool.map(one, buckets))   # まとまりごとに同時に読む
        else: [one(b) for b in buckets]
        if return_margin and return_topk: return (out, conf, raw_, margins, topks)
        if return_margin: return (out, conf, raw_, margins)
        if return_topk: return (out, conf, raw_, topks)
        return (out, conf, raw_)


def read_page(g, boxes, reader, t=None, info=None, pol="median"):
    """g: 白黒のページ画像、boxes: 行の四角形(4 点)の一覧 → [{box, text, conf}](上から下、左から右の順)。
    横倒しのページ(縦に長い箱が大半)はページごと 90 度回してから読み、逆さまのページは上下を返して読む。箱の座標は元の画像のまま返す。"""
    Q = np.asarray(boxes, np.float32).reshape(-1, 4, 2)
    if len(Q) == 0: return []
    t0 = time.time(); bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q
    if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])   # 反時計回りに 90 度
    cr = [crop(G, q, pol) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k] for k in keep]; t1 = time.time()
    if not keep: return []
    rd, cf = reader(cs); flip = lambda c: np.ascontiguousarray(c[::-1, ::-1]); o = np.argsort([-c.shape[1] for c in cs], kind="stable"); probe = o[np.unique(np.linspace(0, len(o) - 1, min(24, len(o))).round().astype(int))].tolist(); _, cf2 = reader([flip(cs[k]) for k in probe])   # 幅の広い行から狭い行まで 24 行だけで向きを決める
    up = (cf2 - cf[probe]).mean() > 0.03 and (cf2 > cf[probe]).mean() >= 0.6   # 数字ばかりのページは逆さでも自信が高く出るので、「返した方が高い行の割合」も見て決める
    if up: cs = [flip(c) for c in cs]; rd, cf = reader(cs)
    if info is not None: info.update(side=bool(side), up=bool(up))
    low = [k for k in range(len(cs)) if cf[k] < 0.6 and cs[k].shape[1] >= 48]   # ページの一部だけ逆さま(貼り合わせ、別の向きの印字)のとき用
    if low:
        r2, c2 = reader([flip(cs[k]) for k in low])
        for k, a, b in zip(low, r2, c2):
            if b > cf[k] + 0.15 and len(a) >= 2: rd[k] = a; cf[k] = b
    if t is not None: t[1] += t1 - t0; t[2] += time.time() - t1
    out = [{"box": [[round(float(v), 1) for v in p] for p in Q[k]], "text": r, "conf": round(float(c), 3)} for k, r, c in zip(keep, rd, cf) if r]; rot = (1 if side else 0) + (2 if up else 0); key = [lambda b: (b[:, 1].min(), b[:, 0].min()), lambda b: (-b[:, 0].max(), b[:, 1].min()), lambda b: (-b[:, 1].max(), -b[:, 0].max()), lambda b: (b[:, 0].min(), -b[:, 1].max())][rot]
    return sorted(out, key=lambda o: (round(key(np.array(o["box"]))[0] / 12), key(np.array(o["box"]))[1]))


class OcrPipe:
    def __init__(self, line_onnx, det_onnx, threads=4, det_limit=1280, pol="median", two_scale=False):
        self.read = LineReader(line_onnx, threads); self.det = PPDet(threads, det_limit) if det_onnx == "pp" else LineDet(det_onnx, threads, det_limit); self.pol = pol; self.two_scale = two_scale; self.t = [0.0, 0.0, 0.0]

    def __call__(self, bgr):
        """bgr: ページ画像(150dpi 程度)。返り値: [{box: 4 点, text, conf}]。"""
        g = ocr_to_gray(bgr, self.pol) if bgr.ndim == 3 else bgr
        t = time.time(); boxes = self.det(g)
        if self.two_scale == "stuck" and isinstance(self.det, LineDet):
            sp = split_stuck(self.det, g, boxes); boxes = sp if sp is not None else boxes
        self.t[0] += time.time() - t
        return read_page(g, boxes, self.read, self.t, pol=self.pol)


if __name__ == "__main__":
    pipe = OcrPipe(sys.argv[1], sys.argv[2])
    for f in sys.argv[3:]:
        t = time.time(); res = pipe(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)); print(f"== {f}: {len(res)} 行, {time.time() - t:.2f} 秒")
        for o in res: print("  ", o["text"])
        json.dump(res, open(f.rsplit(".", 1)[0] + ".ocr.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("内訳(秒): 検出 %.2f, 切り抜き %.2f, 読み取り %.2f" % tuple(pipe.t))
