"""検出・読み取り・押印の結果を、専門の小さなモデルで確かめ直す仕組み(CPU、onnxruntime と OpenCV だけ)。
  LineChecker  : 行の切り抜きを「字(正しい向き)/ 字(上下逆)/ 字ではない」に分ける(linecheck.py で学習)。ページの向きの決定と、字ではない行の除外に使う。
  find_residual: どの行の箱にも入っていないインクのかたまりを探す(抽出漏れの候補)。罫線と細かい点は除く。
  OcrPlus      : 行の検出 → 向き → 字ではない行を落とす → 読み取り → 抽出漏れの候補を確かめて読み足す、までを通しで行う。各行に確からしさと由来(検出 / 読み足し)を付ける。
  SealChecker  : 切り出した押印の候補が本当に印影かを確かめる(train_seal3.py で学習)。
usage(単体): python checks.py LINE.onnx DET.onnx CHECK.onnx IMAGE [IMAGE ...]"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
_BPOOL = ThreadPoolExecutor(8)   # 行のまとまりを同時に読むためのスレッド(下の _POOL の中から使うので、別に持つ)
_POOL = ThreadPoolExecutor(8)   # 並列に動かす段のためのスレッド(onnxruntime は計算中に他のスレッドを止めない)
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import LineDet, LineReader, crop, crop_restack, fix_vertical, is_tall, map_quad_view, merge_scales, need_second, ocr_to_gray, order, ort_opts, prepare_active_view, second_local, split_stuck


def _nz(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", s).upper() if not c.isspace())


class LineChecker:
    def __init__(self, onnx, threads=4):
        so = ort_opts(threads, arena=True); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])

    def __call__(self, crops):
        """行の切り抜き(高さ 32)の一覧 → 確率 [N, 3](字・正しい向き / 字・上下逆 / 字ではない)"""
        n = len(crops)
        if not n: self.last = np.zeros((0, 4), np.float32); return np.zeros((0, 3), np.float32)
        out = np.zeros((n, 3), np.float32); ex = np.zeros((n, 4), np.float32); ex[:, 1] = 1.0
        widths = [c.shape[1] for c in crops]; o = np.argsort(widths, kind="stable"); inv255 = np.float32(1.0 / 255.0)   # ex = [手書きの確率, 日本語, 英数字, その他の言語]
        idx = 0
        while idx < n:
            s = idx; sum_w = widths[o[idx]]; w_cur = (sum_w + 15) // 16 * 16; idx += 1
            while idx < n and (idx - s) < 64:
                wi = widths[o[idx]]; nw = (wi + 15) // 16 * 16; cnt = idx - s + 1
                if cnt * nw > 16384: break
                if nw > w_cur and cnt >= 4 and (cnt * nw - (sum_w + wi)) > 0.20 * (sum_w + wi): break
                sum_w += wi; w_cur = nw; idx += 1
            ids = o[s:idx]; w = w_cur; x = np.ones((len(ids), 1, 32, w), np.float32)
            for k, i in enumerate(ids): np.multiply(crops[i], inv255, out=x[k, 0, :, :widths[i]], casting="unsafe")
            lg = self.sess.run(None, {"image": x})[0]
            for k, i in enumerate(ids):
                z = lg[k, :, :max(1, (widths[i] + 3) // 4)].mean(1)
                if len(z) == 3:
                    e = np.exp(z - z.max()); out[i] = e / e.sum()
                else:
                    e0 = np.exp(z[:3] - z[:3].max()); kd = e0 / e0.sum()
                    e1 = np.exp(z[3:5] - z[3:5].max()); od = e1 / e1.sum()
                    e2 = np.exp(z[5:8] - z[5:8].max()); sc = e2 / e2.sum()
                    out[i] = [(1 - kd[2]) * od[0], (1 - kd[2]) * od[1], kd[2]]; ex[i] = [kd[1] / max(1 - kd[2], 1e-6), sc[0], sc[1], sc[2]]
        self.last = ex; return out


def find_residual(g, boxes, max_cand=250, max_side=1400):
    """g: 白黒のページ、boxes: 検出済みの行の四角形 [N, 4, 2] → 抽出漏れの候補の四角形 [M, 4, 2]。
    インク(まわりより暗い画素)から、長い罫線・検出済みの行・細かい点を除き、残りを横につないでかたまりにする。字の高さとかけ離れたものは捨てる。"""
    h0, w0 = g.shape; s = min(1.0, max_side / max(h0, w0)) if max_side else 1.0
    if s < 0.92:
        g = cv2.resize(g, (max(16, int(round(w0 * s))), max(16, int(round(h0 * s)))), interpolation=cv2.INTER_AREA)
        boxes = boxes * np.float32(s) if len(boxes) else boxes
    else:
        s = 1.0
    h, w = g.shape; ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 18); bh = np.linalg.norm(boxes[:, 3] - boxes[:, 0], axis=1) if len(boxes) else np.array([24.0]); th = float(np.clip(np.median(np.minimum(bh, np.linalg.norm(boxes[:, 1] - boxes[:, 0], axis=1)) if len(boxes) else bh), 12, 60))
    L = int(max(40, 2.5 * th)); lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8)); ink[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 0
    if len(boxes):
        m = np.zeros((h, w), np.uint8); c = boxes.mean(1, keepdims=True); cv2.fillPoly(m, [np.round(c + (q - c) * 1.12).astype(np.int32) for q, c in zip(boxes, c)], 1); ink[m > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8); small = np.where(st[:, 4] < 5)[0]; ink[np.isin(lab, small)] = 0   # 網点・ごみ
    if ink.mean() / 255 > 0.02: return np.zeros((0, 4, 2), np.float32)   # 残りが多すぎるページ(写真・網点)は対象外
    grp = cv2.dilate(ink, np.ones((3, max(3, int(0.9 * th))), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8); out = []
    for k in range(1, n):
        x, y, bw, bh_, _ = st[k]; sub = ink[y:y + bh_, x:x + bw] > 0; npx = int(sub.sum())
        if npx < 10 or bh_ > 2.2 * th or bw < 3 or bw > 30 * th: continue
        ys, xs = np.nonzero(sub); x0, x1, y0, y1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1; hh = max(y1 - y0, 0.7 * th); cy = (y0 + y1) / 2; px = 0.25 * hh; out.append([[x0 - px, cy - hh * 0.6], [x1 + px, cy - hh * 0.6], [x1 + px, cy + hh * 0.6], [x0 - px, cy + hh * 0.6]])   # 「-」のような薄い字は、字の高さぶんの箱にする
    res = np.array(out[:max_cand], np.float32).reshape(-1, 4, 2)
    return res * np.float32(1.0 / s) if (s != 1.0 and len(res)) else res


def _filter_dup_rec(det_lines, rec_lines, cov_th=0.75, min_det_conf=0.65):
    """抽出漏れ補完(rec)のうち、十分な確信度を持つ既存検出枠(det)に大きく覆われている重複候補を除く。"""
    if not det_lines or not rec_lines:
        return rec_lines
    db = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]),
                    max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in det_lines], np.float32)
    dc = np.array([float(o.get("conf", 0.0)) for o in det_lines], np.float32)
    valid = dc >= min_det_conf
    if not valid.any():
        return rec_lines
    db = db[valid]
    kept = []
    for r in rec_lines:
        rx0 = min(p[0] for p in r["box"]); ry0 = min(p[1] for p in r["box"])
        rx1 = max(p[0] for p in r["box"]); ry1 = max(p[1] for p in r["box"])
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw <= 1e-3 or rh <= 1e-3:
            continue
        iw = np.maximum(0.0, np.minimum(rx1, db[:, 2]) - np.maximum(rx0, db[:, 0]))
        ih = np.maximum(0.0, np.minimum(ry1, db[:, 3]) - np.maximum(ry0, db[:, 1]))
        ov = np.where((iw > 0) & (ih > 0))[0]
        if ov.size == 0:
            kept.append(r); continue
        gx = np.linspace(rx0, rx1, 21)[:-1] + rw / 40.0
        gy = np.linspace(ry0, ry1, 11)[:-1] + rh / 20.0
        GX, GY = np.meshgrid(gx, gy)
        cov = np.zeros(GX.shape, bool)
        for k in ov:
            cov |= (GX >= db[k, 0]) & (GX <= db[k, 2]) & (GY >= db[k, 1]) & (GY <= db[k, 3])
        if float(cov.mean()) >= cov_th:
            continue
        kept.append(r)
    return kept


_DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-"); _DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})


def _wn(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", s).translate(_DASH).replace("\\", "¥") if not c.isspace()).upper()


def _ratio(a, b):
    """2 つの文字列がどれだけ似ているか(0〜1)。共通する並びの長さ × 2 ÷ 長さの合計。"""
    if not a and not b: return 1.0
    if a == b: return 1.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b): cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return 2.0 * prev[-1] / (len(a) + len(b))


try:   # 2 つの読みの似ている度合い。rapidfuzz があれば速い方を使う(値は _ratio と同じ)
    from rapidfuzz.distance import Indel as _Indel
    _sim = lambda a, b: 1.0 if a == b else float(_Indel.normalized_similarity(a, b))
except Exception: _sim = _ratio


try:
    from rapidfuzz.distance import Levenshtein as _Lev
    _ops = lambda a, b: [(o.tag, o.src_start, o.src_end) for o in _Lev.opcodes(a, b)]
except Exception:
    import difflib
    _ops = lambda a, b: [o[:3] for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()]


def diff_spans(a, b, tr=None):
    """読み a のうち、もう 1 つの読み b と食い違う字の位置 → [[始まり, 終わり), …](a の字の番号)。全角/半角・空白・ダッシュの違いは同じとみる(_wn)。
    b にだけある字(a が落としたかもしれない字)は、その手前の 1 字に印を付ける。b が無ければ None、食い違いが無ければ []。"""
    if b is None: return None
    ca = []; idx = []
    for i, ch in enumerate(a):
        for c in _wn(ch): ca.append(c); idx.append(i)
    sa = "".join(ca); sb = _wn(b)
    if tr: sa = sa.translate(tr); sb = sb.translate(tr)
    if sa == sb or not idx: return []
    hit = set()
    for tag, i1, i2 in _ops(sa, sb):
        if tag == "equal": continue
        hit.update(idx[i1:i2] if i2 > i1 else [idx[min(max(i1 - 1, 0), len(idx) - 1)]])
    out = []
    for i in sorted(hit):
        if out and out[-1][1] == i: out[-1][1] = i + 1
        else: out.append([i, i + 1])
    return out


class Router:
    """専門モデルへの振り分け。v3(読めたかを当てる)が行ごとに「主の読み手が正しく読めた確率」を出し、これが tau 未満の行を h1(読みにくいページ専門の読み手)で読み直す。
    v3 は 行の切り抜き + 主の読み手と 2 人目の読み手のコマごとの読みと自信 を見る(train_ver3.py で学習、export_ver.py で書き出し)。"""
    MAXW = 640   # v3 は行の先頭 640 画素までを見る(学習のときと同じ)

    @staticmethod
    def _probe_max_idx(sess, field, hint):
        feed = {
            "image": np.ones((1, 1, 32, 16), np.float32),
            "idx": np.zeros((1, 8), np.int64),
            "conf": np.zeros((1, 8), np.float32),
            "mask": np.ones((1, 8), np.float32),
            "idx2": np.zeros((1, 8), np.int64),
            "conf2": np.zeros((1, 8), np.float32),
            "ex": np.zeros((1, 2), np.float32),
        }
        feed[field][0, 0] = hint
        try:
            sess.run(None, feed)
            return hint
        except Exception:
            pass
        lo, hi = 1, max(hint, 8192)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            feed[field][0, 0] = mid
            try:
                sess.run(None, feed)
                lo = mid
            except Exception:
                hi = mid - 1
        return lo

    def __init__(self, ver_onnx, hard_onnx, chars, chars2, threads=4, tau=0.5, pool=None, fix=False, words=None):
        so = ort_opts(threads, arena=True); self.sess = ort.InferenceSession(ver_onnx, so, providers=["CPUExecutionProvider"]); self.hard = LineReader(hard_onnx, threads, fix=fix, pool=pool, words=words); self.tau = tau
        vc_path = os.path.join(os.path.dirname(os.path.abspath(ver_onnx)), "chars.txt")
        if os.path.exists(vc_path):
            vchars = open(vc_path, encoding="utf-8").read().rstrip("\n")
        else:
            mx = self._probe_max_idx(self.sess, "idx", len(chars) + 1)
            g3_clean_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "g3f_clean", "chars.txt")
            vchars = open(g3_clean_p, encoding="utf-8").read().rstrip("\n") if (mx == 3354 and os.path.exists(g3_clean_p)) else chars[:max(1, mx - 1)]
        max_i1 = self._probe_max_idx(self.sess, "idx", len(vchars) + 1)
        max_i2 = self._probe_max_idx(self.sess, "idx2", len(vchars) + 1)
        unk1 = min(len(vchars) + 1, max_i1)
        unk2 = min(len(vchars) + 1, max_i2)
        pos = {c: i + 1 for i, c in enumerate(vchars)}
        self.map1 = np.array([0] + [min(pos.get(c, unk1), max_i1) for c in chars], np.int64)
        self.map = np.array([0] + [min(pos.get(c, unk2), max_i2) for c in chars2], np.int64)   # 主・2 人目の字種番号を ver.onnx 学習時の語彙番号へ安全に変換する

    def score(self, cs, raw, raw2, t1, t2):
        """cs: 行の切り抜き、raw / raw2: 主・2 人目の(字種の番号, 自信)(コマごと)、t1 / t2: 主・2 人目の読み → 正しく読めた確率 [N]"""
        p = np.zeros(len(cs), np.float32); o = np.argsort([c.shape[1] for c in cs], kind="stable"); inv255 = np.float32(1.0 / 255.0)
        for s in range(0, len(o), 64):
            ids = o[s:s + 64]; W = (min(max(cs[i].shape[1] for i in ids), self.MAXW) + 15) // 16 * 16; T = W // 2; B = len(ids); x = np.ones((B, 1, 32, W), np.float32); idx = np.zeros((B, T), np.int64); cf = np.zeros((B, T), np.float32); mk = np.zeros((B, T), np.float32); i2 = np.zeros((B, T), np.int64); c2 = np.zeros((B, T), np.float32); ex = np.zeros((B, 2), np.float32)
            for k, i in enumerate(ids):
                a = cs[i][:, :W]; np.multiply(a, inv255, out=x[k, 0, :, :a.shape[1]], casting="unsafe"); n = min(T, len(raw[i][0])); idx[k, :n] = self.map1[raw[i][0][:n]]; cf[k, :n] = np.round(raw[i][1][:n] * 255) / 255.0; mk[k, :n] = 1
                b = np.repeat(self.map[raw2[i][0]], 2)[:T]; i2[k, :len(b)] = b; c2[k, :len(b)] = np.round(np.repeat(raw2[i][1], 2)[:T] * 255) / 255.0; u, v = _wn(t1[i]), _wn(t2[i]); ex[k] = [float(u == v), _sim(u, v)]   # 2 人目は 4 画素に 1 コマなので、2 倍に引き伸ばして主のコマに合わせる
            p[ids] = self.sess.run(None, {"image": x, "idx": idx, "conf": cf, "mask": mk, "idx2": i2, "conf2": c2, "ex": ex})[0]
        return p


QTH = {"scale": 1.2, "watch": 0.05, "hard": 0.12}   # 目安の基準の既定(プロファイルの quality)


def page_quality(lines, th=None):
    """読み取り結果(OcrPlus の行の一覧)から、そのページがどれだけ苦手そうかの目安を出す。正解は要らない。
    どれも「行の字数で重みづけした」値。
      est_err  : 読み誤った字の割合の見積もり = scale ×(1 − 読み取りの自信の平均)。level はこれで決める
      disagree_chars: 2 人の読み手の読みが、字の単位で食い違った割合(2 人目が読んだ行の中で)
      check    : 要確認の印が付いた字の割合(食い違い・自信の低さ・手書き・外国語のどれか)
      disagree : 2 人の読みが 1 字でも食い違った行の、字の割合(行が長い文書では高く出るので、文書どうしを比べるのには向かない)
      low_conf : 自信が 0.9 未満の行の字の割合
      reread   : 読みにくい行の専門の読み手が読み直した字の割合
      recovered: 行の検出がもらして、後から読み足した字の割合
    level: "ふつう" / "注意" / "苦手"(th = {"scale", "watch", "hard"}。プロファイルの quality)。
    見積もりの式と基準は、統合報告書 6 社のページと、それを読みにくく加工した版(計 270 ページ)で、実際の誤りと照らして決めた(管理簿 7-17)。
    限界: 読めた行の中の誤りを見る目安で、行として見つけられなかった字(縦書き、ごく小さい字)は分からない。手書きや、ほかの種類の文書では確かめていない。"""
    th = {**QTH, **(th or {})}; w = [max(len(o["text"]), 1) for o in lines]; n = sum(w); keys = ("est_err", "disagree_chars", "check", "disagree", "low_conf", "reread", "recovered")
    if not n: return {"lines": 0, "chars": 0, **{k: None for k in keys}, "level": "字なし"}
    f = lambda sel, ws=None: round(sum(a for a, o in zip(w, lines) if sel(o)) / max(n if ws is None else ws, 1), 4)
    n2 = sum(a for a, o in zip(w, lines) if o.get("agree") is not None); n3 = sum(a for a, o in zip(w, lines) if o.get("sim") is not None)
    q = {"lines": len(lines), "chars": n, "est_err": round(min(1.0, th["scale"] * sum(a * (1 - o["conf"]) for a, o in zip(w, lines)) / n), 4),
         "disagree_chars": round(sum(a * (1 - o["sim"]) for a, o in zip(w, lines) if o.get("sim") is not None) / n3, 4) if n3 else None,
         "check": f(lambda o: o["check"]), "disagree": f(lambda o: o.get("agree") is False, n2) if n2 else None,
         "low_conf": f(lambda o: o["conf"] < 0.9), "reread": f(lambda o: o.get("reader") == "hard"), "recovered": f(lambda o: o.get("src") == "rec")}
    q["level"] = "苦手" if q["est_err"] >= th["hard"] else "注意" if q["est_err"] >= th["watch"] else "ふつう"; return q


def doc_quality(pages, th=None):
    """ページごとの目安(page_quality の結果の一覧)→ 文書全体の目安(字数で重みづけ)と、苦手・注意のページの数。"""
    th = {**QTH, **(th or {})}; P = [p for p in pages if p and p.get("chars")]; n = sum(p["chars"] for p in P)
    if not n: return {"pages": len(pages), "chars": 0, "level": "字なし"}
    q = {"pages": len(pages), "chars": n}
    for k in ("est_err", "disagree_chars", "check", "disagree", "low_conf", "reread", "recovered"): v = [(p[k], p["chars"]) for p in P if p.get(k) is not None]; q[k] = round(sum(a * b for a, b in v) / max(sum(b for _, b in v), 1), 4) if v else None
    q["n_hard"] = sum(p["level"] == "苦手" for p in P); q["n_watch"] = sum(p["level"] == "注意" for p in P); q["level"] = "苦手" if q["est_err"] >= th["hard"] else "注意" if q["est_err"] >= th["watch"] else "ふつう"; return q


_HOMOGLYPHS = frozenset("Oo0Il1|ー一カ力口ロタ夕")


_CODE_HOMO = frozenset("0Oo1Il|vyB8S5Z2G6")


class CodeSpecialist:
    """ASCII・数字・コード・記号専門の小型読み取りモデル。英字を含む低信頼コード行および日本語混在行のコード部分領域を再読する。"""
    def __init__(self, onnx_path, threads=2, pool=None, conf_th=0.985):
        self.read = LineReader(onnx_path, threads, fix=False, pool=pool)
        self.char_set = set(self.read.chars) - {"□"}
        self.span_set = self.char_set - {" "}
        self.conf_th = conf_th

    def eligible(self, text, min_conf):
        if not text or len(text) > 56 or min_conf >= self.conf_th:
            return False
        if not all(c in self.char_set for c in text):
            return False
        if any(c.isascii() and c.isalpha() for c in text):
            return True
        return any(c.isdigit() for c in text) and min_conf < 0.96

    def extract_subspans(self, text, raw_item, crop_img):
        if not text or len(text) < 5 or raw_item is None:
            return []
        row, pm = raw_item
        n = len(row)
        chars_t = []
        t = 0
        while t < n:
            cid = int(row[t])
            if cid > 0:
                t0 = t
                pmin = float(pm[t])
                t += 1
                while t < n and int(row[t]) == cid:
                    if float(pm[t]) < pmin:
                        pmin = float(pm[t])
                    t += 1
                chars_t.append((t0, t, pmin))
            else:
                t += 1
        if len(chars_t) != len(text):
            return []
        L = len(text)
        W = crop_img.shape[1]
        scale = W / max(n, 1)
        bg = int(np.percentile(crop_img, 85))
        spans = []
        i = 0
        while i < L:
            if text[i] not in self.span_set:
                i += 1
                continue
            j = i + 1
            while j < L and text[j] in self.span_set:
                j += 1
            a, b = i, j
            while a < b and text[a] in ":,./":
                a += 1
            while b > a and text[b - 1] in ":,./":
                b -= 1
            sub = text[a:b]
            if len(sub) >= 4 and any(c.isascii() and c.isalpha() for c in sub) and any(c.isdigit() or c in "-._/" for c in sub):
                probs = [chars_t[p][2] for p in range(a, b)]
                if min(probs) < self.conf_th:
                    fa = 0.5 * (chars_t[a - 1][1] + chars_t[a][0]) if a > 0 else max(0.0, chars_t[a][0] - 2.5)
                    fb = 0.5 * (chars_t[b - 1][1] + chars_t[b][0]) if b < L else min(float(n), chars_t[b - 1][1] + 2.5)
                    px0 = max(0, int(np.floor(fa * scale)) - 1)
                    px1 = min(W, int(np.ceil(fb * scale)) + 1)
                    if px1 - px0 >= 12:
                        padded = cv2.copyMakeBorder(crop_img[:, px0:px1], 0, 0, 8, 8, cv2.BORDER_CONSTANT, value=bg)
                        spans.append((a, b, sub, probs, padded))
            i = j
        return spans

    @staticmethod
    def apply_subspan(sub, probs, cand_txt, cand_cf, left_adj, right_adj):
        if not cand_txt or len(cand_txt) != len(sub):
            return sub
        mean_orig = sum(probs) / max(len(probs), 1)
        if float(cand_cf) < mean_orig - 0.02:
            return sub
        out = list(sub)
        n = len(sub)
        for p, (c_old, c_new, pr) in enumerate(zip(sub, cand_txt, probs)):
            if c_old == c_new or pr >= 0.90:
                continue
            if not (c_old in _CODE_HOMO and c_new in _CODE_HOMO):
                continue
            out[p] = c_new
        return "".join(out)

    def __call__(self, crops):
        if not crops:
            return [], []
        txts, cfs, _ = self.read.run(crops)
        return txts, cfs


class CTCRescorer:
    """INT8 量子化文字単位双方向 Transformer による安全な CTC Top-K 候補リスコアラ。
    数字を含む候補置換はすべて保護し、金額・数量・管理コードの改変を原理的に防ぐ。"""
    def __init__(self, onnx_path, chars_path, reader_chars, threads=2, alpha=0.10, prob_th=0.96, second_prob_th=0.015):
        self.sess = ort.InferenceSession(onnx_path, ort_opts(threads, arena=True), providers=["CPUExecutionProvider"])
        self.chars = open(chars_path, encoding="utf-8").read().rstrip("\n")
        self.rchars = reader_chars
        self.c2i = {c: i + 1 for i, c in enumerate(self.chars)}
        self.mask_id = len(self.chars) + 1
        self.alpha = float(alpha)
        self.prob_th = float(prob_th)
        self.second_prob_th = float(second_prob_th)

    def rescore_lines(self, texts, topks):
        cands = []
        for idx, (txt, tk) in enumerate(zip(texts, topks)):
            if not tk or not (3 <= len(txt) <= 96) or len(tk) != len(txt):
                continue
            if any(ch not in self.c2i for ch in txt):
                continue
            unc = []
            for p, (ids_k, logp_k, p1) in enumerate(tk):
                if p1 >= self.prob_th or len(ids_k) < 2:
                    continue
                if np.exp(logp_k[1]) < self.second_prob_th:
                    continue
                c0, c1 = self.rchars[ids_k[0] - 1], self.rchars[ids_k[1] - 1]
                if (c0.isdigit() or c1.isdigit()) and not (c0 in _CODE_HOMO and c1 in _CODE_HOMO and not (c0.isdigit() and c1.isdigit())):
                    continue
                if c0 in self.c2i and c1 in self.c2i:
                    unc.append((p, ids_k, logp_k))
            if 1 <= len(unc) <= 6:
                cands.append((idx, txt, unc))
        if not cands:
            return texts
        cands.sort(key=lambda x: len(x[1]))
        out = list(texts)
        n_c = len(cands)
        s = 0
        while s < n_c:
            min_l = len(cands[s][1])
            sum_l = min_l
            e = s + 1
            while e < n_c and (e - s) < 32:
                le = len(cands[e][1])
                cnt = e - s + 1
                if le - min_l > 16 or (cnt >= 4 and (cnt * le - (sum_l + le)) > 0.25 * (sum_l + le)):
                    break
                sum_l += le
                e += 1
            batch = cands[s:e]
            max_l = len(batch[-1][1])
            inp = np.zeros((len(batch), max_l), dtype=np.int64)
            for bi, (_, txt, unc) in enumerate(batch):
                inp[bi, :len(txt)] = [self.c2i[c] for c in txt]
                for p, _, _ in unc:
                    inp[bi, p] = self.mask_id
            lg = self.sess.run(None, {"ids": inp})[0]
            for bi, (idx, txt, unc) in enumerate(batch):
                chars_out = list(txt)
                changed = False
                for p, ids_k, logp_k in unc:
                    v = lg[bi, p]
                    mx = float(v.max())
                    lse = mx + float(np.log(np.exp(v - mx).sum()))
                    c0_ch = chars_out[p]
                    lm_c0 = self.c2i.get(c0_ch)
                    if lm_c0 is None:
                        continue
                    v_c0 = float(v[lm_c0])
                    c0_sc = float(logp_k[0]) + self.alpha * (v_c0 - lse)
                    best_sc = c0_sc
                    best_ch = c0_ch
                    best_v = v_c0
                    for ci, lp_ctc in zip(ids_k, logp_k):
                        ch = self.rchars[ci - 1]
                        lm_id = self.c2i.get(ch)
                        if lm_id is None:
                            continue
                        vv = float(v[lm_id])
                        sc = float(lp_ctc) + self.alpha * (vv - lse)
                        if sc > best_sc:
                            best_sc = sc
                            best_ch = ch
                            best_v = vv
                    if best_ch != c0_ch and best_sc >= c0_sc + 0.03 and (best_v - v_c0) >= 2.5:
                        chars_out[p] = best_ch
                        changed = True
                if changed:
                    out[idx] = "".join(chars_out)
            s = e
        return out


class OcrPlus:
    def __init__(self, line_onnx, det_onnx, check_onnx, threads=4, drop=None, accept=None, recover=True, drop_conf=None, second=None, flag_conf=None, flip=None, p_hand=None, loose=None, route=None, tau=None, par=None, read_threads=None, batch_par=False, route_skip=None, second_skip=None, profile=None, det_limit=None, smart_skip=None, code=None, rescore=None):
        """profile: 分野ごとの決めごと(domain.py)。名前 / JSON のパス / dict。None なら環境変数 OCR_PROFILE、無ければ audit = 今までの値)。
          プロファイルが detect.model・check.model・read.models(main / hard / second / ver) でモデルを決めているときは、呼び出し側が渡したものより、そちらを使う(general や commercial がそう。audit は決めていないので、渡したものを使う)。
          渡した読み手を必ず使いたいとき(軽い読み手の試しなど)は、profile に domain.without_models(プロファイル) を渡す。
        drop・accept・drop_conf・flag_conf・flip・p_hand・loose・tau・det_limit は、指定しなければプロファイルの値を使う。
          drop: 「字ではない」確率がこれ以上の行を落とす。accept: 抽出漏れの候補は「字(正しい向き)」の確率がこれ以上なら読み足す。
        second: 2 人目の読み手(別の作りの読み取りモデル)。主の読みと食い違う行・自信が flag_conf 未満の行を「要確認」にする。
        route = (v3 の ver.onnx, h1 の line_fast.onnx): v3 の点数が tau 未満の行を h1 で読み直す(2 人目の読み手が要る)。"""
        import domain as _prof
        self.profile = P = _prof.load(profile); C = P["check"]; pick = lambda v, k: C[k] if v is None else v; fix = P["read"]["fixes"]; kw = P["read"].get("kana_words") or None
        self.pol = P["read"].get("polarity", "median"); self.vertical = P["read"].get("vertical", "rotate"); self.two_scale = P["detect"].get("two_scale", False)   # 白抜きの決め方、縦に長い枠の読み方(ocr_pipe.crop / crop_restack)、行を 2 つの大きさで探すか(ocr_pipe.merge_scales。"auto" なら要りそうなページだけ = ocr_pipe.need_second)
        if self.two_scale not in (False, True, "auto", "local", "stuck"): raise ValueError(f'detect.two_scale は false / true / "auto" / "local" / "stuck" のどれか: {self.two_scale!r}')
        self.up = float(P["detect"].get("up") or 1.0); here = os.path.dirname(os.path.abspath(__file__)); rm = P["read"].get("models") or {}; mp = lambda q: q if os.path.isabs(q) else os.path.join(here, q)   # プロファイルがモデルを決めているとき(detect.model、check.model、read.models)は、呼び出し側が渡したものより優先する(分野ごとに、決めごととモデルの組を 1 か所で選ぶため)。パスは ocr/ から
        if not 0.5 <= self.up <= 4.0: raise ValueError(f"detect.up は 0.5〜4.0: {self.up!r}")
        if P["detect"].get("model"): det_onnx = mp(P["detect"]["model"])
        if C.get("model"): check_onnx = mp(C["model"])
        if rm.get("main"): line_onnx = mp(rm["main"])
        if rm.get("second") and second: second = mp(rm["second"])                      # 2 人目・読み直しは、呼び出し側が使うと言ったときだけ(使う / 使わないは今までどおり引数で決まる)
        if route: route = (mp(rm["ver"]) if rm.get("ver") else route[0], mp(rm["hard"]) if rm.get("hard") else route[1])
        if code is False: code = None
        elif code is None and rm.get("code"): code = mp(rm["code"])
        if rescore is False: rescore = None
        elif rescore is None and rm.get("rescore"): rescore = mp(rm["rescore"])
        self.models = {"det": det_onnx, "main": line_onnx, "second": second, "hard": route[1] if route else None, "check": check_onnx, "ver": route[0] if route else None, "code": code, "rescore": rescore}   # 実際に使うモデル(確かめ用)
        rt = read_threads or threads; bp = _BPOOL if batch_par else None; self.route_skip = route_skip; self.second_skip = second_skip; self.nsec = [0, 0]; self.t = [0.0] * 7; self.nroute = [0, 0]; self.t2 = 0.0   # t2: 2 回目の行検出にかかった時間(判定を含む)
        if smart_skip is None:
            env_ss = os.environ.get("OCR_SMART_SKIP", "")
            self.smart_skip = tuple(float(x) for x in env_ss.split(",")) if "," in env_ss else (False if env_ss == "0" else (0.999, 7.0))
        else:
            self.smart_skip = smart_skip
        self.det = LineDet(det_onnx, threads, limit=P["detect"]["limit"] if det_limit is None else det_limit, th=P["detect"]["th"]); self.read = LineReader(line_onnx, rt, fix=fix, pool=bp, words=kw); self.chk = LineChecker(check_onnx, threads)
        self.drop, self.accept, self.recover, self.drop_conf = pick(drop, "drop"), pick(accept, "accept"), recover, pick(drop_conf, "drop_conf"); self.flag_conf = pick(flag_conf, "flag_conf"); self.flag_sim = C.get("flag_sim"); self.flip, self.p_hand = pick(flip, "flip"), pick(p_hand, "p_hand"); self.loose = pick(loose, "loose")
        self.second = LineReader(second, rt, fix=fix, pool=bp, words=kw) if second else None; self.par = (os.environ.get("OCR_PAR", "1") != "0") if par is None else par
        self.route = Router(route[0], route[1], self.read.chars, self.second.chars, threads, pick(tau, "tau"), pool=bp, fix=fix, words=kw) if route and self.second else None
        self.code = CodeSpecialist(code, max(1, min(threads, 4)), pool=bp) if code else None
        if rescore:
            rdir = os.path.dirname(os.path.abspath(rescore))
            self.rescore = CTCRescorer(rescore, os.path.join(rdir, "chars.txt"), self.read.chars, max(1, min(threads, 4)), alpha=float(rm.get("rescore_alpha", 0.10)))
        else:
            self.rescore = None

    def __call__(self, bgr, info=None, seal=None, on_orient=None, auto_view=True, det_limit_override=None, seal_bgr=None):
        """seal: SealPlus を渡すと、向きが決まった時点で押印も並行して探す(結果は info["seals"])。
        on_orient: (side, up) -> None を渡すと、向きが決まった時点で呼ばれる(表の先行起動用)。"""
        info = {} if info is None else info
        view = prepare_active_view(bgr, self.pol, self.det.limit, 1024) if auto_view else None
        work_bgr = view["work_bgr"] if view is not None else bgr
        lim = det_limit_override if det_limit_override is not None else (view["det_limit"] if view is not None else None)
        s_bgr = bgr if seal_bgr is None else seal_bgr
        out = self._run(work_bgr, info, seal, on_orient=on_orient, det_limit=lim, seal_bgr=s_bgr)
        if view is not None and view["is_active"]:
            for o in out:
                o["box"] = map_quad_view(o["box"], view)
            if info.get("dropped"):
                info["dropped"] = [map_quad_view(q, view) for q in info["dropped"]]
        if seal is not None and "seals" not in info: t = time.time(); info["seals"] = seal(s_bgr); info["t_seal"] = time.time() - t   # 行が 1 本も無いページは、向きを変えずに探す
        return out

    def _second(self, g, Q, limit=None):
        """2 回目の行検出(2 倍の大きさ)。→ (理由, 枠) か None(しなかった)。two_scale: true いつもページ全体 / "auto" 要りそうなページだけ全体 / "local" 縦に長い枠・くっついた枠のまわりだけ / "stuck" くっついた2段枠だけ局所分割"""
        t = time.time()
        if self.two_scale == "stuck":
            Q_sp = split_stuck(self.det, g, Q, limit=limit); self.t2 += time.time() - t
            return ("stuck", Q_sp) if Q_sp is not None else None
        if self.two_scale == "local": Q2 = second_local(self.det, g, Q, limit=limit); out = None if Q2 is None else ("always", self.det(g, up=2.0, limit=limit)) if isinstance(Q2, str) else ("local", Q2)
        else: why = "always" if self.two_scale is True else need_second(g, Q); out = (why, self.det(g, up=2.0, limit=limit)) if why else None
        self.t2 += time.time() - t; return out

    def _select_second(self, cs, P, EX, rd0, cf0, raw1, margins):
        """2 人目の読み手 g1 と振り分け v3 をかける行の番号を返す。"""
        bad = (P[:, 2] >= self.drop) & (np.asarray(cf0) < self.drop_conf)
        if self.second_skip is not None:
            need = [k for k in range(len(cs)) if not bad[k] and (not (raw1[k][0] > 0).any() or float(raw1[k][1][raw1[k][0] > 0].min()) < self.second_skip)]
            self.nsec[0] += len(need); self.nsec[1] += len(cs); return bad, need
        if self.smart_skip:
            conf_th, margin_th = self.smart_skip if isinstance(self.smart_skip, tuple) else (0.995, 5.5)
            need = []
            for k in range(len(cs)):
                if bad[k]: continue
                r = raw1[k][0]; nb = r > 0
                if (not nb.any() or cf0[k] < self.flag_conf or EX[k, 0] >= self.p_hand or EX[k, 3] >= 0.5
                        or float(raw1[k][1][nb].min()) < conf_th or float(margins[k]) < margin_th
                        or not _HOMOGLYPHS.isdisjoint(rd0[k])):
                    need.append(k)
            self.nsec[0] += len(need); self.nsec[1] += len(cs); return bad, need
        need = [k for k in range(len(cs)) if not bad[k]]
        return bad, need

    def _run_stage1(self, bgr, info, seal=None, on_orient=None, defer_second=False, det_limit=None, seal_bgr=None):
        g = ocr_to_gray(bgr, self.pol) if bgr.ndim == 3 else bgr; t = time.time(); Q = self.det(g, up=self.up, limit=det_limit); why = self._second(g, Q, limit=det_limit) if self.two_scale else None; Q = (why[1] if why[0] == "stuck" else merge_scales(Q, why[1])) if why else Q; why = why and why[0]; self.t[0] += time.time() - t; info.update(side=False, up=False, dropped=[], second_det=why)
        if len(Q) == 0: return None
        t = time.time(); bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q; W0 = g.shape[1]
        if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], W0 - 1 - q[:, 0]], 1)) for q in Q])
        back = (lambda q: np.stack([W0 - 1 - q[:, 1], q[:, 0]], 1)) if side else (lambda q: q)
        sp = self.vertical == "restack"; cr = [crop(G, q, self.pol, sp) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k] for k in keep]; self.t[1] += time.time() - t
        if not cs: return None
        t = time.time(); P = self.chk(cs); wt = np.array([c.shape[1] for c in cs], np.float32); up = float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum())
        EX = self.chk.last
        if up: cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]; P = P[:, [1, 0, 2]]
        nflip = 0; fl = [False] * len(cs)
        if self.flip <= 1.0 and len(cs) >= 2:
            cy = np.array([R[keep[k]][:, 1].mean() for k in range(len(cs))], np.float32); hh = float(np.median([np.linalg.norm(R[keep[k]][3] - R[keep[k]][0]) for k in range(len(cs))])); d = (P[:, 1] - P[:, 0]) * np.sqrt(wt); Wm = np.exp(-0.5 * ((cy[:, None] - cy[None]) / (4.0 * max(hh, 8.0))) ** 2); vote = Wm @ d
            for k in np.where((vote > 0) & (P[:, 0] < self.flip))[0]: cs[k] = np.ascontiguousarray(cs[k][::-1, ::-1]); P[k] = P[k, [1, 0, 2]]; EX[k] = EX[k]; fl[k] = True; nflip += 1
        info["line_flips"] = nflip; vert = [False] * len(cs)
        if sp:
            tall = [(k, a) for k, a in ((k, crop_restack(G, R[keep[k]], self.pol)) for k in range(len(cs)) if is_tall(R[keep[k]])) if a is not None]
            if tall:
                alt = [np.ascontiguousarray(a[::-1, ::-1]) if (up != fl[k]) else a for k, a in tall]; c0 = self.read.run([cs[k] for k, _ in tall])[1]; c1 = self.read.run(alt)[1]
                for (k, _), a, x0, x1 in zip(tall, alt, c0, c1):
                    if x1 > x0: cs[k] = a; vert[k] = True
            info["vertical"] = [len(tall), int(sum(vert))]
        self.t[2] += time.time() - t; info.update(side=bool(side), up=bool(up), _g_or=(np.ascontiguousarray(G[::-1, ::-1]) if up else G))
        fseal = _POOL.submit(seal.oriented, bgr if seal_bgr is None else seal_bgr, bool(side), bool(up)) if seal is not None else None
        if on_orient is not None: on_orient(bool(side), bool(up))

        want_margin = bool(self.smart_skip and self.second and self.second_skip is None)
        want_topk = 4 if self.rescore is not None else 0
        def f_main(): t = time.time(); r = self.read.run(cs, return_margin=want_margin, return_topk=want_topk); self.t[3] += time.time() - t; return r

        def f_second():
            if not self.second: return None
            t = time.time(); r = self.second.run(cs); self.t[5] += time.time() - t; return r

        def f_recover():
            if not self.recover: return []
            t = time.time(); C = find_residual(G, R[keep]); res = []
            if len(C):
                cc = [crop(G, q, self.pol, sp) for q in C]; ok = [k for k, c in enumerate(cc) if c is not None]; cc = [np.ascontiguousarray(cc[k][::-1, ::-1]) if up else cc[k] for k in ok]
                if cc:
                    P2 = self.chk(cc); E2 = self.chk.last; sel = [k for k in range(len(cc)) if P2[k, 0] >= self.accept]
                    if sel:
                        r3, c3, _ = self.read.run([cc[k] for k in sel]); res = [{"box": [[round(float(v), 1) for v in p] for p in back(C[ok[k]])], "text": r, "conf": round(float(c), 3), "p_text": round(float(P2[k, 0]), 3), "src": "rec", "kind": "手書き" if E2[k, 0] >= self.p_hand else "印字", "script": ("日本語", "英数字", "その他")[int(E2[k, 1:].argmax())], "check": True, "p_ok": None, "reader": "main", "agree": None, "sim": None, "min_conf": None, "diff": None, "vert": False} for k, r, c in zip(sel, r3, c3) if r and c >= 0.5]
            self.t[4] += time.time() - t; return res

        run_sec_par = bool(self.second and not defer_second and self.second_skip is None and not self.smart_skip)
        if self.par:
            if run_sec_par:
                fm, fs_, fr = _POOL.submit(f_main), _POOL.submit(f_second), _POOL.submit(f_recover)
                mres, sec, rec = fm.result(), fs_.result(), fr.result()
            else:
                fm, fr = _POOL.submit(f_main), _POOL.submit(f_recover)
                mres, rec = fm.result(), fr.result(); sec = None
        else:
            mres = f_main(); sec = f_second() if run_sec_par else None; rec = f_recover()
        if want_margin and want_topk: rd0, cf0, raw1, margins, topks = mres
        elif want_margin: rd0, cf0, raw1, margins = mres; topks = None
        elif want_topk: rd0, cf0, raw1, topks = mres; margins = None
        else: rd0, cf0, raw1 = mres; margins = None; topks = None
        return dict(Q=Q, keep=keep, P=P, EX=EX, cs=cs, vert=vert, rd0=rd0, cf0=cf0, raw1=raw1, margins=margins, topks=topks, sec=sec, rec=rec, fseal=fseal, side=bool(side), up=bool(up))

    def _run_stage2(self, st, info):
        if st is None: return []
        Q, keep, P, EX, cs, vert = st["Q"], st["keep"], st["P"], st["EX"], st["cs"], st["vert"]
        rd0, cf0, raw1, margins, topks, sec, rec, fseal = st["rd0"], st["cf0"], st["raw1"], st["margins"], st.get("topks"), st["sec"], st["rec"], st["fseal"]
        if sec is None and self.second:
            bad, need = self._select_second(cs, P, EX, rd0, cf0, raw1, margins)
            t = time.time(); r = self.second.run([cs[k] for k in need]) if need else ([], [], []); self.t[5] += time.time() - t
            sec = (list(rd0), list(cf0), [None] * len(cs))
            for j, k in enumerate(need): sec[0][k] = r[0][j]; sec[1][k] = r[1][j]; sec[2][k] = r[2][j]
        else:
            bad = (P[:, 2] >= self.drop) & (np.asarray(cf0) < self.drop_conf)
        good = [k for k in range(len(cs)) if not bad[k]]; vf = lambda k, s_: fix_vertical(s_) if vert[k] and s_ else s_; rd = [vf(k, rd0[k]) for k in good]; cf = [cf0[k] for k in good]   # 「字ではない」かつ読み取りの自信も低い行だけ落とす
        r2 = [vf(k, sec[0][k]) for k in good] if sec else [None] * len(good); tr = str.maketrans('O○×~□▲【】', '00X-口A[]') if self.loose else {}; same = lambda a, b: b is None or _nz(a).translate(tr) == _nz(b).translate(tr)
        pok = [None] * len(good); who = ["main"] * len(good)
        mc = [(lambda r: round(float(r[1][r[0] > 0].min()), 3) if (r[0] > 0).any() else 0.0)(raw1[k]) for k in good]   # 主の読み手の、いちばん自信の低い字
        sm = [None if b is None else round(_sim(_wn(r), _wn(b)), 3) for r, b in zip(rd, r2)]   # 2 人の読みが、字の単位でどれだけ同じか(1 = 全部同じ)
        differ = (lambda r, b, s_: not same(r, b)) if self.flag_sim is None else (lambda r, b, s_: s_ is not None and s_ < self.flag_sim)   # 食い違いで要確認にする条件: 1 字でも違えば(今まで)/ 似ている度合いが flag_sim 未満なら
        if self.route and good:   # 専門モデルへの振り分け: 読めていなさそうな行だけ、読みにくいページ専門の読み手で読み直す(主と 2 人目の読みが要るので、ここは後)
            t = time.time(); todo = [j for j in range(len(good)) if sec[2][good[j]] is not None]   # 2 人目が読まなかった行(自信が高い行)は振り分けない
            if self.route_skip is not None: todo = [j for j in todo if not (_wn(rd[j]) == _wn(r2[j]) and (lambda r: bool((r[0] > 0).any()) and float(r[1][r[0] > 0].min()) >= self.route_skip)(raw1[good[j]]))]   # 2 人の読みが一致して自信も高い行は、採点を省く
            pv = np.ones(len(good), np.float32)
            if todo: pv[todo] = self.route.score([cs[good[j]] for j in todo], [raw1[good[j]] for j in todo], [sec[2][good[j]] for j in todo], [rd[j] for j in todo], [r2[j] for j in todo])
            self.nskip = getattr(self, "nskip", 0) + len(good) - len(todo); use = [j for j in range(len(good)) if pv[j] < self.route.tau]; pok = [round(float(v), 3) for v in pv]; self.nroute[0] += len(use); self.nroute[1] += len(good)
            if use:
                rh, ch, _ = self.route.hard.run([cs[good[j]] for j in use])
                for j, a, b in zip(use, rh, ch):
                    if a: rd[j] = vf(good[j], a); cf[j] = b; who[j] = "hard"
            self.t[6] += time.time() - t
        if self.rescore is not None and topks is not None and good:
            t_r = time.time()
            tk_good = [topks[k] if (who[j] == "main" and not vert[k]) else None for j, k in enumerate(good)]
            rd = self.rescore.rescore_lines(rd, tk_good)
            self.t[6] += time.time() - t_r
        if self.code is not None and good:
            t_c = time.time()
            code_idx = []
            span_jobs = []
            for j, k in enumerate(good):
                if who[j] != "main" or vert[k]:
                    continue
                if self.code.eligible(rd[j], mc[j]):
                    code_idx.append(j)
                elif mc[j] < self.code.conf_th and not all(c in self.code.char_set for c in rd[j]):
                    for a_i, b_i, sub_s, probs_s, pad_crop in self.code.extract_subspans(rd[j], raw1[k], cs[k]):
                        span_jobs.append((j, a_i, b_i, sub_s, probs_s, pad_crop))
            all_crops = [cs[good[j]] for j in code_idx] + [x[5] for x in span_jobs]
            if all_crops:
                ct, cc = self.code(all_crops)
                n_full = len(code_idx)
                for j, a, b in zip(code_idx, ct[:n_full], cc[:n_full]):
                    has_a = any(c.isascii() and c.isalpha() for c in rd[j])
                    if a and float(b) >= (cf[j] - 0.02 if has_a else cf[j] + 0.005):
                        if "," in rd[j] and "." in a and rd[j].replace(",", ".") == a:
                            continue
                        rd[j] = a; cf[j] = float(b); who[j] = "code"
                if span_jobs:
                    by_line = {}
                    for (j, a_i, b_i, sub_s, probs_s, _), c_txt, c_cf in zip(span_jobs, ct[n_full:], cc[n_full:]):
                        L_txt = len(rd[j])
                        rep = self.code.apply_subspan(sub_s, probs_s, c_txt, c_cf, a_i > 0, b_i < L_txt)
                        if rep != sub_s:
                            by_line.setdefault(j, []).append((a_i, b_i, rep))
                    for j, edits in by_line.items():
                        s_cur = rd[j]
                        for a_i, b_i, rep in reversed(edits):
                            s_cur = s_cur[:a_i] + rep + s_cur[b_i:]
                        rd[j] = s_cur
                        who[j] = "code"
            self.t[5] += time.time() - t_c
        out = [{"box": [[round(float(v), 1) for v in p] for p in Q[keep[k]]], "text": r, "conf": round(float(c), 3), "p_text": round(float(1 - P[k, 2]), 3), "src": "det", "kind": "手書き" if EX[k, 0] >= self.p_hand else "印字", "script": ("日本語", "英数字", "その他")[int(EX[k, 1:].argmax())], "check": bool(c < self.flag_conf or differ(r, b, sv) or EX[k, 0] >= self.p_hand or EX[k, 3] >= 0.5), "p_ok": po, "reader": wh, "agree": None if b is None else bool(same(r, b)), "sim": sv, "min_conf": m, "diff": diff_spans(r, b, tr), "vert": vert[k]} for k, r, c, b, po, wh, m, sv in zip(good, rd, cf, r2, pok, who, mc, sm) if r]   # agree: 2 人目の読みと合ったか(2 人目が読んでいなければ None)。sim: 字の単位で同じ割合。diff: 2 人目と食い違う字の位置。vert: 縦組みの列として読んだ行
        info["dropped"] = [[[round(float(v), 1) for v in p] for p in Q[keep[k]]] for k in range(len(cs)) if bad[k]]
        if fseal is not None and "seals" not in info: info["seals"], info["t_seal"] = fseal.result()
        rec = _filter_dup_rec(out, rec)
        info["quality"] = page_quality(out + rec, self.profile["quality"])   # このページがどれだけ苦手そうか(正解なしで分かる目安)
        return out + rec

    def _run(self, bgr, info, seal=None, on_orient=None, det_limit=None, seal_bgr=None):
        """→ [{box, text, conf, p_text, src}](src = "det" 検出した行 / "rec" 抽出漏れの確認で読み足した行)。info に 向き・落とした行 を入れる。"""
        info = {} if info is None else info
        st = self._run_stage1(bgr, info, seal=seal, on_orient=on_orient, defer_second=False, det_limit=det_limit, seal_bgr=seal_bgr)
        return self._run_stage2(st, info)


class SealChecker:
    """切り出した押印の候補(SealPipe の出力)に、「本当に印影か」の確率 p_seal を付ける。"""
    def __init__(self, onnx, threads=4):
        """onnx: モデルのファイル。一覧で渡すと、それぞれの確率の平均を使う(2 つの目で見る)。"""
        self.more = [SealChecker(f, threads) for f in onnx[1:]] if isinstance(onnx, (list, tuple)) else []; onnx = onnx[0] if isinstance(onnx, (list, tuple)) else onnx
        so = ort_opts(threads, arena=True); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); r = self.sess.get_inputs()[0].shape[2]; self.res = r if isinstance(r, int) else 128   # モデルが求める入力の大きさ(s3b〜s3d は 128、s3e は 160)

    def _prep_batch(self, items):
        if self.res == 128 and all("_c128" in o for o in items):
            arr = np.stack([o["_c128"] for o in items])
        else:
            arr = np.stack([cv2.cvtColor(cv2.resize(o["crop"], (self.res, self.res), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for o in items])
        return arr.transpose(0, 3, 1, 2).astype(np.float32) * np.float32(1.0 / 255.0)

    def __call__(self, items, _x128=None):
        if not items: return items
        x = _x128 if (_x128 is not None and self.res == 128) else self._prep_batch(items)
        p = self.sess.run(None, {"image": x})[0]
        if self.more:
            x128 = x if self.res == 128 else None
            ps = [np.asarray(p, np.float32).reshape(-1)]
            for c in self.more: c(items, _x128=x128); ps.append(np.array([o["p_seal"] for o in items], np.float32))
            p = np.mean(ps, 0)
        for o, v in zip(items, p): o["p_seal"] = round(float(v), 3)
        return items


class SealPlus:
    """ページ画像 → 押印の候補(確率 0.2 以上)。sure = True は、確かめるモデルの確率が P_SURE 以上(確実)。False は候補どまり(後ろの段や人が見極める)。
    いまの構成(管理簿 7-9〜7-11 節): 探すモデル s1v4 に長辺 LONG = 1320 で渡し、確かめるモデルは s3d と s3f の平均。oriented() は、ページを正しい向きに回してから探す。
    検証データ C の全 425 ページ(押印 357 個): 確実 95.2%、候補以上 98.3%。余分な候補は 確実 0.04 個/ページ、候補以上 0.25 個/ページ。"""
    P_SURE = 0.5; P_CAND = 0.2; LONG = 1320; STRONG = 0.0   # 既定の値(プロファイル audit と同じ)。STRONG(印影だけにした結果の濃さの下限)は使っていない。以前は 長辺 880 → 1100、STRONG 0.01 → 0.004、P_SURE 0.3 → 0.5 と変えてきた

    def __init__(self, s1, s2, s3, threads=4, profile=None):
        """profile: 分野ごとの決めごと(domain.py)。押印の基準(長辺、確実・候補の確率、seal.models)をここから取る。"""
        from seal_pipe import SealPipe
        import domain as _prof
        S = _prof.load(profile)["seal"]; self.P_SURE, self.P_CAND, self.LONG = S["p_sure"], S["p_cand"], S["long_side"]
        here = os.path.dirname(os.path.abspath(__file__)); mp = lambda q: q if os.path.isabs(q) else os.path.join(here, q)
        if S.get("models"):
            m = S["models"]
            s3 = [mp(q) for q in m] if isinstance(m, (list, tuple)) else mp(m)
        self.models = list(s3) if isinstance(s3, (list, tuple)) else [s3]
        self.pipe = SealPipe(s1, s2, threads, keep=0, long_side=self.LONG, clean=False); self.chk = SealChecker(s3, threads)

    def __call__(self, bgr):
        out = [o for o in self.chk(self.pipe(bgr)) if o["p_seal"] >= self.P_CAND]
        out.sort(key=lambda o: (o["p_seal"] >= self.P_SURE, o["p_seal"], o["score"]), reverse=True)
        kept = []
        for o in out:
            a = o["box"]
            aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            drop = False
            for k in kept:
                b = k["box"]
                iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = iw * ih
                ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                if inter / (aa + ab - inter) > 0.55 or (inter / aa > 0.80 and ab <= 3.2 * aa):
                    drop = True
                    break
            if not drop:
                kept.append(o)
        self.pipe.clean_items(kept)   # NMS 通過後の候補だけに s2 を適用する
        out = [o for o in kept if o["strong"] >= self.STRONG] if self.STRONG > 0 else kept
        for o in out: o["sure"] = bool(o["p_seal"] >= self.P_SURE)
        return out

    def oriented(self, bgr, side=False, up=False):
        """横倒し(side)・上下逆(up)のページを正しい向きに回してから探す。→ (候補の一覧, かかった秒)。箱は元の画像の座標に戻す。切り抜きは正しい向きのまま。"""
        t = time.time(); H, W = bgr.shape[:2]; k = (1 if side else 0) + (2 if up else 0); out = self(np.ascontiguousarray(np.rot90(bgr, k)) if k else bgr)
        for o in out:
            b = list(o["box"])
            for j in range(k, 0, -1): Wp = W if (j - 1) % 2 == 0 else H; b = [Wp - b[3], b[0], Wp - b[1], b[2]]   # 反時計回り 90 度を 1 回ぶん戻す
            o["box"] = [int(v) for v in b]
        return out, time.time() - t


if __name__ == "__main__":
    pipe = OcrPlus(*sys.argv[1:4])
    for f in sys.argv[4:]:
        info = {}; t = time.time(); res = pipe(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), info); print(f"== {f}: {len(res)} 行(うち読み足し {sum(o['src'] == 'rec' for o in res)}、落とした行 {len(info['dropped'])})、{time.time() - t:.2f} 秒、向き: 横倒し {info['side']} 上下逆 {info['up']}")
        json.dump(res, open(f.rsplit(".", 1)[0] + ".ocr.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("内訳(秒): 検出 %.2f, 切り抜き %.2f, 行の確認 %.2f, 読み取り %.2f, 抽出漏れの確認 %.2f, 2 人目の読み %.2f" % tuple(pipe.t))
