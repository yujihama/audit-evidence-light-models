"""検出・読み取り・押印の結果を、専門の小さなモデルで確かめ直す仕組み(CPU、onnxruntime と OpenCV だけ)。
  LineChecker  : 行の切り抜きを「字(正しい向き)/ 字(上下逆)/ 字ではない」に分ける(linecheck.py で学習)。ページの向きの決定と、字ではない行の除外に使う。
  find_residual: どの行の箱にも入っていないインクのかたまりを探す(抽出漏れの候補)。罫線と細かい点は除く。
  OcrPlus      : 行の検出 → 向き → 字ではない行を落とす → 読み取り → 抽出漏れの候補を確かめて読み足す、までを通しで行う。各行に確からしさと由来(検出 / 読み足し)を付ける。
  SealChecker  : 切り出した押印の候補が本当に印影かを確かめる(train_seal3.py で学習)。
usage(単体): python checks.py LINE.onnx DET.onnx CHECK.onnx IMAGE [IMAGE ...]"""
import difflib, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
_BPOOL = ThreadPoolExecutor(8)
_POOL = ThreadPoolExecutor(8)
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import (
    LineDet, LineReader, coalesce_inline_boxes, crop, crop_restack, dedup_detected_boxes,
    fix_vertical, is_tall, map_box_view, map_quad_view, merge_scales, merge_vertical_fragments,
    need_second, ocr_to_gray, order, ort_opts, prepare_active_view,
    preprocess_page_gray, quad_overlap_metrics, second_local, split_stuck,
)


def _nz(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", s).upper() if not c.isspace())


class LineChecker:
    def __init__(self, onnx, threads=4):
        so = ort_opts(threads, arena=True); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
        self.icon_probs = []

    def __call__(self, crops):
        """行の切り抜き(高さ 32)の一覧 → 確率 [N, 3](字・正しい向き / 字・上下逆 / 字ではない)。9ch以上なら icon_probs も保持。"""
        n = len(crops)
        if not n:
            self.last = np.zeros((0, 4), np.float32)
            self.icon_probs = []
            return np.zeros((0, 3), np.float32)
        out = np.zeros((n, 3), np.float32); ex = np.zeros((n, 4), np.float32); ex[:, 1] = 1.0
        icon_p = [np.zeros(0, np.float32) for _ in range(n)]
        widths = [c.shape[1] for c in crops]; o = np.argsort(widths, kind="stable"); inv255 = np.float32(1.0 / 255.0)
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
                t4 = max(1, (widths[i] + 3) // 4)
                z = lg[k, :, :t4].mean(1)
                if len(z) == 3:
                    e = np.exp(z - z.max()); out[i] = e / e.sum()
                else:
                    e0 = np.exp(z[:3] - z[:3].max()); kd = e0 / e0.sum()
                    e1 = np.exp(z[3:5] - z[3:5].max()); od = e1 / e1.sum()
                    e2 = np.exp(z[5:8] - z[5:8].max()); sc = e2 / e2.sum()
                    out[i] = [(1 - kd[2]) * od[0], (1 - kd[2]) * od[1], kd[2]]; ex[i] = [kd[1] / max(1 - kd[2], 1e-6), sc[0], sc[1], sc[2]]
                    if lg.shape[1] >= 9:
                        v8 = np.clip(lg[k, 8, :t4], -30.0, 30.0)
                        icon_p[i] = (1.0 / (1.0 + np.exp(-v8))).astype(np.float32)
        self.last = ex; self.icon_probs = icon_p; return out

    @staticmethod
    def filter(text, cf, p_text, has_unk=False, drop=0.9, drop_conf=0.7, strict_short=False):
        """低信頼非文字ノイズ・極端に潰れた境界ゴミ行を除外する(True=保持, False=除外)。"""
        t = (text or "").strip()
        n = len(t)
        cf_f = float(cf)
        pt_f = float(p_text)
        p_bg = 1.0 - pt_f
        if p_bg >= float(drop) and cf_f < float(drop_conf):
            return False
        if strict_short:
            if p_bg >= 0.62 and n <= 2 and cf_f < 0.85:
                return False
            if n <= 2 and (has_unk or ("□" in t) or ("■" in t)) and cf_f < 0.50 and pt_f < 0.72:
                return False
            if n <= 2 and cf_f < 0.28 and pt_f < 0.60:
                return False
        return True

    def icon_prob_single(self, crop_u8):
        """単一行クロップの 9ch アイコン確率配列 [W/4] をスレッドセーフに計算する。"""
        if crop_u8 is None or crop_u8.size == 0 or crop_u8.shape[0] != 32:
            return np.zeros(0, np.float32)
        wi = int(crop_u8.shape[1])
        w = (wi + 15) // 16 * 16
        x = np.ones((1, 1, 32, w), np.float32)
        np.multiply(crop_u8, np.float32(1.0 / 255.0), out=x[0, 0, :, :wi], casting="unsafe")
        lg = self.sess.run(None, {"image": x})[0]
        if lg.shape[1] < 9:
            return np.zeros(0, np.float32)
        t4 = max(1, (wi + 3) // 4)
        v8 = np.clip(lg[0, 8, :t4], -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-v8))).astype(np.float32)


def _extract_icon_spans(crop_img, icon_prob, px_shift=0):
    """9ch目の空間アイコン確率 [W/4] と実画像画素から検証済みアイコン区間 [(px0, px1, peak, mean)] を抽出する。"""
    if icon_prob is None or len(icon_prob) == 0 or crop_img is None or crop_img.size == 0:
        return []
    W = int(crop_img.shape[1])
    t4 = len(icon_prob)
    raw = []
    f = 0
    while f < t4:
        if float(icon_prob[f]) >= 0.50:
            e = f + 1
            while e < t4 and float(icon_prob[e]) >= 0.50:
                e += 1
            if (e - f) >= 2 and float(icon_prob[f:e].max()) >= 0.80:
                raw.append([f, e])
            f = e
        else:
            f += 1
    if not raw:
        return []
    merged = [raw[0]]
    for f0, f1 in raw[1:]:
        pf0, pf1 = merged[-1]
        if f0 - pf1 <= 1 and (f0 == pf1 or float(icon_prob[pf1:f0].min()) >= 0.32):
            merged[-1][1] = f1
        else:
            merged.append([f0, f1])
    spans = []
    for f0, f1 in merged:
        nf = f1 - f0
        if nf < 2:
            continue
        seg_p = icon_prob[f0:f1]
        pk = float(seg_p.max())
        mn = float(seg_p.mean())
        if nf == 2 and (pk < 0.88 or mn < 0.74):
            continue
        if nf == 3 and (pk < 0.86 or mn < 0.72):
            continue
        if nf >= 4 and (pk < 0.80 or mn < 0.65):
            continue
        px0 = max(0, min(W, int(4 * f0 - px_shift)))
        px1 = max(0, min(W, int(4 * f1 - px_shift)))
        if px1 <= px0:
            continue
        sub = crop_img[:, px0:px1]
        if sub.size < 32:
            continue
        p04, p85, p96 = np.percentile(sub, (4.0, 85.0, 96.0))
        if float(p96 - p04) < 48.0:
            continue
        thr = min(200.0, float(p85) - 38.0)
        if int((sub < thr).sum()) < 20:
            continue
        spans.append((px0, px1, pk, mn))
    return spans


_ICON_SHAPE_ALIASES = frozenset("○●◎△▲▽▼◇◆☆★O口ロ図回田凹凸")
_ICON_ENCLOSED_KANJI = frozenset("図回田凹凸")


def _unframe_cell(a):
    """表枠線がクロップ内に四辺丸ごと入り内部文字が極小(4〜10px)に潰れている場合のみ枠内文字を再拡大する。"""
    if a is None or a.shape[1] < 40 or a.shape[1] > 160:
        return a
    ink = a < 200
    rules = np.flatnonzero(ink.mean(1) >= 0.72)
    if len(rules) < 2:
        return a
    gap = int(np.argmax(np.diff(rules)))
    top, bottom = int(rules[gap]) + 1, int(rules[gap + 1])
    if not 10 <= bottom - top <= 22:
        return a
    cols = np.flatnonzero(ink[top:bottom].mean(0) >= 0.85)
    if len(cols) < 2:
        return a
    gap = int(np.argmax(np.diff(cols)))
    left, right = int(cols[gap]) + 1, int(cols[gap + 1])
    if right - left < 0.60 * a.shape[1]:
        return a
    inner = a[top + 1 : bottom - 1, left:right]
    if inner.size == 0:
        return a
    x, y, w, h = cv2.boundingRect((inner < 180).astype(np.uint8))
    if h < 4 or h > 10 or w < 2 * h:
        return a
    pad = max(2, round(0.25 * h))
    tight = np.pad(inner[y : y + h, x : x + w], pad, constant_values=255)
    return cv2.resize(tight, (max(16, round(32 * tight.shape[1] / tight.shape[0])), 32), interpolation=cv2.INTER_CUBIC)


def _refine_color_cells(bgr, quads):
    """ベタ色塗りセル内で偏心・分裂した単文字枠をインク中心へ再センタリング＆重複統合する。"""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or not len(quads):
        return quads, np.zeros(len(quads), bool)
    sizes = np.ptp(quads, axis=1)
    candidates = np.flatnonzero((sizes.min(1) >= 10) & (sizes.max(1) <= 96) & (sizes.max(1) <= 3 * sizes.min(1)))
    result = quads.copy()
    seen = set()
    refined = np.zeros(len(quads), bool)
    keep = np.ones(len(quads), bool)
    for i in candidates:
        q = quads[i]
        if abs(float(q[1, 1] - q[0, 1])) > 2.0:
            continue
        x, y = np.rint(q.mean(0)).astype(int)
        r = int(sizes[i, 0] * 0.48)
        if x < r or x + r >= bgr.shape[1] or not (0 <= y < bgr.shape[0]):
            continue
        bg = bgr[y, x - r].astype(int)
        if bg.min() < 170 or np.ptp(bg) < 22 or np.max(np.abs(bgr[y, x + r].astype(int) - bg)) > 8:
            continue
        start, end = max(0, y - 3 * r), min(bgr.shape[0], y + 3 * r + 1)
        margins = bgr[start:end, [x - r, x + r]].astype(int)
        edges = np.flatnonzero(np.abs(margins - bg).max(axis=(1, 2)) > 8) + start
        split = int(np.searchsorted(edges, y))
        if not (0 < split < len(edges)):
            continue
        top, bottom = int(edges[split - 1]) + 1, int(edges[split])
        patch = bgr[top:bottom, x - r : x + r + 1]
        if not (1.2 * r <= len(patch) <= 4 * r):
            continue
        ink = cv2.inRange(patch, (0, 0, 0), tuple(map(int, bg - 38)))
        u, v, w, h = cv2.boundingRect(ink)
        if not (
            0.70 * h <= w <= 1.35 * h
            and 0.28 * len(patch) <= h <= 0.72 * len(patch)
            and abs(u + w / 2.0 - r) <= 0.25 * w
            and abs(v + h / 2.0 - len(patch) / 2.0) <= 0.25 * h
        ):
            continue
        x0, y0 = x - r + u, top + v
        key = (x0, y0, w, h)
        if key in seen:
            keep[i] = False
            continue
        seen.add(key)
        refined[i] = True
        l, t, right, b = x0 - 0.45 * h, y0 - 0.18 * h, x0 + w + 0.45 * h, y0 + 1.18 * h
        result[i] = [[l, t], [right, t], [right, b], [l, b]]
    return result[keep], refined[keep]


def _has_ascii_neighbor(text, i0, punct="-_"):
    """文字 i0 の左右いずれかが ASCII 英数字または指定区切り記号に隣接しているか返す。"""
    adj_l = i0 > 0 and text[i0 - 1].isascii() and (text[i0 - 1].isalnum() or text[i0 - 1] in punct)
    adj_r = i0 + 1 < len(text) and text[i0 + 1].isascii() and (text[i0 + 1].isalnum() or text[i0 + 1] in punct)
    return adj_l or adj_r


def resolve_icon_line(text, raw_item, crop_img, icon_prob, is_hand=False, chk=None):
    """行内の未学習アイコン・不明字形を '■' に変換し、アイコン単独枠を icon_only として分離する。
    Returns: (kind 'line'|'icon_only', final_text, has_unknown, unknown_spans, peak_p_icon)"""
    text = text or ""
    if (
        text
        and icon_prob is not None
        and len(icon_prob) > 0
        and raw_item is not None
        and len(raw_item) >= 2
        and raw_item[0] is not None
        and raw_item[1] is not None
        and len(raw_item[0]) == len(raw_item[1]) > 0
        and float(np.min(raw_item[1])) < 0.20
    ):
        probs_w = _decoded_char_probs(raw_item, len(text))
        if probs_w is not None and (
            (len(probs_w) == 1 and probs_w[0] < 0.10)
            or (probs_w[0] >= 0.80 and probs_w[-1] >= 0.80 and all(p < 0.20 or p >= 0.80 for p in probs_w))
        ):
            text = "".join("□" if p < 0.20 and not ch.isspace() else ch for ch, p in zip(text, probs_w))
    t_strip = text.strip()

    used_phase_shift = False
    raw_spans = _extract_icon_spans(crop_img, icon_prob, 0)
    if (not is_hand) and (not raw_spans) and chk is not None and icon_prob is not None and len(icon_prob) > 0 and crop_img is not None and crop_img.size > 0 and crop_img.shape[0] == 32:
        mx0 = float(np.max(icon_prob))
        if 0.42 <= mx0 < 0.80:
            for sh in (2, 3, 1):
                c_pad = np.pad(crop_img, ((0, 0), (sh, 0)), mode="constant", constant_values=255)
                ip2 = chk.icon_prob_single(c_pad)
                cand = [(a, b, pk, mn) for a, b, pk, mn in _extract_icon_spans(crop_img, ip2, sh) if (b - a) >= 16 and pk >= 0.88 and mn >= 0.75]
                if cand:
                    raw_spans = cand
                    used_phase_shift = True
                    break
    if not raw_spans and "□" not in text:
        return "line", text, False, [], 0.0

    W = int(crop_img.shape[1]) if (crop_img is not None and crop_img.size > 0) else 1
    cxs = []
    cprobs = []
    if text:
        chars_t = []
        n_raw = 0
        if raw_item is not None and len(raw_item) >= 2 and raw_item[0] is not None and raw_item[1] is not None:
            row = raw_item[0]
            rprs = raw_item[1]
            n_raw = len(row)
            t = 0
            while t < n_raw:
                cid = int(row[t])
                if cid > 0:
                    t0 = t
                    pm = float(rprs[t])
                    t += 1
                    while t < n_raw and int(row[t]) == cid:
                        if float(rprs[t]) > pm:
                            pm = float(rprs[t])
                        t += 1
                    chars_t.append((t0, t, pm))
                else:
                    t += 1
        if n_raw > 0 and len(chars_t) == len(text):
            scale = float(W) / float(max(n_raw, 1))
            cxs = [0.5 * float(a + b) * scale for a, b, _ in chars_t]
            cprobs = [pm for _, _, pm in chars_t]
        elif n_raw > 0 and len(chars_t) > 0:
            scale = float(W) / float(max(n_raw, 1))
            tc = [(0.5 * float(a + b) * scale, pm) for a, b, pm in chars_t]
            cxs = [(i + 0.5) * float(W) / float(len(text)) for i in range(len(text))]
            cprobs = [min(tc, key=lambda item: abs(item[0] - cx))[1] for cx in cxs]
        else:
            cxs = [(i + 0.5) * float(W) / float(len(text)) for i in range(len(text))]
            cprobs = [0.0] * len(text)

    non_ws_cnt = sum(1 for ch in text if (not ch.isspace()) and ch != "□")
    ov_pad = 10.0 if (non_ws_cnt == 1 and W <= 68) else 3.0
    real_cxs = [cxs[i] for i, ch in enumerate(text) if (not ch.isspace()) and ch != "□"]
    if len(real_cxs) >= 2:
        diffs = [real_cxs[i + 1] - real_cxs[i] for i in range(len(real_cxs) - 1) if real_cxs[i + 1] > real_cxs[i]]
        med_cw = float(np.median(diffs)) if diffs else (float(W) / float(max(len(text), 1)))
    else:
        med_cw = float(W) / float(max(len(text), 1))

    spans = []
    for px0, px1, pk, mn in raw_spans:
        # 長い手書き行(len >= 3)は高閾値(pk >= 0.97, mn >= 0.90)で保護しつつ、短い手書き判定アイコン誤認や明白なアイコン列を通す
        if is_hand and len(t_strip) >= 3 and (pk < 0.97 or mn < 0.90):
            continue
        w_sp = px1 - px0
        ov_idx = [
            i for i, (ch, cx) in enumerate(zip(text, cxs))
            if (not ch.isspace()) and ch != "□" and (px0 - ov_pad <= cx <= px1 + ov_pad)
        ]
        if used_phase_shift:
            if len(ov_idx) != 1 or text[ov_idx[0]].isascii():
                continue
            other_cp = [cprobs[i] for i, ch in enumerate(text) if i not in ov_idx and (not ch.isspace()) and ch != "□"]
            if (not other_cp) or (sum(other_cp) / float(len(other_cp)) < 0.82) or cprobs[ov_idx[0]] >= 0.70:
                continue
        if not ov_idx:
            if w_sp >= 16 and pk >= 0.88:
                spans.append((px0, px1, pk))
            continue
        # 既に読めている文字を '■' で置換するには強いアイコン根拠(peak >= 0.88)を必須とする
        if pk < 0.88:
            continue
        if len(ov_idx) >= 2 and float(w_sp) < 12.0 * float(len(ov_idx)):
            continue
        all_ok = True
        for i0 in ov_idx:
            ch0 = text[i0]
            if ch0.isascii() and (ch0.isalnum() or ch0 in "+-.,") and ch0 not in ("0", "O"):
                if (
                    len(ov_idx) == 1
                    and (non_ws_cnt >= 2 or not ch0.isdigit())
                    and (not _has_ascii_neighbor(text, i0, "-_.,"))
                    and cprobs[i0] < 0.50
                    and w_sp >= 16
                    and pk >= 0.96
                    and mn >= 0.90
                ):
                    continue
                all_ok = False
                break
            has_num_prefix = (i0 > 0) and ((i0 - 1) not in ov_idx) and (
                (text[i0 - 1].isascii() and text[i0 - 1].isdigit())
                or text[i0 - 1] in "０１２３４５６７８９一二三四五六七八九十百千万第全各数何"
            )
            if has_num_prefix and cprobs[i0] >= 0.55 and pk < 0.94:
                all_ok = False
                break
            if ch0 in _ICON_SHAPE_ALIASES:
                if cprobs[i0] < 0.84:
                    continue
                if w_sp >= 16:
                    if ch0 in _ICON_ENCLOSED_KANJI and has_num_prefix:
                        all_ok = False
                        break
                    req_pk, req_mn = (0.94, 0.84) if ch0 in _ICON_ENCLOSED_KANJI else (0.92, 0.82)
                    if pk >= req_pk and mn >= req_mn:
                        if ch0 == "O" and _has_ascii_neighbor(text, i0, "-_"):
                            all_ok = False
                            break
                        continue
                all_ok = False
                break
            if ch0 == "0":
                if non_ws_cnt == 1 and cprobs[i0] < 0.78 and w_sp >= 16 and pk >= 0.88 and mn >= 0.78:
                    continue
                if cprobs[i0] < 0.84 and w_sp >= 16 and pk >= 0.92 and mn >= 0.82 and not _has_ascii_neighbor(text, i0, "-_"):
                    continue
                all_ok = False
                break
            # _ICON_SHAPE_ALIASES 以外の既学習文字: 低信頼(< 0.84)のみ置換し、高信頼単一非ASCII文字(恒/※/÷/高/中/低等)は極強アイコン根拠時のみ例外置換
            if cprobs[i0] < 0.84:
                continue
            if (
                len(ov_idx) == 1
                and w_sp >= 16
                and (not ch0.isascii())
                and (not has_num_prefix)
                and (float(w_sp) > 1.85 * med_cw)
                and pk >= 0.985
                and mn >= 0.93
            ):
                continue
            all_ok = False
            break
        if all_ok:
            spans.append((px0, px1, pk))

    if not spans and "□" not in text:
        return "line", text, False, [], 0.0

    if spans:
        uncovered_real = [
            (i, ch, cx) for i, (ch, cx) in enumerate(zip(text, cxs))
            if (not ch.isspace()) and ch != "□" and not any(px0 - ov_pad <= cx <= px1 + ov_pad for px0, px1, _ in spans)
        ]
        if not uncovered_real:
            span_cov = sum(px1 - px0 for px0, px1, _ in spans) / float(max(W, 1))
            max_pk = max(pk for _, _, pk in spans)
            is_rule_punct = bool(t_strip) and all(c in "-ー―─━_=~〜・." for c in t_strip)
            is_ascii_alnum_tok = bool(t_strip) and all(c.isascii() and (c.isalnum() or c in "+-.,") for c in t_strip) and t_strip not in ("0", "O")
            if is_ascii_alnum_tok and len(t_strip) == 1 and max_pk >= 0.96:
                non_ws_cp = [cprobs[i] for i, ch in enumerate(text) if (not ch.isspace()) and ch != "□"]
                if non_ws_cp and max(non_ws_cp) < 0.50:
                    is_ascii_alnum_tok = False
            req_pk_only = 0.88 if is_hand else 0.84
            req_cov_only = 0.38 if is_hand else 0.32
            if (not (is_hand and len(t_strip) >= 3)) and max_pk >= req_pk_only and span_cov >= req_cov_only and (not is_rule_punct) and (not is_ascii_alnum_tok):
                return "icon_only", "", False, [], max_pk
            if "□" not in text:
                return "line", text, False, [], 0.0

    events = []
    for i, (ch, cx) in enumerate(zip(text, cxs)):
        if spans and any(px0 - ov_pad <= cx <= px1 + ov_pad for px0, px1, _ in spans):
            continue
        is_unk = (ch == "□")
        events.append((cx, float(i), "■" if is_unk else ch, is_unk))
    for si, (px0, px1, _) in enumerate(spans):
        events.append((0.5 * float(px0 + px1), 1e6 + float(si), "■", True))
    events.sort(key=lambda e: (e[0], 0 if not e[3] else 1, e[1]))

    collapsed = []
    for _, _, ch_s, is_unk in events:
        if is_unk and collapsed and collapsed[-1][1]:
            continue
        collapsed.append((ch_s, is_unk))

    final_text = "".join(c for c, _ in collapsed)
    unk_spans = [[idx, idx + 1] for idx, (_, is_unk) in enumerate(collapsed) if is_unk]
    return "line", final_text, bool(unk_spans), unk_spans, 0.0


def _filter_seal_overlap_items(items, seals):
    """確実印影(sure=True)の内部に包含されるアイコン誤検知を除外する。"""
    if not items or not seals:
        return items
    sure_boxes = [s["box"] for s in seals if s.get("sure") and len(s.get("box", ())) == 4]
    if not sure_boxes:
        return items
    kept = []
    for o in items:
        xs = [p[0] for p in o["box"]]; ys = [p[1] for p in o["box"]]
        lx0, ly0, lx1, ly1 = min(xs), min(ys), max(xs), max(ys)
        la = max(1.0, (lx1 - lx0) * (ly1 - ly0))
        in_seal = False
        for sx0, sy0, sx1, sy1 in sure_boxes:
            sa = max(1.0, (sx1 - sx0) * (sy1 - sy0))
            iw = max(0.0, min(lx1, sx1) - max(lx0, sx0))
            ih = max(0.0, min(ly1, sy1) - max(ly0, sy0))
            inter = iw * ih
            if (inter / la >= 0.80) or (inter / sa >= 0.65):
                in_seal = True
                break
        if not in_seal:
            kept.append(o)
    return kept


def find_residual(g, boxes, max_cand=48, max_side=1400):
    """g: 白黒のページ、boxes: 検出済みの行の四角形 [N, 4, 2] → 抽出漏れの候補の四角形 [M, 4, 2]。"""
    h0, w0 = g.shape; s = min(1.0, max_side / max(h0, w0)) if max_side else 1.0
    if s < 0.92:
        g = cv2.resize(g, (max(16, int(round(w0 * s))), max(16, int(round(h0 * s)))), interpolation=cv2.INTER_AREA)
        boxes = boxes * np.float32(s) if len(boxes) else boxes
    else:
        s = 1.0
    if int(g.max()) - int(g.min()) < 26:
        return np.zeros((0, 4, 2), np.float32)
    h, w = g.shape; ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 18); bh = np.linalg.norm(boxes[:, 3] - boxes[:, 0], axis=1) if len(boxes) else np.array([24.0]); th = float(np.clip(np.median(np.minimum(bh, np.linalg.norm(boxes[:, 1] - boxes[:, 0], axis=1)) if len(boxes) else bh), 12, 60))
    # O(1)/pixel 積分フィルタで長尺 1xL / Lx1 二値オープニング(罫線除去)を高速実行
    L = int(max(41, int(round(2.5 * th)))) | 1
    ink01 = (ink > 0).astype(np.uint8)
    er_h = (cv2.boxFilter(ink01, cv2.CV_16U, (L, 1), normalize=False, borderType=cv2.BORDER_CONSTANT) == L).astype(np.uint8)
    op_h = cv2.boxFilter(er_h, cv2.CV_16U, (L, 1), normalize=False, borderType=cv2.BORDER_CONSTANT) > 0
    er_v = (cv2.boxFilter(ink01, cv2.CV_16U, (1, L), normalize=False, borderType=cv2.BORDER_CONSTANT) == L).astype(np.uint8)
    op_v = cv2.boxFilter(er_v, cv2.CV_16U, (1, L), normalize=False, borderType=cv2.BORDER_CONSTANT) > 0
    lines = (op_h | op_v).astype(np.uint8)
    if lines.any():
        ink[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 0
    if len(boxes):
        m = np.zeros((h, w), np.uint8); c = boxes.mean(1, keepdims=True); cv2.fillPoly(m, [np.round(c + (q - c) * 1.12).astype(np.int32) for q, c in zip(boxes, c)], 1); ink[m > 0] = 0
    rx0, ry0, rbw, rbh = cv2.boundingRect(ink)
    if rbw < 5 or rbh < 5:
        return np.zeros((0, 4, 2), np.float32)
    rx1 = min(w, rx0 + rbw + 2); ry1 = min(h, ry0 + rbh + 2)
    rx0 = max(0, rx0 - 2); ry0 = max(0, ry0 - 2)
    ink_roi = np.ascontiguousarray(ink[ry0:ry1, rx0:rx1])
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink_roi, connectivity=8)
    if n > 1:
        lut = np.where(st[:, 4] >= 5, np.uint8(255), np.uint8(0)); lut[0] = 0
        ink_roi = lut[lab]
    if float(ink_roi.sum()) / (255.0 * float(h * w)) > 0.02:
        return np.zeros((0, 4, 2), np.float32)
    grp = cv2.dilate(ink_roi, np.ones((3, max(3, int(0.9 * th))), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8); out = []
    min_npx = max(14, min(26, int(0.045 * th * th)))
    for k in range(1, n):
        x, y, bw, bh_, _ = st[k]; sub = ink_roi[y:y + bh_, x:x + bw] > 0; npx = int(sub.sum())
        if npx < min_npx or bh_ > 2.2 * th or bw < 4 or bw > 30 * th: continue
        ys, xs = np.nonzero(sub); x0, x1, y0, y1 = rx0 + x + xs.min(), rx0 + x + xs.max() + 1, ry0 + y + ys.min(), ry0 + y + ys.max() + 1
        if (x1 - x0) < 5 or (y1 - y0) < 5: continue
        hh = max(y1 - y0, 0.7 * th); cy = (y0 + y1) / 2; px = 0.25 * hh
        out.append((npx, [[x0 - px, cy - hh * 0.6], [x1 + px, cy - hh * 0.6], [x1 + px, cy + hh * 0.6], [x0 - px, cy + hh * 0.6]]))
    out.sort(key=lambda item: -item[0])
    res = np.array([q for _, q in out[:max_cand]], np.float32).reshape(-1, 4, 2)
    return res * np.float32(1.0 / s) if (s != 1.0 and len(res)) else res


def _crop_has_real_contrast(g, q, min_contrast=26.0):
    """方眼紙や薄い地紋ノイズから生じる極低コントラスト幻覚枠を除外する(256階調ヒストグラムでO(N)算出)。"""
    H, W = g.shape[:2]
    xs = (q[0][0], q[1][0], q[2][0], q[3][0])
    ys = (q[0][1], q[1][1], q[2][1], q[3][1])
    x0 = max(0, int(math.floor(float(min(xs)))))
    y0 = max(0, int(math.floor(float(min(ys)))))
    x1 = min(W, int(math.ceil(float(max(xs)))))
    y1 = min(H, int(math.ceil(float(max(ys)))))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    sub = g[y0:y1, x0:x1]
    if int(sub.max()) - int(sub.min()) < min_contrast:
        return False
    hist = cv2.calcHist([sub], [0], None, [256], [0, 256]).ravel()
    csum = np.cumsum(hist)
    n = float(csum[-1])
    p04 = int(np.searchsorted(csum, 0.04 * n))
    p96 = int(np.searchsorted(csum, 0.96 * n))
    return float(p96 - p04) >= min_contrast


def _has_uncovered_giant_ink(g, Q):
    """1/8 縮小サムネイル上で既存検出枠 Q に覆われていない特大見出し塊(原寸高さ >= 42px, 幅 >= 56px)の有無を 0.2ms で事前判定する。"""
    H, W = g.shape[:2]
    fs = min(0.125, 256.0 / max(H, W))
    sw, sh = max(16, int(round(W * fs))), max(16, int(round(H * fs)))
    gs = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
    bg_p = float(np.percentile(gs, 80))
    dark = (gs < max(30.0, bg_p - 30.0)).astype(np.uint8) * 255
    if not dark.any():
        return False
    if len(Q):
        polys = [np.round(q * np.float32(fs)).astype(np.int32) for q in Q]
        cv2.fillPoly(dark, polys, 0)
    min_h = max(5, int(math.floor(42.0 * fs)))
    min_w = max(6, int(math.floor(56.0 * fs)))
    if int((dark > 0).sum()) < min_h * 3:
        return False
    grp = cv2.dilate(dark, np.ones((2, max(3, int(round(18.0 * fs)))), np.uint8))
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    if n_cc <= 1:
        return False
    return bool(((st[1:, cv2.CC_STAT_HEIGHT] >= min_h) & (st[1:, cv2.CC_STAT_WIDTH] >= min_w)).any())


def _detect_giant_and_spaced_headings(det, g, Q):
    """特大見出し(72〜110pt)の粗スケール補完および、字間が大きく空いた単文字分裂見出し枠の同一ベースライン統合を行う。"""
    H, W = g.shape[:2]
    # 1. 特大見出し救済: 未検出の大面積インク塊が存在するページのみ粗スケール(limit=416)検出を実行。
    # 既存の標準スケール検出枠 Q は認識前に削除せず保持し(シワ・印影・罫線を巻き込んだ粗枠による正常行消失を防止)、親子重複は main 認識後の確信度比較で統合する。
    if max(H, W) >= 1100 and _has_uncovered_giant_ink(g, Q):
        Qc = det(g, up=1.0, limit=416)
        if len(Qc):
            bc = np.stack([Qc[:, :, 0].min(1), Qc[:, :, 1].min(1), Qc[:, :, 0].max(1), Qc[:, :, 1].max(1)], 1)
            wc = bc[:, 2] - bc[:, 0]; hc = bc[:, 3] - bc[:, 1]
            giant_idx = np.where((hc >= 60.0) & (wc >= 1.6 * hc))[0]
            if len(giant_idx):
                if len(Q) == 0:
                    Q = Qc[giant_idx]
                else:
                    b0 = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
                    w0_b = np.maximum(1.0, b0[:, 2] - b0[:, 0])
                    h0 = np.maximum(1.0, b0[:, 3] - b0[:, 1])
                    a0 = np.maximum(1.0, w0_b * h0)
                    add_g = []
                    for gi in giant_idx:
                        gx0, gy0, gx1, gy1 = bc[int(gi)]
                        gh = max(1.0, float(gy1 - gy0))
                        ga = max(1.0, float((gx1 - gx0) * gh))
                        iw = np.maximum(0.0, np.minimum(gx1, b0[:, 2]) - np.maximum(gx0, b0[:, 0]))
                        ih = np.maximum(0.0, np.minimum(gy1, b0[:, 3]) - np.maximum(gy0, b0[:, 1]))
                        inter = iw * ih
                        cov = float(inter.sum()) / ga
                        # 既に内部に通常の横書き行枠(高さ>=18px, 横長)が綺麗に検出されている粗枠(印影や枠線を巻き込んだだけの肥大枠)は追加しない
                        wraps_normal_line = bool(((inter / a0 >= 0.65) & (h0 >= 18.0) & (h0 >= 0.34 * gh) & (w0_b >= 1.7 * h0)).any())
                        if cov < 0.40 and (gh >= 76.0 or not wraps_normal_line):
                            add_g.append(Qc[int(gi)])
                    if add_g:
                        Q = np.concatenate([Q, np.stack(add_g, 0)], 0).astype(np.float32)

    # 2. 字間が大きく空いた表題(「監  査  報  告  書」等)で1文字ずつ分裂した正方形状ボックスを同一ベースラインで結合
    if len(Q) >= 3:
        B = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
        bw = B[:, 2] - B[:, 0]; bh = B[:, 3] - B[:, 1]
        is_char = (bh >= 22.0) & (bw <= 1.65 * bh) & (bh <= 1.65 * bw)
        if int(is_char.sum()) >= 3:
            c_idxs = np.where(is_char)[0].tolist()
            c_idxs.sort(key=lambda i: float(B[i, 0]))
            used = set()
            keep_m = np.ones(len(Q), bool)
            merged_q = []
            for idx_p, i in enumerate(c_idxs):
                if i in used:
                    continue
                grp = [i]
                gx0, gy0, gx1, gy1 = [float(v) for v in B[i]]
                gh = gy1 - gy0
                for j in c_idxs[idx_p + 1:]:
                    if j in used:
                        continue
                    jx0, jy0, jx1, jy1 = [float(v) for v in B[j]]
                    jh = jy1 - jy0
                    if abs(0.5 * (gy0 + gy1) - 0.5 * (jy0 + jy1)) > 0.28 * min(gh, jh):
                        continue
                    if max(gh, jh) > 1.35 * min(gh, jh):
                        continue
                    gap = jx0 - gx1
                    if gap < -0.3 * gh or gap > 2.6 * gh:
                        continue
                    # 間に縦罫線があれば表セルなので結合しない
                    sx0 = max(0, int(math.floor(min(gx1, jx0))))
                    sx1 = min(W, int(math.ceil(max(gx1, jx0))))
                    sy0 = max(0, int(math.floor(min(gy0, jy0))))
                    sy1 = min(H, int(math.ceil(max(gy1, jy1))))
                    if sx1 > sx0 and sy1 - sy0 >= 10:
                        st_sub = g[sy0:sy1, sx0:sx1]
                        bg_s = float(np.percentile(st_sub, 85))
                        if float(((st_sub < bg_s - 28.0).mean(0)).max()) >= 0.72:
                            continue
                    grp.append(j)
                    gx0, gy0 = min(gx0, jx0), min(gy0, jy0)
                    gx1, gy1 = max(gx1, jx1), max(gy1, jy1)
                if len(grp) >= 3:
                    used.update(grp)
                    for gi in grp:
                        keep_m[gi] = False
                    merged_q.append(np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]], np.float32))
            if merged_q:
                Q = np.concatenate([Q[keep_m], np.stack(merged_q, 0)], 0).astype(np.float32)
    return Q


def _filter_dup_rec(det_lines, rec_lines, cov_th=0.68, min_det_conf=0.65):
    if not det_lines or not rec_lines:
        return rec_lines
    db = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]),
                    max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in det_lines], np.float32)
    dc = np.array([float(o.get("conf", 0.0)) for o in det_lines], np.float32)
    valid = dc >= min_det_conf
    if not valid.any():
        return rec_lines
    db = db[valid]
    dtx = ["".join(str(o.get("text") or "").split()) for o, v in zip(det_lines, valid) if v]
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
        rcy = 0.5 * (ry0 + ry1)
        rt = "".join(str(r.get("text") or "").split())
        if rt and any(
            float(iw[k]) >= 0.6 * rw
            and float(ih[k]) >= 0.6 * float(db[k, 3] - db[k, 1])
            and abs(rcy - 0.5 * float(db[k, 1] + db[k, 3])) <= 0.42 * max(rh, float(db[k, 3] - db[k, 1]))
            and rt in dtx[k]
            for k in ov
        ):
            continue
        gx = np.linspace(rx0, rx1, 21)[:-1] + rw / 40.0
        gy = np.linspace(ry0, ry1, 11)[:-1] + rh / 20.0
        GX, GY = np.meshgrid(gx, gy)
        cov = np.zeros(GX.shape, bool)
        xcov = np.zeros(gx.shape, bool)
        band_y0, band_y1 = ry1, ry0
        for k in ov:
            dx0, dy0, dx1, dy1 = float(db[k, 0]), float(db[k, 1]), float(db[k, 2]), float(db[k, 3])
            cov |= (GX >= dx0) & (GX <= dx1) & (GY >= dy0) & (GY <= dy1)
            dh = dy1 - dy0
            dcy = 0.5 * (dy0 + dy1)
            if dh > 1e-3 and float(ih[k]) >= 0.75 * min(rh, dh) and abs(rcy - dcy) <= 0.35 * max(rh, dh):
                xcov |= (gx >= dx0) & (gx <= dx1)
                band_y0 = min(band_y0, max(ry0, dy0))
                band_y1 = max(band_y1, min(ry1, dy1))
        if float(cov.mean()) >= cov_th or (band_y1 > band_y0 and (band_y1 - band_y0) >= 0.35 * rh and float(xcov.mean()) >= cov_th):
            continue
        kept.append(r)
    return kept


def _is_same_or_sub_text(tx_a, tx_b, cov_min):
    if not tx_a or not tx_b:
        return False
    if tx_a == tx_b:
        return cov_min >= 0.54
    short, long_ = (tx_a, tx_b) if len(tx_a) <= len(tx_b) else (tx_b, tx_a)
    if short not in long_:
        return False
    return cov_min >= (0.74 if len(short) == 1 else 0.58)


def _dedup_after_main(Q, keep, P, rd0, cf0, vert, bad):
    """main 読み取り直後に確信度順で同一行重複枠・肥大化低確信ノイズ枠を抑制し、後段(second/code/rescore/glyph)の無駄な推論を省く。"""
    n = len(keep)
    dup = np.zeros(n, bool)
    if n < 2:
        return dup
    quads = [Q[keep[i]] for i in range(n)]
    bboxes = [
        (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        for q in quads
    ]
    norm_txts = [_wn(str(rd0[i] or "")) for i in range(n)]
    confs = [float(cf0[i]) for i in range(n)]
    scores = [
        confs[i] + 0.08 * float(1.0 - P[i, 2]) + 0.003 * min(len(norm_txts[i]), 24)
        for i in range(n)
    ]
    order_idx = sorted((i for i in range(n) if not bad[i]), key=lambda i: (-scores[i], i))
    kept = []
    for i in order_idx:
        ti = bool(vert[i])
        bx0, by0, bx1, by1 = bboxes[i]
        tx_i = norm_txts[i]
        cf_i = confs[i]
        is_dup = False
        for idx_pos, k in enumerate(kept):
            if bool(vert[k]) != ti:
                continue
            kx0, ky0, kx1, ky1 = bboxes[k]
            if bx1 <= kx0 or kx1 <= bx0 or by1 <= ky0 or ky1 <= by0:
                continue
            m = quad_overlap_metrics(quads[i], quads[k], tall=ti)
            if m is None:
                continue
            iw, ih, inter, ai, ak, thi, thk, d_center = m
            cf_k = confs[k]
            # 1. 高確信枠の内部の小断片ゴースト、または高確信枠を包み込む肥大化低確信シワ/罫線枠(<0.62)を除去
            if cf_i < 0.58 and cf_k >= cf_i + 0.18 and (inter / ai) >= 0.72:
                is_dup = True
                break
            if cf_i < 0.62 and cf_k >= 0.82 and (inter / ak) >= 0.78 and thi <= 2.6 * thk and ai <= 4.5 * ak:
                is_dup = True
                break
            if thk >= 52.0 and cf_k >= 0.88 and len(norm_txts[k]) >= 3 and thi <= 0.68 * thk and cf_i < 0.86:
                pad_g = 0.18 * thk
                iw_g = min(bx1, kx1 + 6.0) - max(bx0, kx0 - 6.0)
                ih_g = min(by1, ky1 + pad_g) - max(by0, ky0 - pad_g)
                if iw_g > 0.0 and ih_g > 0.0 and (iw_g * ih_g) / ai >= 0.60:
                    is_dup = True
                    break
            if max(thi, thk) > 1.80 * min(thi, thk):
                continue
            cross_ov = iw if ti else ih
            if cross_ov < 0.56 * min(thi, thk) or d_center > 0.38 * max(thi, thk):
                continue
            iou = inter / max(1.0, ai + ak - inter)
            cov_min = inter / min(ai, ak)
            tx_k = norm_txts[k]
            same_or_sub = _is_same_or_sub_text(tx_i, tx_k, cov_min)
            sim_ik = _sim(tx_i, tx_k) if (tx_i and tx_k) else 0.0
            # 両方とも高確信で全く異なる文字列(日付印の上下段や隣接セルの枠パディング接触)は IoU>=0.82 でない限り両方残す
            if cf_i >= 0.78 and cf_k >= 0.78 and tx_i and tx_k and not same_or_sub and sim_ik < 0.48 and iou < 0.82:
                continue
            fuzzy_same = bool(len(tx_i) >= 4 and len(tx_k) >= 4 and cov_min >= 0.48 and sim_ik >= 0.55)
            if iou >= 0.70 or (ai <= 1.35 * ak and (same_or_sub or fuzzy_same or iou >= 0.58 or cov_min >= 0.78)):
                if tx_i and tx_k and len(tx_i) > len(tx_k) and (tx_k in tx_i) and ai > 1.15 * ak and cf_i >= max(0.70, cf_k - 0.10):
                    dup[k] = True
                    kept[idx_pos] = i
                else:
                    is_dup = True
                break
        if is_dup:
            dup[i] = True
        else:
            kept.append(i)
    return dup


def _dedup_output_lines(lines):
    """最終出力直前で det/rec 横断の重複枠・同一行内の低確信部分重複ゴースト枠・横書き行と交差する誤検出縦枠を一括除去する。"""
    n = len(lines)
    if n < 2:
        return lines
    quads = [np.asarray(o["box"], np.float32) for o in lines]
    bboxes = [
        (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        for q in quads
    ]
    areas_bb = [max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b in bboxes]
    talls = [bool(o.get("vert", False) or is_tall(q)) for o, q in zip(lines, quads)]
    confs = [float(o.get("conf", 0.0)) for o in lines]
    norm_txts = [_wn(str(o.get("text") or "")) for o in lines]

    drop = [False] * n
    # 1. 横書き行と交差する孤立縦枠の棄却(表の縦列誤結合や罫線沿いの縦幻覚枠が横書きセルと二重出力されるのを防ぐ)
    horiz_ids = [i for i in range(n) if not talls[i]]
    if len(horiz_ids) >= 2:
        for i in range(n):
            if not talls[i]:
                continue
            vx0, vy0, vx1, vy1 = bboxes[i]
            va = areas_bb[i]
            ov_sum = 0.0
            hit_strong_h = False
            for h in horiz_ids:
                hx0, hy0, hx1, hy1 = bboxes[h]
                iw = min(vx1, hx1) - max(vx0, hx0)
                if iw <= 0.0:
                    continue
                ih = min(vy1, hy1) - max(vy0, hy0)
                if ih <= 0.0:
                    continue
                inter = iw * ih
                if confs[h] >= confs[i] - 0.08:
                    ov_sum += inter
                if inter / min(va, areas_bb[h]) >= 0.48 and confs[h] >= confs[i] - 0.05:
                    hit_strong_h = True
                    break
            ov_th = 0.60 if confs[i] >= 0.86 else 0.40
            if (hit_strong_h and confs[i] < 0.88) or (ov_sum / va) >= ov_th:
                drop[i] = True

    # 2. 同一向き・同一行帯での重複枠除去(傾斜スキャンでも上下隣接行を誤結合しない局所中点補間メトリクスを使用)
    scores = [
        confs[i] + (0.04 if lines[i].get("src") == "det" else 0.0) + 0.004 * min(len(norm_txts[i]), 24)
        for i in range(n)
    ]
    order_idx = sorted((i for i in range(n) if not drop[i]), key=lambda i: (-scores[i], i))
    kept = []
    for i in order_idx:
        ti = talls[i]
        bx0, by0, bx1, by1 = bboxes[i]
        tx_i = norm_txts[i]
        cf_i = confs[i]
        is_dup = False
        for idx_pos, k in enumerate(kept):
            if talls[k] != ti:
                continue
            kx0, ky0, kx1, ky1 = bboxes[k]
            if bx1 <= kx0 or kx1 <= bx0 or by1 <= ky0 or ky1 <= by0:
                continue
            m = quad_overlap_metrics(quads[i], quads[k], tall=ti)
            if m is None:
                continue
            iw, ih, inter, ai, ak, thi, thk, d_center = m
            cov_min = inter / min(ai, ak)
            cf_k = confs[k]
            # 高確信枠の内部に包含される低確信ゴースト断片、高確信枠を包み込む肥大化低確信枠、および特大見出しの上下端スライスを除去
            if cf_i < 0.58 and cf_k >= cf_i + 0.15 and (inter / ai) >= 0.72:
                is_dup = True
                break
            if cf_i < 0.62 and cf_k >= 0.82 and (inter / ak) >= 0.78 and thi <= 2.6 * thk and ai <= 4.5 * ak:
                is_dup = True
                break
            if thk >= 52.0 and cf_k >= 0.88 and len(norm_txts[k]) >= 3 and thi <= 0.68 * thk and (cf_i < 0.86 or lines[i].get("src") == "rec"):
                pad_g = 0.18 * thk
                iw_g = min(bx1, kx1 + 6.0) - max(bx0, kx0 - 6.0)
                ih_g = min(by1, ky1 + pad_g) - max(by0, ky0 - pad_g)
                if iw_g > 0.0 and ih_g > 0.0 and (iw_g * ih_g) / ai >= 0.60:
                    is_dup = True
                    break
            if max(thi, thk) > 1.80 * min(thi, thk):
                continue
            cross_ov = iw if ti else ih
            if cross_ov < 0.54 * min(thi, thk) or d_center > 0.40 * max(thi, thk):
                continue
            iou = inter / max(1.0, ai + ak - inter)
            tx_k = norm_txts[k]
            same_or_sub = _is_same_or_sub_text(tx_i, tx_k, cov_min)
            sim_ik = _sim(tx_i, tx_k) if (tx_i and tx_k) else 0.0
            if cf_i >= 0.78 and cf_k >= 0.78 and tx_i and tx_k and not same_or_sub and sim_ik < 0.48 and iou < 0.82:
                continue
            fuzzy_same = bool(len(tx_i) >= 4 and len(tx_k) >= 4 and cov_min >= 0.48 and sim_ik >= 0.55)
            if same_or_sub or fuzzy_same or iou >= 0.55 or cov_min >= 0.76:
                # 部分枠(k)が先に採択されていたが、後続の全体枠(i)が文字列を完全包含し十分な確信度を持つ場合は全体枠へ置換
                if tx_i and tx_k and len(tx_i) > len(tx_k) and (tx_k in tx_i) and ai > 1.15 * ak and cf_i >= max(0.68, cf_k - 0.12):
                    kept[idx_pos] = i
                is_dup = True
                break
        if not is_dup:
            kept.append(i)
    kept_set = set(kept)
    return [lines[i] for i in range(n) if i in kept_set]


def _filter_seal_noise_lines(lines, seals):
    """確実印影(sure=True)の内部にすっぽり包含される1〜2文字の低信頼印影輪郭ノイズ断片を除外する。"""
    if not lines or not seals:
        return lines
    sure_boxes = [s["box"] for s in seals if s.get("sure") and len(s.get("box", ())) == 4]
    if not sure_boxes:
        return lines
    kept = []
    for o in lines:
        txt = o.get("text", "").strip()
        if len(txt) <= 2 and float(o.get("conf", 1.0)) < 0.86:
            xs = [p[0] for p in o["box"]]; ys = [p[1] for p in o["box"]]
            lx0, ly0, lx1, ly1 = min(xs), min(ys), max(xs), max(ys)
            la = max(1.0, (lx1 - lx0) * (ly1 - ly0))
            in_seal = False
            for sx0, sy0, sx1, sy1 in sure_boxes:
                iw = max(0.0, min(lx1, sx1) - max(lx0, sx0))
                ih = max(0.0, min(ly1, sy1) - max(ly0, sy0))
                if (iw * ih) / la >= 0.85:
                    in_seal = True; break
            if in_seal:
                continue
        kept.append(o)
    return kept


_DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-"); _DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})


def _wn(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", s).translate(_DASH).replace("\\", "¥") if not c.isspace()).upper()


def _ratio(a, b):
    if not a and not b: return 1.0
    if a == b: return 1.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b): cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return 2.0 * prev[-1] / (len(a) + len(b))


try:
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
    MAXW = 640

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
        self.map = np.array([0] + [min(pos.get(c, unk2), max_i2) for c in chars2], np.int64)

    def score(self, cs, raw, raw2, t1, t2):
        p = np.zeros(len(cs), np.float32); o = np.argsort([c.shape[1] for c in cs], kind="stable"); inv255 = np.float32(1.0 / 255.0)
        for s in range(0, len(o), 64):
            ids = o[s:s + 64]; W = (min(max(cs[i].shape[1] for i in ids), self.MAXW) + 15) // 16 * 16; T = W // 2; B = len(ids); x = np.ones((B, 1, 32, W), np.float32); idx = np.zeros((B, T), np.int64); cf = np.zeros((B, T), np.float32); mk = np.zeros((B, T), np.float32); i2 = np.zeros((B, T), np.int64); c2 = np.zeros((B, T), np.float32); ex = np.zeros((B, 2), np.float32)
            for k, i in enumerate(ids):
                a = cs[i][:, :W]; np.multiply(a, inv255, out=x[k, 0, :, :a.shape[1]], casting="unsafe"); n = min(T, len(raw[i][0])); idx[k, :n] = self.map1[raw[i][0][:n]]; cf[k, :n] = np.round(raw[i][1][:n] * 255) / 255.0; mk[k, :n] = 1
                b = np.repeat(self.map[raw2[i][0]], 2)[:T]; i2[k, :len(b)] = b; c2[k, :len(b)] = np.round(np.repeat(raw2[i][1], 2)[:T] * 255) / 255.0; u, v = _wn(t1[i]), _wn(t2[i]); ex[k] = [float(u == v), _sim(u, v)]
            p[ids] = self.sess.run(None, {"image": x, "idx": idx, "conf": cf, "mask": mk, "idx2": i2, "conf2": c2, "ex": ex})[0]
        return p


QTH = {"scale": 1.2, "watch": 0.05, "hard": 0.12}


def page_quality(lines, th=None):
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
    th = {**QTH, **(th or {})}; P = [p for p in pages if p and p.get("chars")]; n = sum(p["chars"] for p in P)
    if not n: return {"pages": len(pages), "chars": 0, "level": "字なし"}
    q = {"pages": len(pages), "chars": n}
    for k in ("est_err", "disagree_chars", "check", "disagree", "low_conf", "reread", "recovered"): v = [(p[k], p["chars"]) for p in P if p.get(k) is not None]; q[k] = round(sum(a * b for a, b in v) / max(sum(b for _, b in v), 1), 4) if v else None
    q["n_hard"] = sum(p["level"] == "苦手" for p in P); q["n_watch"] = sum(p["level"] == "注意" for p in P); q["level"] = "苦手" if q["est_err"] >= th["hard"] else "注意" if q["est_err"] >= th["watch"] else "ふつう"; return q


_HOMOGLYPHS = frozenset("Oo0Il1|ー一カ力口ロタ夕")
_CODE_HOMO = frozenset("0Oo1Il|vyB8S5Z2G6")
_LOWER_HEX = frozenset("0123456789abcdef-")
_LABIAL_DIACRITICS = frozenset("バビブベボパピプペポばびぶべぼぱぴぷぺぽ")
_LABIAL_PAIRS = frozenset({
    ("バ", "パ"), ("パ", "バ"), ("ビ", "ピ"), ("ピ", "ビ"), ("ブ", "プ"), ("プ", "ブ"),
    ("ベ", "ペ"), ("ペ", "ベ"), ("ボ", "ポ"), ("ポ", "ボ"),
    ("ば", "ぱ"), ("ぱ", "ば"), ("び", "ぴ"), ("ぴ", "び"), ("ぶ", "ぷ"), ("ぷ", "ぶ"),
    ("べ", "ぺ"), ("ぺ", "べ"), ("ぼ", "ぽ"), ("ぽ", "ぼ"),
})


_SAFE_PUNCT_SEC = frozenset(":/()・,.- 、。，．「」『』【】（）［］・：；〜~")
_CIRCLED_PROTECT_SEC = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
_COMP_EXT_SEC = frozenset("㈱㈲㈳㈴㈵㈶㈹㈻㈼㈽㍾㍽㍼㍻㋿⑴⑵⑶⑷⑸⑹⑺⑻⑼⑽⑾⑿錢鐵“”《》〈〉『』〔〕±×÷§¶")


def _is_protected_num_sec(ch):
    return ch.isdigit() or ch in _CIRCLED_PROTECT_SEC


def _want_fp32_second(txt, mc, skip_th, cf=None, raw_main=None):
    """_arbitrate_fp32_second が採択し得る行のみ選択的に補完モデルへ送る(句読点のみの軽微な確信度低下では起動しない)。"""
    if not txt:
        return mc < skip_th
    if "□" in txt:
        return True
    # 金額・数値のみの行で mc>=0.55 & cf>=0.88 は数字保護条件により不採択のため即スキップ
    if cf is not None and cf >= 0.88 and mc >= 0.55 and all(c.isdigit() or c in "¥￥$,.-+/%() " for c in txt):
        return False
    # 高確信の純ASCIIコード行は CodeSpecialist が担い、低確信の欧文イタリック見出し等のみ補完モデルへ送る
    if (txt.isascii() and len(txt) >= 16) or (len(txt) >= 24 and sum(c.isascii() for c in txt) >= int(0.88 * len(txt))):
        return bool((cf is not None and cf < 0.88) or mc < 0.70)
    eff_th = max(float(skip_th), 0.85 if (len(txt) <= 18 or cf is None or cf < 0.94) else 0.78)
    has_labial = not _LABIAL_DIACRITICS.isdisjoint(txt)
    has_upper = any("A" <= c <= "Z" for c in txt)
    has_mix_upper = len(txt) <= 36 and any(not c.isascii() for c in txt) and has_upper
    ps = _decoded_char_probs(raw_main, len(txt)) if raw_main is not None else None
    if cf is None or cf < 0.88:
        return True
    if mc < eff_th:
        if not (
            ps is not None
            and cf >= 0.91
            and txt.count("(") == txt.count(")")
            and txt.count("【") == txt.count("】")
            and txt.count("「") == txt.count("」")
            and all(p >= eff_th or ch in _SAFE_PUNCT_SEC or (_is_protected_num_sec(ch) and p >= 0.55) for ch, p in zip(txt, ps))
        ):
            return True
    if mc >= 0.995:
        return False
    if has_labial:
        if ps is None or any(p < 0.72 for ch, p in zip(txt, ps) if ch in _LABIAL_DIACRITICS):
            return True
    if has_mix_upper:
        if ps is None or mc < 0.965:
            return True
        for idx, ch in enumerate(txt):
            if "A" <= ch <= "Z":
                p_here = ps[idx]
                p_left = ps[idx - 1] if idx > 0 else 1.0
                p_right = ps[idx + 1] if idx + 1 < len(ps) else 1.0
                if min(p_here, p_left, p_right) < 0.988:
                    return True
    return False


def _is_single_i_insertion(shorter, longer):
    """longer が shorter に ASCII 大文字隣接の 'I' 1文字のみを補った文字列(同列内の半濁点/濁点ペア差のみ許容)か判定する。"""
    if len(longer) != len(shorter) + 1:
        return False
    i = 0
    n = len(shorter)
    while i < n and (shorter[i] == longer[i] or (shorter[i], longer[i]) in _LABIAL_PAIRS):
        i += 1
    if i >= len(longer) or longer[i] != "I":
        return False
    if not all(a == b or (a, b) in _LABIAL_PAIRS for a, b in zip(shorter[i:], longer[i + 1:])):
        return False
    left_up = i > 0 and ("A" <= longer[i - 1] <= "Z")
    right_up = (i + 1 < len(longer)) and ("A" <= longer[i + 1] <= "Z")
    return left_up or right_up


def _decoded_char_probs(raw_main, n_chars):
    if raw_main is None or len(raw_main) < 2:
        return None
    ids, probs = raw_main[0], raw_main[1]
    out = []
    prev = 0
    cur_p = 0.0
    for cid, pr in zip(ids, probs):
        ci = int(cid)
        pf = float(pr)
        if ci > 0:
            if ci != prev:
                if prev > 0:
                    out.append(cur_p)
                cur_p = pf
            elif pf > cur_p:
                cur_p = pf
        else:
            if prev > 0:
                out.append(cur_p)
            cur_p = 0.0
        prev = ci
    if prev > 0:
        out.append(cur_p)
    return out if len(out) == n_chars else None


def _ink_gap(text, raw, crop_img):
    """等ピッチ全角行でCTC開始位置が1文字分空き、かつ実画像に明瞭なインクがある欠落位置を返す。"""
    if len(text) < 5 or "□" in text or raw is None or len(raw) < 1 or crop_img is None or any(c.isascii() or c.isspace() for c in text):
        return None
    ids = np.asarray(raw[0])
    if ids.size == 0:
        return None
    starts = np.flatnonzero((ids > 0) & (ids != np.r_[0, ids[:-1]]))
    if len(starts) != len(text):
        return None
    gaps = np.diff(starts)
    i = int(gaps.argmax()) + 1
    pitch = float(np.median(gaps))
    if pitch < 5.0 or not (1.65 * pitch <= float(gaps[i - 1]) <= 2.4 * pitch):
        return None
    if int(np.count_nonzero(np.abs(gaps - pitch) > 0.35 * pitch)) != 1:
        return None
    scale = float(crop_img.shape[1]) / float(len(ids))
    left = max(0, round((float(starts[i - 1]) + 0.40 * pitch) * scale))
    right = min(crop_img.shape[1], round((float(starts[i - 1]) + 1.10 * pitch) * scale))
    patch = crop_img[4:28, left:right]
    return i if patch.size and float((patch < 160).mean()) >= 0.08 else None


def _recover_gap(text, raw, crop_img, other, raw_other):
    if not other or len(other) != len(text) + 1:
        return None
    i = _ink_gap(text, raw, crop_img)
    if i is None or other[:i] + other[i + 1 :] != text:
        return None
    ps = _decoded_char_probs(raw_other, len(other))
    if ps is None or min(ps[:i] + ps[i + 1 :]) < 0.90:
        return None
    if ps[i] >= 0.97:
        return other
    return other[:i] + "□" + other[i + 1 :]


def _mask_disagreement(text, raw, other, raw_other):
    """信頼できる周囲文字に挟まれた非ASCII 1文字が両モデルとも低確信で不一致の場合のみ '□' にする。"""
    if not other or text == other or len(text) != len(other) or len(text) < 3 or text.isascii() or "□" in text:
        return text
    diff = [i for i, (a, b) in enumerate(zip(text, other)) if a != b]
    if len(diff) != 1 or not (0 < diff[0] < len(text) - 1):
        return text
    i = diff[0]
    if text[i].isascii() or text[i].isdigit():
        return text
    threshold = 0.45 if len(text) < 5 else 0.70
    for item in (raw, raw_other):
        ps = _decoded_char_probs(item, len(text))
        if ps is None or ps[i] >= threshold or min(ps[:i] + ps[i + 1 :]) < 0.90:
            return text
    return text[:i] + "□" + text[i + 1 :]


def _arbitrate_fp32_second(rd_txt, cf_main, mc_main, raw_main, sec_txt, cf_sec, mc_sec, raw_sec=None):
    """辞書・置換規則を一切使わず、INT8 主モデルと FP32 補完モデルの文字別 CTC 確信度で行単位・局所スパン単位の純粋ニューラル合議を行う。"""
    if not sec_txt or sec_txt == rd_txt:
        return None
    if "□" in sec_txt and "□" not in rd_txt:
        return None

    ps_m = _decoded_char_probs(raw_main, len(rd_txt)) if raw_main is not None else None
    ps_s = _decoded_char_probs(raw_sec, len(sec_txt)) if raw_sec is not None else None

    if _is_single_i_insertion(rd_txt, sec_txt) and cf_sec >= 0.90 and cf_sec >= cf_main - 0.028:
        return sec_txt, cf_sec, mc_sec, True

    if cf_main < 0.84 and cf_sec >= 0.90 and cf_sec >= cf_main + 0.07 and abs(len(sec_txt) - len(rd_txt)) <= 2:
        if len(sec_txt) == len(rd_txt) and ps_m is not None:
            if not any(
                a != b and (_is_protected_num_sec(a) or _is_protected_num_sec(b)) and ps_m[i] >= 0.55
                for i, (a, b) in enumerate(zip(rd_txt, sec_txt))
            ):
                return sec_txt, cf_sec, mc_sec, True
        elif not any(_is_protected_num_sec(c) for c in rd_txt):
            return sec_txt, cf_sec, mc_sec, True

    if ps_m is None or ps_s is None:
        if len(sec_txt) == len(rd_txt):
            diff_idx = [(idx, a, b) for idx, (a, b) in enumerate(zip(rd_txt, sec_txt)) if a != b]
            if len(diff_idx) == 1 and mc_main < 0.84 and cf_sec >= 0.92 and cf_sec >= cf_main + 0.025 and mc_sec >= mc_main + 0.15:
                _, a_ch, b_ch = diff_idx[0]
                if not (_is_protected_num_sec(a_ch) or _is_protected_num_sec(b_ch)) or mc_main < 0.55:
                    return sec_txt, cf_sec, mc_sec, True
        return None

    sm = difflib.SequenceMatcher(a=rd_txt, b=sec_txt, autojunk=False)
    ops = sm.get_opcodes()
    eq_chars = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag == "equal")
    max_len = max(len(rd_txt), len(sec_txt), 1)
    if max_len >= 4 and (eq_chars / max_len) < 0.62:
        return None
    if max_len < 4 and cf_sec < 0.94:
        return None

    out_chars = []
    out_probs = []
    changed = False

    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            out_chars.append(rd_txt[i1:i2])
            out_probs.extend(ps_m[i1:i2])
            continue

        a_sp = rd_txt[i1:i2]
        b_sp = sec_txt[j1:j2]
        la = i2 - i1
        lb = j2 - j1
        take_sec = False

        if "□" not in b_sp and max(la, lb) <= 4 and abs(la - lb) <= 1:
            has_num = any(_is_protected_num_sec(c) for c in a_sp) or any(_is_protected_num_sec(c) for c in b_sp)
            m_min = min(ps_m[i1:i2]) if la > 0 else min(ps_m[max(0, i1 - 1) : min(len(ps_m), i1 + 1)] or [mc_main])
            m_mean = float(sum(ps_m[i1:i2]) / la) if la > 0 else m_min
            s_min = min(ps_s[j1:j2]) if lb > 0 else 1.0
            s_mean = float(sum(ps_s[j1:j2]) / lb) if lb > 0 else 0.0

            if la > 0 and lb == 0:
                if la == 1 and not has_num and m_min < 0.42 and cf_sec >= cf_main + 0.02:
                    take_sec = True
            elif la == 0 and lb == 1:
                if not has_num and s_min >= 0.94 and cf_sec >= cf_main + 0.02 and (m_min < 0.86 or i1 == 0):
                    take_sec = True
            elif la > 0 and lb > 0:
                if "□" in a_sp:
                    if s_min >= 0.80:
                        take_sec = True
                elif any(c in _COMP_EXT_SEC for c in b_sp) and not has_num:
                    # 主モデル語彙外の組文字・囲み字・引用符(㈱・⑴〜⑿・錢・鐵・“”等)を補完モデルが高確信で検出した場合
                    if m_min < 0.94 and s_min >= 0.84:
                        take_sec = True
                elif has_num:
                    if m_min < 0.55 and s_min >= 0.93 and s_min >= m_min + 0.20:
                        take_sec = True
                elif la == lb and all((x, y) in _LABIAL_PAIRS for x, y in zip(a_sp, b_sp)):
                    if m_min < 0.65 and s_min >= 0.95 and s_min >= m_min + 0.20:
                        take_sec = True
                else:
                    if m_min < 0.85 and s_min >= 0.91 and s_min >= m_min + 0.08:
                        take_sec = True
                    elif la == 2 and lb == 2 and m_min < 0.97 and s_min >= 0.985 and s_mean >= m_mean + 0.015 and cf_sec >= cf_main + 0.025:
                        take_sec = True

        if take_sec:
            out_chars.append(b_sp)
            out_probs.extend(ps_s[j1:j2])
            changed = True
        else:
            out_chars.append(a_sp)
            out_probs.extend(ps_m[i1:i2])

    if not changed:
        return None
    merged = "".join(out_chars)
    if not merged or merged == rd_txt:
        return None
    new_cf = float(sum(out_probs) / max(len(out_probs), 1))
    new_mc = float(min(out_probs)) if out_probs else 0.0
    return merged, new_cf, new_mc, (merged == sec_txt)


def _accept_fp32_second(rd_txt, cf_main, mc_main, sec_txt, cf_sec, mc_sec, raw_main=None, raw_sec=None):
    """後方互換ラッパ: 補完モデル全文が採択されるかを返す。"""
    arb = _arbitrate_fp32_second(rd_txt, cf_main, mc_main, raw_main, sec_txt, cf_sec, mc_sec, raw_sec=raw_sec)
    return bool(arb is not None and arb[3])


class CodeSpecialist:
    """ASCII・数字・コード・記号専門の小型読み取りモデル。英字を含む低信頼コード行および日本語混在行のコード部分領域を再読する。"""
    def __init__(self, onnx_path, threads=2, pool=None, conf_th=0.985):
        self.read = LineReader(onnx_path, threads, fix=False, pool=pool)
        self.char_set = set(self.read.chars) - {"□"}
        # 部分領域抽出は純粋なASCIIコード構成文字のみに限定(「号:」等の漢字・区切り混入によるコード読み崩れを防止)
        self.span_set = {c for c in self.char_set if c.isascii() and (c.isalnum() or c in "-_#.")}
        self.conf_th = conf_th

    def eligible(self, text, min_conf):
        if not text or len(text) > 64 or min_conf >= self.conf_th:
            return False
        # 小文字16進ハッシュ(UUID/SHA256)が高信頼で読めている場合は大文字化破壊を防ぐ
        if len(text) >= 24 and any(c in "abcdef" for c in text) and all(c in _LOWER_HEX for c in text) and min_conf >= 0.88:
            return False
        if not all(c in self.char_set for c in text):
            return False
        if any(c.isascii() and c.isalpha() for c in text):
            return True
        return any(c.isdigit() for c in text) and min_conf < 0.96

    def extract_subspans(self, text, raw_item, crop_img):
        if not text or len(text) < 4 or raw_item is None:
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
            if len(sub) >= 16 and any(c in "abcdef" for c in sub) and all(c in _LOWER_HEX for c in sub):
                i = j; continue
            if len(sub) >= 4 and any(c.isascii() and c.isalpha() for c in sub) and any(c.isdigit() or c in "-._#" for c in sub):
                probs = [chars_t[p][2] for p in range(a, b)]
                # apply_subspan は _CODE_HOMO かつ prob < pr_cap(最大0.985) の文字しか変更しないため、変更余地ゼロのスパンは切り出し・推論を省略
                need_sub = (min(probs) < 0.90) or any((ch in _CODE_HOMO) and (pr < 0.985) for ch, pr in zip(sub, probs))
                if need_sub:
                    col_ink = (crop_img < max(20, bg - 26)).sum(0)
                    if a > 0:
                        ca = int(round(0.5 * (chars_t[a - 1][1] + chars_t[a][0]) * scale))
                        la, lb = max(0, ca - 9), min(W, ca + 2)
                        px0 = (la + int(np.argmin(col_ink[la:lb]))) if lb > la else max(0, ca - 4)
                    else:
                        px0 = max(0, int(np.floor((chars_t[a][0] - 3.5) * scale)))
                    if b < L:
                        cb = int(round(0.5 * (chars_t[b - 1][1] + chars_t[b][0]) * scale))
                        ra, rb = max(px0 + 4, cb - 9), min(W, cb + 2)
                        px1 = (ra + int(np.argmin(col_ink[ra:rb])) + 1) if rb > ra else min(W, cb)
                    else:
                        px1 = min(W, int(np.ceil((chars_t[b - 1][1] + 2.5) * scale)))
                    if px1 - px0 >= 12:
                        padded = cv2.copyMakeBorder(crop_img[:, px0:px1], 0, 0, 10, 10, cv2.BORDER_CONSTANT, value=bg)
                        spans.append((a, b, sub, probs, padded))
            i = j
        return spans

    @staticmethod
    def apply_subspan(sub, probs, cand_txt, cand_cf, left_adj, right_adj):
        if not cand_txt:
            return sub
        cand_clean = cand_txt.strip(" :,./|!()[]")
        trimmed_bleed = False
        if len(cand_clean) == len(sub):
            cand_txt = cand_clean
        elif right_adj and len(cand_clean) == len(sub) + 1 and sum(a == b for a, b in zip(cand_clean[:-1], sub)) >= len(sub) - 2:
            cand_txt = cand_clean[:-1]; trimmed_bleed = True
        elif left_adj and len(cand_clean) == len(sub) + 1 and sum(a == b for a, b in zip(cand_clean[1:], sub)) >= len(sub) - 2:
            cand_txt = cand_clean[1:]; trimmed_bleed = True
        elif left_adj and right_adj and len(cand_clean) == len(sub) + 2 and sum(a == b for a, b in zip(cand_clean[1:-1], sub)) >= len(sub) - 2:
            cand_txt = cand_clean[1:-1]; trimmed_bleed = True
        elif len(cand_txt) != len(sub):
            return sub
        mean_orig = sum(probs) / max(len(probs), 1)
        min_cf_req = min(0.86, mean_orig - 0.08) if trimmed_bleed else (mean_orig - 0.03)
        if float(cand_cf) < min_cf_req:
            return sub
        pr_cap = 0.985 if ("-" in sub and float(cand_cf) >= (0.88 if trimmed_bleed else 0.94)) else 0.90
        out = list(sub)
        for p, (c_old, c_new, pr) in enumerate(zip(sub, cand_txt, probs)):
            if c_old == c_new or pr >= pr_cap:
                continue
            # 主モデルが既に英字 O / I と読んでいる箇所を数字 0 / 1 へ誤降格させない
            if c_old in "OI" and c_new in "01":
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

    def run_with_raw(self, crops):
        if not crops:
            return [], [], []
        return self.read.run(crops)


class CTCRescorer:
    """INT8 量子化文字単位双方向 Transformer による安全な CTC Top-K 候補リスコアラ(CTC温度較正 + 無駄実行ゼロ事前フィルタ付き)。"""
    def __init__(self, onnx_path, chars_path, reader_chars, threads=2, alpha=0.10, prob_th=0.96, second_prob_th=0.015, ctc_temp=1.0):
        self.sess = ort.InferenceSession(onnx_path, ort_opts(threads, arena=True), providers=["CPUExecutionProvider"])
        with open(chars_path, encoding="utf-8") as stream:
            self.chars = stream.read().rstrip("\n")
        self.rchars = reader_chars
        self.c2i = {c: i + 1 for i, c in enumerate(self.chars)}
        self.mask_id = len(self.chars) + 1
        self.alpha = float(alpha)
        self.prob_th = float(prob_th)
        self.second_prob_th = float(second_prob_th)
        self.ctc_temp = float(ctc_temp)
        if not math.isfinite(self.ctc_temp) or self.ctc_temp <= 0 or not math.isfinite(self.alpha):
            raise ValueError("Invalid CTC rescore configuration")
        self.max_cal_gap = 1.20

    def rescore_lines(self, texts, topks):
        cands = []
        inv_t = 1.0 / max(self.ctc_temp, 1e-3)
        raw_gap_lim = self.max_cal_gap * self.ctc_temp
        for idx, (txt, tk) in enumerate(zip(texts, topks)):
            if not tk or not (2 <= len(txt) <= 96) or len(tk) != len(txt):
                continue
            if any(ch not in self.c2i for ch in txt):
                continue
            unc = []
            for p, (ids_k, logp_k, p1) in enumerate(tk):
                if p1 >= self.prob_th or len(ids_k) < 2:
                    continue
                c0 = self.rchars[ids_k[0] - 1]
                if c0.isascii() or _is_protected_num_sec(c0) or c0 not in self.c2i:
                    continue
                lp0 = float(logp_k[0])
                lp1 = float(logp_k[1])
                if (lp0 - lp1) > raw_gap_lim or np.exp(lp1) < self.second_prob_th:
                    continue
                c1 = self.rchars[ids_k[1] - 1]
                if (c0, c1) in _LABIAL_PAIRS and p1 >= 0.55:
                    continue
                if not c1.isascii() and not _is_protected_num_sec(c1) and c1 in self.c2i:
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
                    lp0_ctc = float(logp_k[0])
                    c0_sc = lp0_ctc * inv_t + self.alpha * (v_c0 - lse)
                    best_sc = c0_sc
                    best_ch = c0_ch
                    best_v = v_c0
                    for ci, lp_ctc in zip(ids_k, logp_k):
                        lpf = float(lp_ctc)
                        if (lp0_ctc - lpf) > raw_gap_lim:
                            continue
                        ch = self.rchars[ci - 1]
                        if ch.isascii() or _is_protected_num_sec(ch):
                            continue
                        lm_id = self.c2i.get(ch)
                        if lm_id is None:
                            continue
                        vv = float(v[lm_id])
                        sc = lpf * inv_t + self.alpha * (vv - lse)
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
        import domain as _prof
        self.profile = P = _prof.load(profile); C = P["check"]; pick = lambda v, k: C[k] if v is None else v; fix = P["read"]["fixes"]; kw = P["read"].get("kana_words") or None
        self.pol = P["read"].get("polarity", "median"); self.vertical = P["read"].get("vertical", "rotate"); self.two_scale = P["detect"].get("two_scale", False)
        if self.two_scale not in (False, True, "auto", "local", "stuck"): raise ValueError(f'detect.two_scale は false / true / "auto" / "local" / "stuck" のどれか: {self.two_scale!r}')
        self.up = float(P["detect"].get("up") or 1.0); here = os.path.dirname(os.path.abspath(__file__)); rm = P["read"].get("models") or {}; mp = lambda q: q if os.path.isabs(q) else os.path.join(here, q)
        if not 0.5 <= self.up <= 4.0: raise ValueError(f"detect.up は 0.5〜4.0: {self.up!r}")
        if P["detect"].get("model"): det_onnx = mp(P["detect"]["model"])
        if C.get("model"): check_onnx = mp(C["model"])
        if rm.get("main"): line_onnx = mp(rm["main"])
        if rm.get("second") and second: second = mp(rm["second"])
        if route: route = (mp(rm["ver"]) if rm.get("ver") else route[0], mp(rm["hard"]) if rm.get("hard") else route[1])
        if code is False: code = None
        elif code is None and rm.get("code"): code = mp(rm["code"])
        if rescore is False: rescore = None
        elif rescore is None and rm.get("rescore"): rescore = mp(rm["rescore"])
        glyph_p = mp(rm["glyph"]) if rm.get("glyph") else None
        if glyph_p and not os.path.isfile(glyph_p): glyph_p = None
        self.models = {"det": det_onnx, "main": line_onnx, "second": second, "hard": route[1] if route else None, "check": check_onnx, "ver": route[0] if route else None, "code": code, "rescore": rescore, "glyph": glyph_p}
        rt = read_threads or threads; bp = _BPOOL if batch_par else None; self.route_skip = route_skip; self.second_skip = second_skip; self.nsec = [0, 0]; self.t = [0.0] * 7; self.nroute = [0, 0]; self.t2 = 0.0
        if smart_skip is None:
            env_ss = os.environ.get("OCR_SMART_SKIP", "")
            self.smart_skip = tuple(float(x) for x in env_ss.split(",")) if "," in env_ss else (False if env_ss == "0" else (0.999, 7.0))
        else:
            self.smart_skip = smart_skip
        self.det = LineDet(det_onnx, threads, limit=P["detect"]["limit"] if det_limit is None else det_limit, th=P["detect"]["th"]); self.read = LineReader(line_onnx, rt, fix=fix, pool=bp, words=kw); self.chk = LineChecker(check_onnx, threads)
        self.drop, self.accept, self.recover, self.drop_conf = pick(drop, "drop"), pick(accept, "accept"), recover, pick(drop_conf, "drop_conf"); self.flag_conf = pick(flag_conf, "flag_conf"); self.flag_sim = C.get("flag_sim"); self.flip, self.p_hand = pick(flip, "flip"), pick(p_hand, "p_hand"); self.loose = pick(loose, "loose")
        st2_th = max(rt, min(4, threads))
        self.second = LineReader(second, st2_th, fix=fix, pool=bp, words=kw) if second else None
        if par is None:
            env_par = os.environ.get("OCR_PAR", "1")
            if env_par == "force":
                self.par = True
            elif env_par == "0":
                self.par = False
            else:
                try:
                    from page_pool import detect_cpu_topology
                    _ph, _lg = detect_cpu_topology()
                    self.par = (_ph >= 6) or (_ph >= 4 and _lg >= 8)
                except Exception:
                    self.par = (os.cpu_count() or 1) >= 8
        else:
            self.par = bool(par)
        self.route = Router(route[0], route[1], self.read.chars, self.second.chars, threads, pick(tau, "tau"), pool=bp, fix=fix, words=kw) if route and self.second else None
        self.code = CodeSpecialist(code, max(1, min(threads, 4)), pool=bp) if code else None
        if rescore:
            rdir = os.path.dirname(os.path.abspath(rescore))
            self.rescore = CTCRescorer(rescore, os.path.join(rdir, "chars.txt"), self.read.chars,
                                       max(1, min(threads, 4)), alpha=rm.get("rescore_alpha", .10),
                                       ctc_temp=rm.get("ctc_temp", 1.0))
            print(f"[{P.get('name')}] rescore_alpha={self.rescore.alpha} ctc_temp={self.rescore.ctc_temp}",
                  file=sys.stderr)
        else:
            self.rescore = None
        self.capture_evidence = os.environ.get("OCR_EVIDENCE") == "1"
        self.read.capture_evidence = self.capture_evidence
        if glyph_p:
            from glyph_verifier import GlyphVerifier
            self.glyph = GlyphVerifier(glyph_p, self.read.chars, max(1, min(threads, 4)))
        else:
            self.glyph = None

    def __call__(self, bgr, info=None, seal=None, on_orient=None, auto_view=True, det_limit_override=None, seal_bgr=None, work_g_ready=None):
        info = {} if info is None else info
        view = prepare_active_view(bgr, self.pol, self.det.limit, 1024) if auto_view else None
        work_bgr = view["work_bgr"] if view is not None else bgr
        w_g = view["work_g"] if view is not None else work_g_ready
        lim = det_limit_override if det_limit_override is not None else (view["det_limit"] if view is not None else None)
        use_persp_seal = bool(view is not None and seal_bgr is None and view.get("h_inv") is not None)
        s_bgr = view["persp_bgr"] if use_persp_seal else (bgr if seal_bgr is None else seal_bgr)
        persp_only_view = dict(is_active=True, rx0=0, ry0=0, sx=1.0, sy=1.0, orig_w=bgr.shape[1], orig_h=bgr.shape[0], h_inv=view["h_inv"]) if use_persp_seal else None
        out = self._run(work_bgr, info, seal, on_orient=on_orient, det_limit=lim, seal_bgr=s_bgr, work_g_ready=w_g)
        if view is not None and view["is_active"]:
            for o in out:
                o["box"] = map_quad_view(o["box"], view)
            if info.get("dropped"):
                info["dropped"] = [map_quad_view(q, view) for q in info["dropped"]]
            if info.get("icons"):
                for ic in info["icons"]:
                    ic["box"] = map_quad_view(ic["box"], view)
            if persp_only_view is not None and info.get("seals"):
                for s_item in info["seals"]:
                    s_item["box"] = map_box_view(s_item["box"], persp_only_view)
        if seal is not None and "seals" not in info:
            t = time.time(); info["seals"] = seal(s_bgr); info["t_seal"] = time.time() - t
            if persp_only_view is not None and info.get("seals"):
                for s_item in info["seals"]:
                    s_item["box"] = map_box_view(s_item["box"], persp_only_view)
        if info.get("seals"):
            out = _filter_seal_noise_lines(out, info["seals"])
            if info.get("icons"):
                info["icons"] = _filter_seal_overlap_items(info["icons"], info["seals"])
            info["quality"] = page_quality(out, self.profile["quality"])
        if info.get("icons"):
            info["icons"] = _filter_line_overlap_icons(info["icons"], out)
        return out

    def _second(self, g, Q, limit=None):
        t = time.time()
        if self.two_scale == "stuck":
            Q_sp = split_stuck(self.det, g, Q, limit=limit); self.t2 += time.time() - t
            return ("stuck", Q_sp) if Q_sp is not None else None
        if self.two_scale == "local": Q2 = second_local(self.det, g, Q, limit=limit); out = None if Q2 is None else ("always", self.det(g, up=2.0, limit=limit)) if isinstance(Q2, str) else ("local", Q2)
        else: why = "always" if self.two_scale is True else need_second(g, Q); out = (why, self.det(g, up=2.0, limit=limit)) if why else None
        self.t2 += time.time() - t; return out

    def _select_second(self, cs, P, EX, rd0, cf0, raw1, margins, vert=None, skip_mask=None):
        bad = (P[:, 2] >= self.drop) & (np.asarray(cf0) < self.drop_conf)
        inactive = bad if skip_mask is None else (bad | skip_mask)
        if self.second_skip is not None:
            need = []
            for k in range(len(cs)):
                if inactive[k]:
                    continue
                nb = raw1[k][0] > 0
                mc_k = float(raw1[k][1][nb].min()) if nb.any() else 0.0
                cf_k = None if self.route is not None else float(cf0[k])
                if self.pol == "color" and self.route is None and _ink_gap(rd0[k], raw1[k], cs[k]) is not None:
                    need.append(k)
                    continue
                if (not nb.any()) or _want_fp32_second(rd0[k], mc_k, self.second_skip, cf=cf_k, raw_main=raw1[k]):
                    need.append(k)
            self.nsec[0] += len(need); self.nsec[1] += len(cs); return bad, need
        if self.smart_skip:
            conf_th, margin_th = self.smart_skip if isinstance(self.smart_skip, tuple) else (0.995, 5.5)
            need = []
            for k in range(len(cs)):
                if inactive[k]: continue
                r = raw1[k][0]; nb = r > 0
                if (not nb.any() or cf0[k] < self.flag_conf or EX[k, 0] >= self.p_hand or EX[k, 3] >= 0.5
                        or float(raw1[k][1][nb].min()) < conf_th or float(margins[k]) < margin_th
                        or not _HOMOGLYPHS.isdisjoint(rd0[k])):
                    need.append(k)
            self.nsec[0] += len(need); self.nsec[1] += len(cs); return bad, need
        need = [k for k in range(len(cs)) if not inactive[k]]
        return bad, need

    def _run_stage1(self, bgr, info, seal=None, on_orient=None, defer_second=False, det_limit=None, seal_bgr=None, work_g_ready=None):
        if work_g_ready is not None:
            g = work_g_ready
        else:
            g_raw = ocr_to_gray(bgr, self.pol) if bgr.ndim == 3 else bgr
            g = preprocess_page_gray(g_raw, bgr if bgr.ndim == 3 else None)
        t = time.time()
        Q = self.det(g, up=self.up, limit=det_limit)
        why = self._second(g, Q, limit=det_limit) if self.two_scale else None
        Q = (why[1] if why[0] == "stuck" else merge_scales(Q, why[1])) if why else Q
        if len(Q):
            Q = coalesce_inline_boxes(g, Q)
            if self.vertical not in ("off", "none", False):
                Q = merge_vertical_fragments(g, Q)
        Q = _detect_giant_and_spaced_headings(self.det, g, Q)
        if len(Q):
            real_m = np.array([_crop_has_real_contrast(g, q, 25.0) for q in Q], bool)
            Q = Q[real_m]
        if len(Q) >= 2:
            Q = dedup_detected_boxes(Q)
        if len(Q) and self.pol == "color" and bgr.ndim == 3 and bgr.shape[:2] == g.shape[:2]:
            Q, color_cells = _refine_color_cells(bgr, Q)
        else:
            color_cells = np.zeros(len(Q), bool)
        why = why and why[0]
        self.t[0] += time.time() - t
        info.update(side=False, up=False, dropped=[], icons=[], second_det=why)
        if len(Q) == 0: return None

        t = time.time()
        bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
        side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum())
        has_color = bool(bgr.ndim == 3 and bgr.shape[:2] == g.shape[:2])
        # 少数枠ページ(<= 4行)または縦長スリップ(H >= 1.8*W)では、実際に90度回転した読みと正立/縦組み読みの確信度を比較して誤横倒しを防ぐ
        if side and (len(Q) <= 4 or g.shape[0] >= 1.8 * g.shape[1]):
            G_rot = np.ascontiguousarray(np.rot90(g, 1))
            B_rot = np.ascontiguousarray(np.rot90(bgr, 1)) if has_color else None
            B_src = bgr if has_color else None
            R_rot = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
            c_rot = [c for c in (crop(G_rot, q, self.pol, True, bgr=B_rot) for q in R_rot[:8]) if c is not None]
            c_upr = []
            for q in Q[:8]:
                cu = crop_restack(g, q, self.pol, bgr=B_src)
                if cu is None:
                    cu = crop(g, q, self.pol, True, bgr=B_src)
                if cu is not None:
                    c_upr.append(cu)
            if c_rot and c_upr:
                _, cf_r = self.read(c_rot)
                _, cf_u = self.read(c_upr)
                if float(np.mean(cf_u)) >= float(np.mean(cf_r)) + 0.04:
                    side = False

        G = g; R = Q; W0 = g.shape[1]
        B_or = (np.ascontiguousarray(np.rot90(bgr, 1)) if side else bgr) if has_color else None
        if side:
            G = np.ascontiguousarray(np.rot90(g, 1))
            R = np.stack([order(np.stack([q[:, 1], W0 - 1 - q[:, 0]], 1)) for q in Q])
        back = (lambda q: np.stack([W0 - 1 - q[:, 1], q[:, 0]], 1)) if side else (lambda q: q)
        sp = self.vertical == "restack"
        cr = [crop(G, q, self.pol, sp, bgr=B_or) for q in R]
        if self.pol == "color":
            cr = [_unframe_cell(c) if c is not None else None for c in cr]
        keep = [k for k, c in enumerate(cr) if c is not None]
        cs = [cr[k] for k in keep]
        color_cells_k = color_cells[keep] if len(color_cells) else np.zeros(len(keep), bool)
        self.t[1] += time.time() - t
        if not cs: return None

        t = time.time()
        P = self.chk(cs)
        EX = self.chk.last.copy()
        IC = [p.copy() for p in self.chk.icon_probs] if self.chk.icon_probs else [np.zeros(0, np.float32) for _ in range(len(cs))]
        wt = np.array([c.shape[1] for c in cs], np.float32)
        tall_flags = np.array([is_tall(R[keep[k]]) for k in range(len(cs))], bool)
        # 水平枠が存在するページでは、縦長枠(90度回転シリアルや縦書き列)をページ全体の上下逆判定から除外する
        vote_m = (~tall_flags) if (~tall_flags).any() else np.ones(len(cs), bool)
        up = float((P[vote_m, 1] * wt[vote_m]).sum()) > float((P[vote_m, 0] * wt[vote_m]).sum())
        if up and int(vote_m.sum()) <= 4:
            h_idx = np.where(vote_m)[0]
            _, cf_u0 = self.read([cs[k] for k in h_idx])
            _, cf_u1 = self.read([np.ascontiguousarray(cs[k][::-1, ::-1]) for k in h_idx])
            if float(np.mean(cf_u0)) >= float(np.mean(cf_u1)):
                up = False
        if up:
            cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
            P = P[:, [1, 0, 2]]

        nflip = 0; fl = [False] * len(cs)
        horiz_idx = np.where(~tall_flags)[0]
        if self.flip <= 1.0 and len(horiz_idx) >= 2:
            cy = np.array([R[keep[k]][:, 1].mean() for k in horiz_idx], np.float32)
            hh = float(np.median([np.linalg.norm(R[keep[k]][3] - R[keep[k]][0]) for k in horiz_idx]))
            d = (P[horiz_idx, 1] - P[horiz_idx, 0]) * np.sqrt(wt[horiz_idx])
            Wm = np.exp(-0.5 * ((cy[:, None] - cy[None]) / (4.0 * max(hh, 8.0))) ** 2)
            vote = Wm @ d
            for loc_i in np.where((vote > 0) & (P[horiz_idx, 0] < self.flip) & (P[horiz_idx, 1] > P[horiz_idx, 0]))[0]:
                k = int(horiz_idx[int(loc_i)])
                cs[k] = np.ascontiguousarray(cs[k][::-1, ::-1]); P[k] = P[k, [1, 0, 2]]; fl[k] = True; nflip += 1

        # 縦長枠(縦書き見出し/本文 または 左右余白の ±90° 部分回転シリアル)の向き選択と誤検出縦ノイズ抑制
        vert = [False] * len(cs)
        allow_vert = self.vertical not in ("off", "none", False)
        tall_idx = np.where(tall_flags)[0].tolist() if allow_vert else []
        if not allow_vert and tall_flags.any() and len(horiz_idx) >= 2:
            for k_t in np.where(tall_flags)[0]:
                P[int(k_t), 2] = 1.0
        if tall_idx:
            valid_tall = []
            for k in tall_idx:
                q_tk = R[keep[k]]
                tw_k = max(float(np.linalg.norm(q_tk[1] - q_tk[0])), float(np.linalg.norm(q_tk[2] - q_tk[3])))
                th_k = max(float(np.linalg.norm(q_tk[3] - q_tk[0])), float(np.linalg.norm(q_tk[2] - q_tk[1])))
                # 極細の縦罫線・枠端ノイズ(幅 < 11px または 縦横比 > 14)は3方向推論せず除外
                if len(horiz_idx) >= 2 and (tw_k < 11.0 or th_k > 14.0 * max(tw_k, 1.0)):
                    P[k, 2] = 1.0
                    continue
                valid_tall.append(k)
            tall_idx = valid_tall
        if tall_idx:
            rot_orig = [cs[k] for k in tall_idx]
            t_orig, cf_orig, _ = self.read.run(rot_orig)
            need_flip_sub = [
                i_t for i_t, k in enumerate(tall_idx)
                if float(P[k, 1]) > float(P[k, 0]) - 0.10 or float(cf_orig[i_t]) < 0.86 or not t_orig[i_t]
            ]
            t_flip = [""] * len(tall_idx)
            cf_flip = [0.0] * len(tall_idx)
            rot_flip_map = {}
            if need_flip_sub:
                fl_imgs = [np.ascontiguousarray(cs[tall_idx[i_t]][::-1, ::-1]) for i_t in need_flip_sub]
                tf_sub, cff_sub, _ = self.read.run(fl_imgs)
                for i_t, im_f, tx_f, cf_f in zip(need_flip_sub, fl_imgs, tf_sub, cff_sub):
                    t_flip[i_t] = tx_f
                    cf_flip[i_t] = float(cf_f)
                    rot_flip_map[i_t] = im_f
            rst_map = {}
            if sp:
                rst_cands = []
                for k in tall_idx:
                    a_r = crop_restack(G, R[keep[k]], self.pol, bgr=B_or)
                    if a_r is not None:
                        if up:
                            a_r = np.ascontiguousarray(a_r[::-1, ::-1])
                        rst_cands.append((k, a_r))
                if rst_cands:
                    P_rst = self.chk([x[1] for x in rst_cands])
                    EX_rst = self.chk.last.copy()
                    IC_rst = [p.copy() for p in self.chk.icon_probs] if self.chk.icon_probs else [np.zeros(0, np.float32) for _ in range(len(rst_cands))]
                    t_rst, cf_rst, _ = self.read.run([x[1] for x in rst_cands])
                    for idx_r, (k, a_r) in enumerate(rst_cands):
                        rst_map[k] = (a_r, P_rst[idx_r], EX_rst[idx_r], IC_rst[idx_r], t_rst[idx_r], float(cf_rst[idx_r]))
            for i_t, k in enumerate(tall_idx):
                sc_orig = float(cf_orig[i_t]) + 0.28 * float(P[k, 0] - P[k, 1]) if t_orig[i_t] else -1.0
                sc_flip = float(cf_flip[i_t]) + 0.28 * float(P[k, 1] - P[k, 0]) if t_flip[i_t] else -1.0
                best_rot_cf = float(cf_orig[i_t])
                best_rot_txt = t_orig[i_t]
                if i_t in rot_flip_map and sc_flip > sc_orig and (P[k, 1] > P[k, 0] or float(cf_flip[i_t]) > float(cf_orig[i_t]) + 0.08):
                    cs[k] = rot_flip_map[i_t]; P[k] = P[k, [1, 0, 2]]; fl[k] = not fl[k]; nflip += 1
                    best_rot_cf = float(cf_flip[i_t])
                    best_rot_txt = t_flip[i_t]
                if k in rst_map:
                    r_img, r_P, r_EX, r_IC, r_txt, r_cf = rst_map[k]
                    # 横書きページ内の縦長枠では、±90°回転が英数シリアルまたは高確信でない限り縦組み切り貼り(restack)を優先
                    rot_ns = [c for c in (best_rot_txt or "") if not c.isspace()]
                    rot_is_serial = bool(rot_ns) and (sum(c.isascii() and (c.isalnum() or c in "-_#./:") for c in rot_ns) >= int(0.6 * len(rot_ns)))
                    eff_rot_cf = best_rot_cf if (rot_is_serial or (best_rot_cf >= 0.86 and float(P[k, 0]) >= 0.55) or len(horiz_idx) < 2) else (best_rot_cf - 0.14)
                    if r_txt and r_cf > eff_rot_cf:
                        cs[k] = r_img; P[k] = r_P; EX[k] = r_EX; IC[k] = r_IC; vert[k] = True
                # 横書き主体ページに混じる低確信の孤立縦枠(罫線・括弧・縦誤結合幻覚)を棄却
                if len(horiz_idx) >= 2 and not vert[k]:
                    rot_ns = [c for c in (best_rot_txt or "") if not c.isspace()]
                    rot_is_serial = bool(rot_ns) and (sum(c.isascii() and (c.isalnum() or c in "-_#./:") for c in rot_ns) >= int(0.6 * len(rot_ns)))
                    if not ((rot_is_serial and best_rot_cf >= 0.76) or (best_rot_cf >= 0.86 and float(P[k, 0]) >= 0.55)):
                        P[k, 2] = max(float(P[k, 2]), 0.96)
            info["vertical"] = [len(tall_idx), int(sum(vert))]
        for k in range(len(cs)):
            if (not vert[k]) and (bool(up) ^ bool(fl[k])) and len(IC[k]):
                IC[k] = np.ascontiguousarray(IC[k][::-1])
        info["line_flips"] = nflip

        self.t[2] += time.time() - t
        info.update(side=bool(side), up=bool(up), _g_or=(np.ascontiguousarray(G[::-1, ::-1]) if up else G))
        s_src = bgr if seal_bgr is None else seal_bgr
        fseal = _POOL.submit(seal.oriented, s_src, bool(side), bool(up)) if (seal is not None and self.par) else None
        seal_fn = (lambda: seal.oriented(s_src, bool(side), bool(up))) if (seal is not None and not self.par) else None
        if on_orient is not None: on_orient(bool(side), bool(up))

        want_margin = bool(self.smart_skip and self.second and self.second_skip is None)
        want_topk = 4 if self.rescore is not None else 0
        def f_main(): t = time.time(); r = self.read.run(cs, return_margin=want_margin, return_topk=want_topk); self.t[3] += time.time() - t; return r

        def f_second():
            if not self.second: return None
            t = time.time(); r = self.second.run(cs); self.t[5] += time.time() - t; return r

        def f_recover():
            if not self.recover: return [], []
            t = time.time(); C = find_residual(G, R[keep]); res = []; rec_icons = []
            if len(C):
                C = np.array([q for q in C if _crop_has_real_contrast(G, q, 28.0)], np.float32).reshape(-1, 4, 2)
            if len(C):
                cc = [crop(G, q, self.pol, sp, bgr=B_or) for q in C]; ok = [k for k, c in enumerate(cc) if c is not None]; cc = [np.ascontiguousarray(cc[k][::-1, ::-1]) if up else cc[k] for k in ok]
                if cc:
                    P2 = self.chk(cc); E2 = self.chk.last; IC2 = [p.copy() for p in self.chk.icon_probs] if self.chk.icon_probs else [np.zeros(0, np.float32) for _ in range(len(cc))]
                    sel = [k for k in range(len(cc)) if P2[k, 0] >= self.accept]
                    sel_set = set(sel)
                    if sel:
                        r3, c3, rw3 = self.read.run([cc[k] for k in sel])
                        for k, r, c, rw in zip(sel, r3, c3, rw3):
                            q_bk = [[round(float(v), 1) for v in p] for p in back(C[ok[k]])]
                            kind_ic, txt_u, has_unk, unk_sp, p_ic = resolve_icon_line(
                                r, rw, cc[k], IC2[k], is_hand=bool(E2[k, 0] >= self.p_hand), chk=self.chk
                            )
                            if kind_ic == "icon_only":
                                rec_icons.append({"box": q_bk, "p_icon": round(float(p_ic), 3)})
                                continue
                            if txt_u and c >= 0.5 and self.chk.filter(txt_u, float(c), float(P2[k, 0]), has_unk=has_unk, drop=self.drop, drop_conf=self.drop_conf, strict_short=len(IC2[k]) > 0):
                                res.append({"box": q_bk, "text": txt_u, "conf": round(float(c), 3), "p_text": round(float(P2[k, 0]), 3), "src": "rec", "kind": "手書き" if E2[k, 0] >= self.p_hand else "印字", "script": ("日本語", "英数字", "その他")[int(E2[k, 1:].argmax())], "check": True, "has_unknown": has_unk, "unknown_spans": unk_sp, "p_ok": None, "reader": "main", "agree": None, "sim": None, "min_conf": None, "diff": None, "vert": False})
                                if self.capture_evidence:
                                    from field_audit.evidence import ctc_trace
                                    res[-1]["ctc"] = ctc_trace(rw, self.read.chars, None, None)
                    for k in range(len(cc)):
                        if k in sel_set or cc[k].shape[1] > 240 or not len(IC2[k]):
                            continue
                        q_bk = back(C[ok[k]])
                        bw_r = float(q_bk[:, 0].max() - q_bk[:, 0].min())
                        bh_r = float(q_bk[:, 1].max() - q_bk[:, 1].min())
                        if bh_r < 10.0 or not (0.35 <= bw_r / max(bh_r, 1.0) <= 6.5):
                            continue
                        sp_r = _extract_icon_spans(cc[k], IC2[k])
                        if sp_r and _crop_has_real_contrast(G, C[ok[k]], 48.0) and sum(px1 - px0 for px0, px1, _, _ in sp_r) >= 0.50 * cc[k].shape[1]:
                            pk_r = max(pk for _, _, pk, _ in sp_r)
                            if pk_r >= 0.92:
                                rec_icons.append({"box": [[round(float(v), 1) for v in p] for p in q_bk], "p_icon": round(pk_r, 3)})
            self.t[4] += time.time() - t; return res, rec_icons

        run_sec_par = bool(self.second and not defer_second and self.second_skip is None and not self.smart_skip)
        if self.par:
            if run_sec_par:
                fm, fs_, fr = _POOL.submit(f_main), _POOL.submit(f_second), _POOL.submit(f_recover)
                mres, sec, rec_pair = fm.result(), fs_.result(), fr.result()
            else:
                fm, fr = _POOL.submit(f_main), _POOL.submit(f_recover)
                mres, rec_pair = fm.result(), fr.result(); sec = None
        else:
            mres = f_main(); sec = f_second() if run_sec_par else None; rec_pair = f_recover()
        rec, rec_icons = rec_pair
        if want_margin and want_topk: rd0, cf0, raw1, margins, topks = mres
        elif want_margin: rd0, cf0, raw1, margins = mres; topks = None
        elif want_topk: rd0, cf0, raw1, topks = mres; margins = None
        else: rd0, cf0, raw1 = mres; margins = None; topks = None
        return dict(Q=Q, keep=keep, G=G, R=R, P=P, EX=EX, IC=IC, cs=cs, color_cells=color_cells_k, vert=vert, rd0=rd0, cf0=cf0, raw1=raw1, margins=margins, topks=topks, sec=sec, rec=rec, rec_icons=rec_icons, fseal=fseal, seal_fn=seal_fn, side=bool(side), up=bool(up))

    def _run_stage2(self, st, info):
        if st is None: return []
        Q, keep, P, EX, cs, vert = st["Q"], st["keep"], st["P"], st["EX"], st["cs"], st["vert"]
        IC = st.get("IC") or [np.zeros(0, np.float32) for _ in range(len(cs))]
        rd0, cf0, raw1, margins, topks, sec, rec, fseal = st["rd0"], st["cf0"], st["raw1"], st["margins"], st.get("topks"), st["sec"], st["rec"], st["fseal"]
        rec_icons = list(st.get("rec_icons") or [])
        bad = (P[:, 2] >= self.drop) & (np.asarray(cf0) < self.drop_conf)
        # 方眼紙交点などの極短低信頼非文字ノイズ(P[:,2] >= 0.62 & len<=2 & cf<0.85)を遮断
        for k in range(len(cs)):
            if len(IC[k]) > 0 and not bad[k] and P[k, 2] >= 0.62 and len(rd0[k].strip()) <= 2 and float(cf0[k]) < 0.85:
                bad[k] = True
        # KPIカード外枠など、内部に複数の高確信テキスト行(>=0.85)を包含する低確信コンテナ枠(<0.62)を除去
        if len(cs) >= 4:
            B_k = np.array([[float(Q[keep[k]][:, 0].min()), float(Q[keep[k]][:, 1].min()),
                             float(Q[keep[k]][:, 0].max()), float(Q[keep[k]][:, 1].max())] for k in range(len(cs))], np.float32)
            hs_k = B_k[:, 3] - B_k[:, 1]
            areas_k = np.maximum(1.0, (B_k[:, 2] - B_k[:, 0]) * hs_k)
            med_hk = float(np.median(hs_k))
            hi_idx = [m for m in range(len(cs)) if not bad[m] and float(cf0[m]) >= 0.85]
            if len(hi_idx) >= 2:
                for k in range(len(cs)):
                    if bad[k] or vert[k] or float(cf0[k]) >= 0.62 or hs_k[k] < 1.75 * med_hk:
                        continue
                    bx0, by0, bx1, by1 = B_k[k]
                    n_in = 0
                    for m in hi_idx:
                        if m == k or areas_k[m] >= 0.55 * areas_k[k]:
                            continue
                        iw = max(0.0, min(bx1, float(B_k[m, 2])) - max(bx0, float(B_k[m, 0])))
                        ih = max(0.0, min(by1, float(B_k[m, 3])) - max(by0, float(B_k[m, 1])))
                        if (iw * ih) >= 0.75 * float(areas_k[m]):
                            n_in += 1
                            if n_in >= 2:
                                bad[k] = True
                                break
        dup_drop = _dedup_after_main(Q, keep, P, rd0, cf0, vert, bad)
        if sec is None and self.second:
            _, need = self._select_second(cs, P, EX, rd0, cf0, raw1, margins, vert=vert, skip_mask=(bad | dup_drop))
            t = time.time(); r = self.second.run([cs[k] for k in need]) if need else ([], [], []); self.t[5] += time.time() - t
            sec = (list(rd0), list(cf0), [None] * len(cs))
            for j, k in enumerate(need): sec[0][k] = r[0][j]; sec[1][k] = r[1][j]; sec[2][k] = r[2][j]

        good = [k for k in range(len(cs)) if not bad[k] and not dup_drop[k]]; vf = lambda k, s_: fix_vertical(s_) if vert[k] and s_ else s_; rd = [vf(k, rd0[k]) for k in good]; cf = [cf0[k] for k in good]
        raw_cur = [raw1[k] for k in good]
        # A skipped second pass has no opinion, even if the work buffer copies main.
        r2 = [vf(k, sec[0][k]) if sec is not None and sec[2][k] is not None else None for k in good]
        tr = str.maketrans('O○×~□▲【】', '00X-口A[]') if self.loose else {}; same = lambda a, b: b is None or _nz(a).translate(tr) == _nz(b).translate(tr)
        pok = [None] * len(good); who = ["main"] * len(good)
        mc = [(lambda r: round(float(r[1][r[0] > 0].min()), 3) if (r[0] > 0).any() else 0.0)(raw1[k]) for k in good]
        sm = [None if b is None else round(_sim(_wn(r), _wn(b)), 3) for r, b in zip(rd, r2)]
        differ = (lambda r, b, s_: not same(r, b)) if self.flag_sim is None else (lambda r, b, s_: s_ is not None and s_ < self.flag_sim)
        if self.route and good:
            t = time.time(); todo = [j for j in range(len(good)) if sec[2][good[j]] is not None]
            if self.route_skip is not None: todo = [j for j in todo if not (_wn(rd[j]) == _wn(r2[j]) and (lambda r: bool((r[0] > 0).any()) and float(r[1][r[0] > 0].min()) >= self.route_skip)(raw1[good[j]]))]
            pv = np.ones(len(good), np.float32)
            if todo: pv[todo] = self.route.score([cs[good[j]] for j in todo], [raw1[good[j]] for j in todo], [sec[2][good[j]] for j in todo], [rd[j] for j in todo], [r2[j] for j in todo])
            self.nskip = getattr(self, "nskip", 0) + len(good) - len(todo); use = [j for j in range(len(good)) if pv[j] < self.route.tau]; pok = [round(float(v), 3) for v in pv]; self.nroute[0] += len(use); self.nroute[1] += len(good)
            if use:
                rh, ch, raw_h = self.route.hard.run([cs[good[j]] for j in use])
                for j, a, b, rw_h in zip(use, rh, ch, raw_h):
                    if not a:
                        continue
                    va = vf(good[j], a)
                    # 主・2人目がともに一致している箇所や、hardの確信度が主より有意に低い場合は不要な上書きを防ぐ
                    if va != rd[j] and (float(b) >= float(cf[j]) - 0.015 or float(pv[j]) < 0.25):
                        rd[j] = va; cf[j] = b; who[j] = "hard"; raw_cur[j] = rw_h
                        nb_h = rw_h[0] > 0
                        mc[j] = round(float(rw_h[1][nb_h].min()), 3) if nb_h.any() else 0.0
            self.t[6] += time.time() - t
        if self.rescore is not None and topks is not None and good:
            t_r = time.time()
            tk_good = [topks[k] if who[j] == "main" else None for j, k in enumerate(good)]
            rd = self.rescore.rescore_lines(rd, tk_good)
            self.t[6] += time.time() - t_r
        # INT8 主モデル(rescore後)と FP32 補完モデル(second)の純粋ニューラル確信度合議(全文または局所スパン統合)
        if sec is not None and good:
            for j, k in enumerate(good):
                if r2[j] and sec[2][k] is not None:
                    c_sec = float(sec[1][k])
                    rw_s = sec[2][k]
                    nb_s = rw_s[0] > 0
                    mc_sec = float(rw_s[1][nb_s].min()) if nb_s.any() else 0.0
                    recovered = _recover_gap(rd[j], raw_cur[j], cs[k], r2[j], rw_s) if (self.pol == "color" and not vert[k]) else None
                    if recovered is not None:
                        rd[j] = recovered; cf[j] = c_sec; who[j] = "second"; raw_cur[j] = rw_s
                        mc[j] = round(mc_sec, 3)
                    else:
                        arb = _arbitrate_fp32_second(rd[j], float(cf[j]), float(mc[j]), raw_cur[j], r2[j], c_sec, mc_sec, raw_sec=rw_s)
                        if arb is not None:
                            new_txt, new_cf, new_mc, used_full_sec = arb
                            rd[j] = new_txt; cf[j] = new_cf; who[j] = "second"; mc[j] = round(new_mc, 3)
                            if used_full_sec:
                                raw_cur[j] = rw_s
        if self.code is not None and good:
            t_c = time.time()
            code_idx = []
            span_jobs = []
            for j, k in enumerate(good):
                if who[j] not in ("main", "hard", "second") or vert[k]:
                    continue
                if self.code.eligible(rd[j], mc[j]) and "/" not in rd[j] and ":" not in rd[j]:
                    code_idx.append(j)
                elif not all(c in self.code.span_set for c in rd[j]):
                    for a_i, b_i, sub_s, probs_s, pad_crop in self.code.extract_subspans(rd[j], raw_cur[j], cs[k]):
                        span_jobs.append((j, a_i, b_i, sub_s, probs_s, pad_crop))
            all_crops = [cs[good[j]] for j in code_idx] + [x[5] for x in span_jobs]
            if all_crops:
                ct, cc, craw = self.code.run_with_raw(all_crops)
                n_full = len(code_idx)
                for j, a, b, rw_c in zip(code_idx, ct[:n_full], cc[:n_full], craw[:n_full]):
                    base_s = rd[j].strip()
                    code_s = (a or "").strip()
                    if not code_s:
                        continue
                    if len(base_s) <= 2 or len(code_s) <= 2:
                        if float(b) < 0.82 or not any(c.isalnum() for c in code_s):
                            continue
                        if not all(
                            c in self.code.char_set and ((c.isascii() and (c.isalnum() or c in "-_#./:%$+,")) or c in base_s)
                            for c in code_s
                        ):
                            continue
                    has_a = any(c.isascii() and c.isalpha() for c in rd[j])
                    if float(b) >= (cf[j] - 0.02 if has_a else cf[j] + 0.005):
                        if "," in rd[j] and "." in a and rd[j].replace(",", ".") == a:
                            continue
                        if "¥" in rd[j] and "¥" not in a and len(a) == len(rd[j]):
                            continue
                        rd[j] = a; cf[j] = float(b); who[j] = "code"; raw_cur[j] = rw_c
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
        out = []
        det_icons = []
        G_st, R_st = st.get("G"), st.get("R")
        for k in range(len(cs)):
            if not bad[k] or vert[k] or cs[k].shape[1] > 240 or not len(IC[k]):
                continue
            qb_b = Q[keep[k]]
            bw_b = float(qb_b[:, 0].max() - qb_b[:, 0].min())
            bh_b = float(qb_b[:, 1].max() - qb_b[:, 1].min())
            if bh_b < 10.0 or not (0.35 <= bw_b / max(bh_b, 1.0) <= 6.5):
                continue
            if G_st is not None and R_st is not None and not _crop_has_real_contrast(G_st, R_st[keep[k]], 48.0):
                continue
            sp_b = _extract_icon_spans(cs[k], IC[k])
            if sp_b and sum(px1 - px0 for px0, px1, _, _ in sp_b) >= 0.50 * cs[k].shape[1]:
                pk_b = max(pk for _, _, pk, _ in sp_b)
                if pk_b >= 0.92:
                    det_icons.append({"box": [[round(float(v), 1) for v in p] for p in qb_b], "p_icon": round(pk_b, 3)})

        dropped_boxes = [[[round(float(v), 1) for v in p] for p in Q[keep[k]]] for k in range(len(cs)) if bad[k]]
        color_cells_st = st.get("color_cells")
        if self.glyph is not None and good:
            t_g = time.time()
            sec_actual = [
                r2[j] if (sec is not None and sec[2][good[j]] is not None) else None
                for j in range(len(good))
            ]
            b_hs = [float(np.linalg.norm(R_st[keep[k]][3] - R_st[keep[k]][0])) if R_st is not None else 24.0 for k in good]
            rd = self.glyph.verify_page_lines(
                rd,
                raw_cur,
                [cs[k] for k in good],
                sec_texts=sec_actual,
                vert_flags=[vert[k] for k in good],
                box_heights=b_hs,
            )
            self.t[6] += time.time() - t_g
        for k, rw_u, r, c, b, po, wh, m, sv in zip(good, raw_cur, rd, cf, r2, pok, who, mc, sm):
            qb_line = [[round(float(v), 1) for v in p] for p in Q[keep[k]]]
            if self.pol == "color" and wh == "main" and sec is not None and sec[2][k] is not None and not vert[k]:
                r = _mask_disagreement(r, rw_u, b, sec[2][k])
            cell_text = bool(
                color_cells_st is not None
                and k < len(color_cells_st)
                and color_cells_st[k]
                and len(r) == 1
                and float(c) >= 0.97
                and "一" <= r <= "鿿"
                and r not in _ICON_SHAPE_ALIASES
            )
            kind_ic, txt_u, has_unk, unk_sp, p_ic = resolve_icon_line(
                r, rw_u, cs[k], np.zeros(0, np.float32) if cell_text else IC[k], is_hand=bool(EX[k, 0] >= self.p_hand), chk=self.chk
            )
            if kind_ic == "icon_only":
                det_icons.append({"box": qb_line, "p_icon": round(float(p_ic), 3)})
                dropped_boxes.append(qb_line)
                continue
            if not txt_u:
                continue
            if vert[k] and sum(not v_f for v_f in vert) >= 2:
                min_v_cf = 0.85 if len(txt_u.strip()) <= 2 else 0.76
                if float(c) < min_v_cf or float(1.0 - P[k, 2]) < 0.45:
                    dropped_boxes.append(qb_line)
                    continue
            if not self.chk.filter(txt_u, float(c), float(1.0 - P[k, 2]), has_unk=has_unk, drop=self.drop, drop_conf=self.drop_conf, strict_short=len(IC[k]) > 0):
                dropped_boxes.append(qb_line)
                continue
            out.append({
                "box": qb_line, "text": txt_u, "conf": round(float(c), 3), "p_text": round(float(1 - P[k, 2]), 3),
                "src": "det", "kind": "手書き" if EX[k, 0] >= self.p_hand else "印字",
                "script": ("日本語", "英数字", "その他")[int(EX[k, 1:].argmax())],
                "check": bool(c < self.flag_conf or differ(txt_u, b, sv) or EX[k, 0] >= self.p_hand or EX[k, 3] >= 0.5 or has_unk),
                "has_unknown": has_unk, "unknown_spans": unk_sp,
                "p_ok": po, "reader": wh, "agree": None if b is None else bool(same(txt_u, b)), "sim": sv, "min_conf": m, "diff": diff_spans(txt_u, b, tr), "vert": vert[k],
            })
            if self.capture_evidence:
                from field_audit.evidence import ctc_trace
                out[-1]["ctc"] = ctc_trace(raw1[k], self.read.chars, topks[k] if topks else None, b)
        info["dropped"] = dropped_boxes
        all_icons = det_icons + rec_icons
        if fseal is not None and "seals" not in info:
            info["seals"], info["t_seal"] = fseal.result()
        elif st.get("seal_fn") is not None and "seals" not in info:
            info["seals"], info["t_seal"] = st["seal_fn"]()
        rec = _filter_dup_rec(out, rec)
        all_out = _dedup_output_lines(out + rec)
        if info.get("seals"):
            all_out = _filter_seal_noise_lines(all_out, info["seals"])
            all_icons = _filter_seal_overlap_items(all_icons, info["seals"])
        info["icons"] = _filter_line_overlap_icons(all_icons, all_out)
        try:
            from page_pool import reading_order, rot_pts
            rot_k = (1 if st.get("side") else 0) + (2 if st.get("up") else 0)
            if rot_k == 0:
                all_out = reading_order(all_out)
            elif all_out:
                W_orig = max(int(max(p[0] for o in all_out for p in o["box"])) + 1, 1)
                H_orig = max(int(max(p[1] for o in all_out for p in o["box"])) + 1, 1)
                tmp = [{"box": rot_pts(o["box"], rot_k, W_orig, H_orig).tolist(), "vert": o.get("vert", False), "_orig": o} for o in all_out]
                all_out = [x["_orig"] for x in reading_order(tmp)]
        except Exception:
            pass
        info["quality"] = page_quality(all_out, self.profile["quality"])
        return all_out

    def _run(self, bgr, info, seal=None, on_orient=None, det_limit=None, seal_bgr=None, work_g_ready=None):
        info = {} if info is None else info
        st = self._run_stage1(bgr, info, seal=seal, on_orient=on_orient, defer_second=False, det_limit=det_limit, seal_bgr=seal_bgr, work_g_ready=work_g_ready)
        return self._run_stage2(st, info)


def _filter_line_overlap_icons(icons, lines):
    """確定テキスト行と重複するアイコン単独誤検出候補を除外する。"""
    if not icons or not lines:
        return icons
    l_boxes = []
    for o in lines:
        if not (o.get("text") or "").strip():
            continue
        q = o.get("box")
        if not q or len(q) < 4:
            continue
        xs = [float(p[0]) for p in q]
        ys = [float(p[1]) for p in q]
        lx0, ly0, lx1, ly1 = min(xs), min(ys), max(xs), max(ys)
        l_boxes.append((lx0, ly0, lx1, ly1, max(1.0, (lx1 - lx0) * (ly1 - ly0))))
    if not l_boxes:
        return icons
    kept = []
    for ic in icons:
        q = ic.get("box")
        if not q or len(q) < 4:
            continue
        xs = [float(p[0]) for p in q]
        ys = [float(p[1]) for p in q]
        ix0, iy0, ix1, iy1 = min(xs), min(ys), max(xs), max(ys)
        ia = max(1.0, (ix1 - ix0) * (iy1 - iy0))
        if not any(
            (max(0.0, min(ix1, lx1) - max(ix0, lx0)) * max(0.0, min(iy1, ly1) - max(iy0, ly0))) / min(ia, la) >= 0.55
            for lx0, ly0, lx1, ly1, la in l_boxes
        ):
            kept.append(ic)
    return kept


def _is_red_decoy_crop(crop_bgr):
    """ベタ塗りの赤棒グラフ・円グラフ・赤ベタ丸ロゴや、中が空洞の手書き赤丸を幾何・形態学特徴で棄却する。
    本物の印影(細線の文字画で構成されるため 11×11 収縮でコアが消滅し、かつ内部に文字画密度を持つ)は一切棄却しない。"""
    c = cv2.resize(crop_bgr, (128, 128), interpolation=cv2.INTER_AREA) if crop_bgr.shape[:2] != (128, 128) else crop_bgr
    b = c[:, :, 0].astype(np.int16); g = c[:, :, 1].astype(np.int16); r = c[:, :, 2].astype(np.int16)
    red = ((r - g >= 24) & (r - b >= 18) & (r >= 75)).astype(np.uint8)
    n_red = int(red.sum())
    if n_red < 160:
        return False
    # (1) ベタ塗り図形(赤棒グラフ・円グラフ・ベタ丸白抜きロゴ): 11×11 収縮後も赤画素の 18.5% 以上が塊として残存
    er = cv2.erode(red, np.ones((11, 11), np.uint8))
    if int(er.sum()) >= int(0.185 * n_red) and n_red >= int(0.055 * 128 * 128):
        return True
    # (2) 中身が空っぽの手書き赤丸・赤枠: 中心 48% 領域の赤画素比率が外周リングに対して極端に低い
    ys, xs = np.nonzero(red)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    if bw >= 36 and bh >= 36:
        ix0, ix1 = x0 + int(0.26 * bw), x1 - int(0.26 * bw)
        iy0, iy1 = y0 + int(0.26 * bh), y1 - int(0.26 * bh)
        if ix1 > ix0 and iy1 > iy0:
            inner_n = int(red[iy0:iy1, ix0:ix1].sum())
            if inner_n / float(max(n_red, 1)) < 0.032:
                return True
    return False


def _edge_wariin_crop(crop_bgr, box, W, H):
    """ページ外周端に接する半欠け割印候補について、端側へ鏡像反転した検証用正方形画像を生成する。"""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    touch_l = x0 <= 4 and bw < 0.85 * bh
    touch_r = x1 >= W - 4 and bw < 0.85 * bh
    touch_t = y0 <= 4 and bh < 0.85 * bw
    touch_b = y1 >= H - 4 and bh < 0.85 * bw
    if not (touch_l or touch_r or touch_t or touch_b):
        return None
    h_c, w_c = crop_bgr.shape[:2]
    out = crop_bgr.copy()
    if touch_l:
        out[:, :w_c // 2] = out[:, w_c - 1:w_c - 1 - w_c // 2:-1]
    elif touch_r:
        out[:, w_c - w_c // 2:] = out[:, w_c // 2 - 1::-1]
    elif touch_t:
        out[:h_c // 2, :] = out[h_c - 1:h_c - 1 - h_c // 2:-1, :]
    elif touch_b:
        out[h_c - h_c // 2:, :] = out[h_c // 2 - 1::-1, :]
    return out


class SealChecker:
    """切り出した押印の候補(SealPipe の出力)に、「本当に印影か」の確率 p_seal を付ける。"""
    def __init__(self, onnx, threads=4):
        self.more = [SealChecker(f, threads) for f in onnx[1:]] if isinstance(onnx, (list, tuple)) else []; onnx = onnx[0] if isinstance(onnx, (list, tuple)) else onnx
        self._fsize = os.path.getsize(onnx) if os.path.exists(onnx) else 0
        so = ort_opts(threads, arena=True); self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); r = self.sess.get_inputs()[0].shape[2]; self.res = r if isinstance(r, int) else 128

    def _prep_batch(self, items, src_key="crop"):
        if src_key == "crop" and self.res == 128 and all("_c128" in o for o in items):
            arr = np.stack([o["_c128"] for o in items])
        else:
            arr = np.stack([cv2.cvtColor(cv2.resize(o[src_key], (self.res, self.res), interpolation=cv2.INTER_AREA if o[src_key].shape[0] >= self.res else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB) for o in items])
        return arr.transpose(0, 3, 1, 2).astype(np.float32) * np.float32(1.0 / 255.0)

    def _run_one_model(self, items, cache):
        if self.res not in cache:
            cache[self.res] = self._prep_batch(items)
        return np.asarray(self.sess.run(None, {"image": cache[self.res]})[0], np.float32).reshape(-1)

    def score_crops(self, crops_bgr, min_targets=None):
        if not crops_bgr:
            return np.zeros(0, np.float32)
        tmp = [{"crop": c} for c in crops_bgr]
        self(tmp, min_targets=min_targets)
        return np.array([o["p_seal"] for o in tmp], np.float32)

    def __call__(self, items, _cache=None, min_targets=None):
        if not items: return items
        if not self.more:
            cache = {} if _cache is None else _cache
            p = self._run_one_model(items, cache)
            for o, v in zip(items, p): o["p_seal"] = round(float(v), 3)
            return items
        models = sorted([self] + list(self.more), key=lambda m: (m._fsize, m.res))
        M = len(models)
        n = len(items)
        cache0 = {}
        p0 = models[0]._run_one_model(items, cache0)
        acc = p0.copy()
        alive = []
        for i in range(n):
            v0 = float(p0[i])
            if v0 < 0.015 or v0 >= 0.965:
                acc[i] = v0 * float(M)
                continue
            if min_targets is not None and float(acc[i]) + (M - 1) * 1.0 <= M * float(min_targets[i]):
                continue
            alive.append(i)
        for step, mdl in enumerate(models[1:], start=2):
            if not alive:
                break
            if len(alive) == n and mdl.res in cache0:
                pj = np.asarray(mdl.sess.run(None, {"image": cache0[mdl.res]})[0], np.float32).reshape(-1)
                acc += pj
            else:
                sub_items = [items[i] for i in alive]
                pj = mdl._run_one_model(sub_items, {})
                for idx_a, val in zip(alive, pj):
                    acc[idx_a] += val
            if min_targets is not None and step < M:
                rem = M - step
                alive = [i for i in alive if float(acc[i]) + rem * 1.0 > M * float(min_targets[i])]
        p_mean = acc / float(M)
        for o, v in zip(items, p_mean): o["p_seal"] = round(float(v), 3)
        return items


class SealPlus:
    """ページ画像 → 押印の候補(確率 0.2 以上)。sure = True は、確かめるモデルの確率が P_SURE 以上(確実)。"""
    P_SURE = 0.5; P_CAND = 0.2; LONG = 1320; STRONG = 0.0

    def __init__(self, s1, s2, s3, threads=4, profile=None):
        from seal_pipe import SealPipe
        import domain as _prof
        S = _prof.load(profile)["seal"]; self.P_SURE, self.P_CAND, self.LONG = S["p_sure"], S["p_cand"], S["long_side"]
        here = os.path.dirname(os.path.abspath(__file__)); mp = lambda q: q if os.path.isabs(q) else os.path.join(here, q)
        if S.get("models"):
            m = S["models"]
            s3 = [mp(q) for q in m] if isinstance(m, (list, tuple)) else mp(m)
        self.models = list(s3) if isinstance(s3, (list, tuple)) else [s3]
        self.pipe = SealPipe(s1, s2, threads, keep=0, long_side=self.LONG, clean=False); self.chk = SealChecker(s3, threads)

    @staticmethod
    def _is_closed_square_kakuin(crop_bgr):
        """有彩色(朱・青・紫)の閉じた正方形状外枠(縦横比 0.80〜1.25)と内部印文を併せ持つ角印かを幾何判定する。
        横長の『重要・社外秘』赤枠(縦横比 > 1.5)やベタ塗り図表・空丸はすべて除外される。"""
        from seal_pipe import _seal_chroma_masks
        c = cv2.resize(crop_bgr, (128, 128), interpolation=cv2.INTER_AREA) if crop_bgr.shape[:2] != (128, 128) else crop_bgr
        rgb_i = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.int16)
        r_m, b_m, p_m, _ = _seal_chroma_masks(rgb_i)
        ch = (r_m | b_m | p_m).astype(np.uint8)
        if int(ch.sum()) < 180:
            return False
        ch_d = cv2.dilate(ch, np.ones((3, 3), np.uint8))
        ys_all, xs_all = np.nonzero(ch_d)
        if len(xs_all) < 60:
            return False
        h_runs = np.where(ch_d.mean(1) >= 0.34)[0]
        v_runs = np.where(ch_d.mean(0) >= 0.34)[0]
        if len(h_runs) < 2 or len(v_runs) < 2:
            return False
        fy0, fy1 = int(h_runs[0]), int(h_runs[-1]) + 1
        fx0, fx1 = int(v_runs[0]), int(v_runs[-1]) + 1
        fw, fh = fx1 - fx0, fy1 - fy0
        if fw < 44 or fh < 44 or not (0.80 <= fw / float(fh) <= 1.25):
            return False
        top_c = float(ch_d[fy0:min(128, fy0 + 6), fx0:fx1].max(0).mean())
        bot_c = float(ch_d[max(0, fy1 - 6):fy1, fx0:fx1].max(0).mean())
        lft_c = float(ch_d[fy0:fy1, fx0:min(128, fx0 + 6)].max(1).mean())
        rgt_c = float(ch_d[fy0:fy1, max(0, fx1 - 6):fx1].max(1).mean())
        if min(top_c, bot_c, lft_c, rgt_c) < 0.72:
            return False
        ix0, ix1 = fx0 + int(0.20 * fw), fx1 - int(0.20 * fw)
        iy0, iy1 = fy0 + int(0.20 * fh), fy1 - int(0.20 * fh)
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        inner_d = float(ch[iy0:iy1, ix0:ix1].mean())
        return 0.045 <= inner_d <= 0.58

    def __call__(self, bgr):
        from seal_pipe import boost_faint_vermilion
        H, W = bgr.shape[:2]
        raw_items = [o for o in self.pipe(bgr) if not _is_red_decoy_crop(o["crop"])]
        if not raw_items:
            return []
        self.chk(raw_items)

        recheck_idx = []
        recheck_crops = []
        for idx, o in enumerate(raw_items):
            if o["p_seal"] >= self.P_SURE:
                continue
            boosted = boost_faint_vermilion(o["crop"])
            if boosted is not o["crop"]:
                recheck_idx.append(idx); recheck_crops.append(boosted)
            bx_w = o["box"][2] - o["box"][0]; bx_h = o["box"][3] - o["box"][1]
            wari = _edge_wariin_crop(boosted, o["box"], W, H) if (o.get("is_chroma") and max(bx_w, bx_h) <= int(0.18 * max(W, H))) else None
            if wari is not None:
                recheck_idx.append(idx); recheck_crops.append(wari)
            if o.get("orig_side", 999) <= 108 and (o["p_seal"] >= 0.08 or (o.get("is_chroma") and o["p_seal"] >= 0.025)):
                c128 = cv2.resize(o["crop"], (128, 128), interpolation=cv2.INTER_CUBIC)
                bl = cv2.GaussianBlur(c128, (0, 0), 1.6)
                recheck_idx.append(idx); recheck_crops.append(cv2.addWeighted(c128, 1.95, bl, -0.95, 0))
        if recheck_crops:
            min_t = [max(self.P_CAND, raw_items[idx]["p_seal"]) for idx in recheck_idx]
            p_alt = self.chk.score_crops(recheck_crops, min_targets=min_t)
            for idx, pv in zip(recheck_idx, p_alt):
                if float(pv) > raw_items[idx]["p_seal"]:
                    raw_items[idx]["p_seal"] = round(float(pv), 3)

        for o in raw_items:
            o["_kakuin"] = bool(o.get("is_chroma") and o["p_seal"] >= 0.18 and self._is_closed_square_kakuin(o["crop"]))
        out = [o for o in raw_items if (o["p_seal"] >= self.P_CAND or o["_kakuin"] or (o.get("is_chroma") and o.get("orig_side", 999) <= 68 and o["score"] >= 0.88))]
        out.sort(key=lambda o: (o["p_seal"] >= self.P_SURE or o["_kakuin"], o["p_seal"], o["score"]), reverse=True)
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
                if inter / (aa + ab - inter) > 0.50 or (inter / aa > 0.78 and ab <= 3.2 * aa):
                    drop = True
                    break
            if not drop:
                kept.append(o)
        self.pipe.clean_items(kept)
        out = [o for o in kept if o["strong"] >= self.STRONG] if self.STRONG > 0 else kept
        final_out = []
        for o in out:
            kakuin_ok = o.pop("_kakuin", False)
            st_v = float(o.get("strong", 0.0))
            sc_v = float(o["score"])
            ps_v = float(o["p_seal"])
            mono_sure = (sc_v >= 0.80 and st_v >= 0.020 and ps_v >= 0.68)
            small_chroma_sure = bool(o.get("is_chroma") and (
                (sc_v >= 0.58 and st_v >= 0.042 and ps_v >= 0.55)
                or (o.get("orig_side", 999) <= 68 and sc_v >= 0.88 and st_v >= 0.055)
            ))
            if kakuin_ok and ps_v < 0.80:
                o["p_seal"] = round(max(ps_v, 0.82), 3)
            elif small_chroma_sure and ps_v < self.P_CAND:
                o["p_seal"] = round(max(ps_v, 0.55), 3)
            if o["p_seal"] < self.P_CAND and not small_chroma_sure and not kakuin_ok:
                continue
            o["sure"] = bool(o["p_seal"] >= self.P_SURE or mono_sure or small_chroma_sure or kakuin_ok)
            final_out.append(o)
        return final_out

    def oriented(self, bgr, side=False, up=False):
        t = time.time(); H, W = bgr.shape[:2]; k = (1 if side else 0) + (2 if up else 0); out = self(np.ascontiguousarray(np.rot90(bgr, k)) if k else bgr)
        for o in out:
            b = list(o["box"])
            for j in range(k, 0, -1): Wp = W if (j - 1) % 2 == 0 else H; b = [Wp - b[3], b[0], Wp - b[1], b[2]]
            o["box"] = [int(v) for v in b]
        return out, time.time() - t


if __name__ == "__main__":
    pipe = OcrPlus(*sys.argv[1:4])
    for f in sys.argv[4:]:
        info = {}; t = time.time(); res = pipe(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), info); print(f"== {f}: {len(res)} 行(うち読み足し {sum(o['src'] == 'rec' for o in res)}、落とした行 {len(info['dropped'])})、{time.time() - t:.2f} 秒、向き: 横倒し {info['side']} 上下逆 {info['up']}")
        json.dump(res, open(f.rsplit(".", 1)[0] + ".ocr.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("内訳(秒): 検出 %.2f, 切り抜き %.2f, 行の確認 %.2f, 読み取り %.2f, 抽出漏れの確認 %.2f, 2 人目の読み %.2f" % tuple(pipe.t))
