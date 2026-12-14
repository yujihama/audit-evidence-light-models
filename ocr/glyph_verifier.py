"""Page-batched single-character open-set glyph verification (INT8 ONNX + 8x8 ink shape references).

Operates directly on normalized 32px line crops (works on color, tinted, JPEG, and proportional text)
and runs a single page-level ONNX batch over suspect lines only.
"""
import numpy as np
import onnxruntime as ort
import glyph_shapes
from ocr_pipe import ort_opts


def resize_u8(a, w, h):
    """Deterministic bilinear resize matching Rust glyph_verifier::resize_u8 bit-for-bit."""
    def axis(n, m):
        f = (np.arange(m, dtype=np.float32) + np.float32(0.5)) * np.float32(n / m) - np.float32(0.5)
        base = np.floor(f).astype(np.int32)
        return np.clip(base, 0, n - 1), np.clip(base + 1, 0, n - 1), (f - base).astype(np.float32)

    x, u, fx = axis(a.shape[1], w)
    y, v, fy = axis(a.shape[0], h)
    af = a.astype(np.float32)
    tmp = af[:, x] * (np.float32(1.0) - fx) + af[:, u] * fx
    out = tmp[y] * (np.float32(1.0) - fy[:, None]) + tmp[v] * fy[:, None] + np.float32(0.5)
    return np.clip(out, 0, 255).astype(np.uint8)


def _hist_quantile_u8(a, q_num, q_den=100):
    """Exact 256-bin uint8 quantile matching Rust without float sorting."""
    hist = np.bincount(a.ravel(), minlength=256)
    target = (int(a.size) * q_num + q_den - 1) // q_den
    acc = 0
    for val in range(256):
        acc += int(hist[val])
        if acc >= target:
            return val
    return 255


def segment_glyph_tiles(crop):
    """Segment a 32px-tall grayscale line crop into isolated glyph tiles [24, 24] by column ink valleys."""
    if crop is None or crop.ndim != 2 or crop.shape[0] != 32 or crop.shape[1] < 36:
        return None
    p85 = _hist_quantile_u8(crop, 85, 100)
    if p85 < 170:
        return None
    thr = min(185, max(60, p85 - 40))
    ink = crop < thr
    col_cnt = ink.sum(axis=0)
    n_w = int(crop.shape[1])
    runs = []
    x = 0
    while x < n_w:
        if col_cnt[x] == 0:
            x += 1
            continue
        x0 = x
        while x < n_w and col_cnt[x] > 0:
            x += 1
        runs.append([x0, x])
    if not runs:
        return None

    # Split touching multi-glyph runs (>= 34px) at deep internal ink valleys (<= 2px)
    split_runs = []
    for x0, x1 in runs:
        cur = x0
        while x1 - cur >= 34:
            lo = cur + 11
            hi = min(x1 - 11, cur + 30)
            if hi <= lo:
                break
            sub = col_cnt[lo:hi]
            k = int(np.argmin(sub))
            if int(sub[k]) <= 2:
                cut = lo + k
                split_runs.append([cur, cut])
                cur = cut + 1
            else:
                break
        if x1 > cur:
            split_runs.append([cur, x1])

    # Merge split left/right radicals separated by <= 2px whitespace when combined width <= 24px
    merged = []
    for x0, x1 in split_runs:
        if merged and (x0 - merged[-1][1]) <= 2 and (x1 - merged[-1][0]) <= 24:
            merged[-1][1] = x1
        else:
            merged.append([x0, x1])

    out = []
    for x0, x1 in merged:
        sub_ink = ink[:, x0:x1]
        yy, xx = np.nonzero(sub_ink)
        if not len(xx):
            continue
        y0, y1 = int(yy.min()), int(yy.max()) + 1
        xa, xb = x0 + int(xx.min()), x0 + int(xx.max()) + 1
        h, w = y1 - y0, xb - xa
        if max(h, w) < 3:
            continue
        d = max(18, h, w)
        patch = crop[y0:y1, xa:xb]
        if p85 < 245:
            patch = np.clip((patch.astype(np.int32) * 255 + (p85 // 2)) // p85, 0, 255).astype(np.uint8)
        nh = max(1, (h * 22 + d // 2) // d)
        nw = max(1, (w * 22 + d // 2) // d)
        ty, tx = (24 - nh) // 2, (24 - nw) // 2
        tile = np.zeros((24, 24), dtype=np.uint8)
        tile[ty : ty + nh, tx : tx + nw] = 255 - resize_u8(patch, nw, nh)
        out.append((x0, x1, h, tile, crop[:, x0:x1]))
    return out if out else None


def _is_protected_char(text, i, cprob=1.0):
    ch = text[i]
    if ch.isspace() or ch.isdigit() or ("０" <= ch <= "９") or ch == "□":
        return True
    if ch in "○●◎△▲▽▼◇◆☆★" or ("\u2460" <= ch <= "\u2473"):
        return cprob >= 0.65
    if ch == "※":
        return cprob >= 0.96
    if ch in "・、。，．：；？！ー―─〜～（）「」『』【】［］〈〉《》±×÷〒¥￥":
        return cprob >= 0.55
    if ("\u3041" <= ch <= "\u3096") or ("\u30a1" <= ch <= "\u30fa"):
        if cprob >= 0.78:
            return True
    if ch.isascii():
        if not ch.isalpha():
            return True
        if cprob >= 0.92:
            return True
        # Protect genuine multi-char ASCII/code tokens (e.g. CTL-01, SHA, PDF),
        # while allowing low-conf 1-2 letter ASCII hallucinations inside CJK (e.g. Cyrillic ДЖ -> KL) to be checked by CNN
        a, b = i, i + 1
        while a > 0 and text[a - 1].isascii() and (text[a - 1].isalnum() or text[a - 1] in "-_#."):
            a -= 1
        while b < len(text) and text[b].isascii() and (text[b].isalnum() or text[b] in "-_#."):
            b += 1
        span = text[a:b]
        if len(span) >= 3 or any(c.isdigit() or c in "-_#" for c in span):
            return True
    return False


def _anchor_match(ch, cprob, cnn_ch, cnn_prob, slice_u8):
    if ch == cnn_ch and cnn_prob >= 0.55:
        return True
    if ch in ":：・=-+/.,()（）「」" and cprob >= 0.85:
        return True
    if cprob >= 0.985 and ch in glyph_shapes.references():
        sig = glyph_shapes.signature(slice_u8)
        if sig is not None and glyph_shapes.similarity(ch, sig) >= 0.78:
            return True
    return False


class GlyphVerifier:
    """INT8 single-character open-set verifier with page-level batching."""

    def __init__(self, onnx_path, chars, threads=4):
        self.sess = ort.InferenceSession(onnx_path, ort_opts(max(1, min(threads, 4)), arena=True), providers=["CPUExecutionProvider"])
        self.chars = chars

    def verify_page_lines(self, texts, raws, crops, sec_texts=None, vert_flags=None, box_heights=None):
        """Inspect suspect lines in a single batched ONNX call and mark verified OOV slots with '□'."""
        if not texts:
            return texts
        jobs = []
        all_tiles = []
        refs = glyph_shapes.references()
        for idx, (txt, rw, cr) in enumerate(zip(texts, raws, crops)):
            if not txt or len(txt) < 3 or len(txt) > 32 or "□" in txt or txt.isascii():
                continue
            if vert_flags is not None and vert_flags[idx]:
                continue
            if box_heights is not None and box_heights[idx] < 18.0:
                continue
            if sum("\u3040" <= c <= "\u9fff" for c in txt) < 2:
                continue
            probs = _ctc_char_probs(rw, len(txt))
            if probs is None:
                continue
            sec_t = sec_texts[idx] if (sec_texts is not None and idx < len(sec_texts)) else None
            disagreed = sec_t is not None and sec_t != txt
            min_p = min(probs)
            # 2モデル不一致が無く全文字 cprob >= 0.975 なら後段のどのOOV置換条件も数学的に発火しないため分割・CNN推論を即スキップ
            if (not disagreed) and min_p >= 0.975:
                continue
            # 保護対象外の文字に (disagreed または cprob < 0.975) の候補が1文字も無ければ n==m / n!=m いずれも絶対に置換されないため即スキップ
            if not any((not _is_protected_char(txt, i_c, probs[i_c])) and (disagreed or probs[i_c] < 0.975) for i_c in range(len(txt))):
                continue
            segs = segment_glyph_tiles(cr)
            if segs is None or abs(len(segs) - len(txt)) > 4 or len(segs) < 3:
                continue
            if len(segs) != len(txt):
                # n != m 分岐は prefix>=2, suffix>=1, 中間>=1 (計4要素以上) かつ保護対象外で cprob < 0.95 の文字が必須
                if min(len(txt), len(segs)) < 4 or not any((not _is_protected_char(txt, i_c, probs[i_c])) and probs[i_c] < 0.95 for i_c in range(len(txt))):
                    continue
            # 0.94 <= min_p < 0.975 かつ不一致なしの場合、n==m で形状類似度 sim < 0.68 の文字スロットが存在しない限り発火し得ないため ONNX 推論前に厳密除外
            if (not disagreed) and min_p >= 0.94:
                if len(segs) != len(txt):
                    if min_p >= 0.96:
                        continue
                else:
                    med_sw_pre = float(np.median([s[1] - s[0] for s in segs]))
                    need_cnn = False
                    for i_c, ch_c in enumerate(txt):
                        if probs[i_c] >= 0.975 or _is_protected_char(txt, i_c, probs[i_c]):
                            continue
                        if int(segs[i_c][2]) < 10 or (("\u4e00" <= ch_c <= "\u9fff") and float(segs[i_c][1] - segs[i_c][0]) < 0.52 * med_sw_pre):
                            continue
                        if (sec_t is not None) and len(sec_t) == len(txt) and sec_t[i_c] == ch_c and probs[i_c] >= 0.85:
                            continue
                        sig_c = glyph_shapes.signature(segs[i_c][4]) if ch_c in refs else None
                        sim_c = glyph_shapes.similarity(ch_c, sig_c) if sig_c is not None else -1.0
                        if 0.0 <= sim_c < 0.68:
                            need_cnn = True
                            break
                    if not need_cnn:
                        continue
            t0 = len(all_tiles)
            for s_item in segs:
                all_tiles.append(s_item[3])
            jobs.append((idx, txt, probs, sec_t, segs, t0, len(all_tiles)))

        if not all_tiles:
            return texts

        x_in = np.stack(all_tiles, axis=0)[:, None].astype(np.float32) * np.float32(1.0 / 255.0)
        logits = self.sess.run(None, {"image": x_in})[0]
        mx = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - mx)
        probs_all = ex / ex.sum(axis=1, keepdims=True)
        peaks_all = logits.argmax(axis=1)

        out_texts = list(texts)
        for idx, txt, cprobs, sec_t, segs, t0, t1 in jobs:
            n = len(txt)
            m = len(segs)
            l_sub = logits[t0:t1]
            p_sub = probs_all[t0:t1]
            k_sub = peaks_all[t0:t1]
            cnn_chars = ["□" if int(k) == 0 else self.chars[int(k) - 1] for k in k_sub]
            cnn_top_p = [float(p_sub[i, int(k_sub[i])]) for i in range(m)]
            cnn_unk_p = [float(p_sub[i, 0]) for i in range(m)]

            if n == m:
                anchors_arr = [
                    _anchor_match(txt[i], cprobs[i], cnn_chars[i], cnn_top_p[i], segs[i][4])
                    for i in range(n)
                ]
                if sum(anchors_arr) < max(2, (n + 1) // 2):
                    continue
                med_sw = float(np.median([s[1] - s[0] for s in segs]))
                chars_mut = list(txt)
                changed = False
                for i in range(n):
                    if _is_protected_char(txt, i, cprobs[i]):
                        continue
                    ch = txt[i]
                    seg_w = float(segs[i][1] - segs[i][0])
                    seg_h = int(segs[i][2])
                    # Thin horizontal strokes (e.g. '一' with h < 10) or narrow split radicals (< 52% median width) are never OOV kanji
                    if seg_h < 10 or (("\u4e00" <= ch <= "\u9fff") and seg_w < 0.52 * med_sw):
                        continue
                    dis_i = (sec_t is not None) and (len(sec_t) != n or sec_t[i] != ch)
                    # If both main and second readers ran and agreed on ch with solid confidence, never override to OOV
                    if (sec_t is not None) and (not dis_i) and cprobs[i] >= 0.85:
                        continue
                    # Require at least one immediate neighbor to be a verified anchor or already high-prob OOV candidate
                    left_ok = (i == 0) or anchors_arr[i - 1] or (cnn_unk_p[i - 1] >= 0.95)
                    right_ok = (i + 1 == n) or anchors_arr[i + 1] or (cnn_unk_p[i + 1] >= 0.95)
                    if not (left_ok and right_ok):
                        continue
                    sig = glyph_shapes.signature(segs[i][4]) if ch in glyph_shapes.references() else None
                    sim = glyph_shapes.similarity(ch, sig) if sig is not None else -1.0
                    # Strong unknown signal from single-char CNN backed by disagreement, low CTC prob, or clear shape mismatch
                    if cnn_unk_p[i] >= 0.95 and (
                        dis_i
                        or cprobs[i] < 0.92
                        or (cprobs[i] < 0.975 and 0.0 <= sim < 0.68)
                    ):
                        if not (cprobs[i] >= 0.990 and sim >= 0.78):
                            chars_mut[i] = "□"
                            changed = True
                            continue
                    # Ambiguous OOV kanji (e.g. 𠮷 -> 告/吉) where CNN disagrees with CTC and CTC is weak
                    gap_u = float(l_sub[i, int(k_sub[i])] - l_sub[i, 0])
                    if (
                        cnn_chars[i] != ch
                        and cnn_chars[i] != "□"
                        and cnn_top_p[i] < 0.90
                        and gap_u < 3.0
                        and cprobs[i] < 0.94
                        and (dis_i or (0.0 <= sim < 0.74))
                    ):
                        chars_mut[i] = "□"
                        changed = True
                if changed:
                    out_texts[idx] = "".join(chars_mut)
            else:
                # Prefix + suffix anchor matching for multi-glyph OOV runs (e.g. Cyrillic ДЖЩФ merged/split by CTC)
                p_len = 0
                while p_len < min(n, m) and _anchor_match(txt[p_len], cprobs[p_len], cnn_chars[p_len], cnn_top_p[p_len], segs[p_len][4]):
                    p_len += 1
                s_len = 0
                while (
                    s_len < (min(n, m) - p_len)
                    and _anchor_match(
                        txt[n - 1 - s_len],
                        cprobs[n - 1 - s_len],
                        cnn_chars[m - 1 - s_len],
                        cnn_top_p[m - 1 - s_len],
                        segs[m - 1 - s_len][4],
                    )
                ):
                    s_len += 1
                # Also handle 1-char clipped trailing character when prefix >= 4 anchors
                s_off = 0
                if s_len == 0 and p_len >= 4 and m >= p_len + 2 and n >= p_len + 1:
                    if _anchor_match(txt[n - 1], cprobs[n - 1], cnn_chars[m - 2], cnn_top_p[m - 2], segs[m - 2][4]):
                        s_len = 1
                        s_off = 1
                if p_len >= 2 and s_len >= 1 and (p_len + s_len) >= max(3, min(n, m) - 6):
                    mid_t0, mid_t1 = p_len, n - s_len
                    mid_s0, mid_s1 = p_len, m - s_len - s_off
                    if mid_t1 > mid_t0 and mid_s1 > mid_s0:
                        med_sw = float(np.median([s[1] - s[0] for s in segs]))
                        unk_segs = [
                            j
                            for j in range(mid_s0, mid_s1)
                            if cnn_unk_p[j] >= 0.95 and int(segs[j][2]) >= 10 and float(segs[j][1] - segs[j][0]) >= 0.52 * med_sw
                        ]
                        if unk_segs and min(cprobs[mid_t0:mid_t1]) < 0.96:
                            chars_mut = list(txt)
                            changed = False
                            for ti in range(mid_t0, mid_t1):
                                if _is_protected_char(txt, ti, cprobs[ti]):
                                    continue
                                if (sec_t is not None) and len(sec_t) == n and sec_t[ti] == txt[ti] and cprobs[ti] >= 0.85:
                                    continue
                                # Map text slot ti proportionally into segment range [mid_s0, mid_s1)
                                rel = (ti - mid_t0 + 0.5) / float(mid_t1 - mid_t0)
                                sj = min(mid_s1 - 1, mid_s0 + int(rel * (mid_s1 - mid_s0)))
                                if (sj in unk_segs) and cprobs[ti] < 0.95:
                                    chars_mut[ti] = "□"
                                    changed = True
                            if changed:
                                out_texts[idx] = "".join(chars_mut)
        return out_texts


def _ctc_char_probs(raw_item, n_chars):
    if raw_item is None or len(raw_item) < 2 or raw_item[0] is None or raw_item[1] is None:
        return None
    ids, probs = raw_item[0], raw_item[1]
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
