"""Automated multi-model consensus & triage gate (print-consensus-4).

All verification uses existing, locked commercial-clean ONNX models and raw
pixels (`field_audit.vision.prepare` ink without illumination alteration for
models trained on prepare ink). No dictionary/regex text substitution is ever
performed; unverified candidates are rejected and the original Stage-1 text is
preserved verbatim.
"""

from collections import Counter
from datetime import date
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from demo_columns import turn
from demo_regions import _covered
from field_audit.evidence import bounds, norm
from field_audit.line_review import checked_read, prepare_line
from field_audit.observe import rule_mask
from field_audit.pair_check import EXTENDED, PairCheck, patch, relative_x
from field_audit.recheck import load_recheck
from field_audit.scan import scan_evidence
from field_audit.shape_guard import ShapeGuard
from field_audit.stroke import StrokeReader
from field_audit.vision import FieldReader, prepare

POLICY = "print-consensus-4"
COMPACT_SHA = "e7ea58347809d0936903c0b7ffa335826e412a43d84e78fa4026f82a3d3e474e"
OCR_DIR = Path(__file__).resolve().parent
MODEL_CLEAN = OCR_DIR / "models" / "field_clean"
MODEL_DISTILLED = OCR_DIR / "models" / "field_distilled"
JP_CTC_DELTA = 2.0
JP_CTC_NLL = 1.0
JP_CTC_MIN_EFF_ROWS = 12
JP_CTC_MIN_CHAR_W = 13.5
JP_CTC_MIN_ASPECT = 0.78
JP_CTC_WIDE_CHAR_W = 16.0
JP_NARROW_CHARS = frozenset("・、。,. ()（）「」")
JP_LATTICE_P_FLOOR = 0.05
JP_MASTER_P_FLOOR = 0.20

DATE = re.compile(r"([0-9]{4})([./-])([0-9]{2})\2([0-9]{2})\Z")
DATE_LIKE = re.compile(r"([0-9]{4})([.,/-]?)([0-9]{2})([.,/-]?)([0-9]{2})\Z")
MONEY = re.compile(r"([+-]?)([0-9]{1,3}(?:,[0-9]{3})+)(\.[0-9]{2})?\Z")
VALID_AMT = re.compile(
    r"([+-]?)(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{3,12}\.[0-9]{2}|[0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{2})\Z"
)
VALID_AMT_PLAIN = re.compile(r"[+-]?[0-9]{3,12}\Z")
VALID_ID = re.compile(
    r"(?:[A-Z]{1,6}[-/:][0-9A-Z/-]{4,16}|[0-9A-Z]{1,8}[-/:][0-9A-Z/-]{2,16})\Z"
)
VALID_ACC = re.compile(r"(?:[0-9]{6,14}|[0-9]{2,4}-[0-9]{3,8}(?:-[0-9]{1,6})?)\Z")
CODE = re.compile(r"[A-Z]{1,6}[-/][0-9]{5,14}\Z")
NUMBER = re.compile(r"[0-9]{7,14}\Z")
PLAIN = re.compile(r"[-A-Z0-9.,+/:]{4,24}\Z")
CONF_GROUPS = ("0O", "1I", ",.", "+-")
JP_CONFUSABLE_PAIRS = (
    frozenset(("ロ", "口")),
    frozenset(("ニ", "二")),
    frozenset(("ー", "一")),
    frozenset(("カ", "力")),
    frozenset(("エ", "工")),
    frozenset(("ハ", "八")),
    frozenset(("ト", "卜")),
    frozenset(("タ", "夕")),
)
ALLOWED_ADD_ORIGINS = frozenset(("label", "column", "cell", "expected"))
UNKNOWN_CHARS = frozenset("□■?\ufffd〓")
LABELS = {
    "date_marks": "日付の区切りを照合・数字は同一",
    "amount_group": "桁区切りを照合・数字と符号と小数部は同一",
    "missing_character": "番号の抜けを印字と照合",
    "verified_value": "複数モデル・字形検証が一致",
    "verified_jp": "和文3モデルが両余白で一致",
    "verified_jp_ctc": "和文3モデルが両余白の強制CTC採点で一致",
    "spanning_split": "結合行の各欄を複数モデルで照合",
}


@lru_cache(maxsize=1)
def _jp_advisory_master():
    """External reference vocabulary for advisory-only lookup (never alters body text)."""
    path = OCR_DIR / "jp_advisory_master.json"
    if not path.exists():
        return frozenset()
    data = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(s for s in data if isinstance(s, str) and s)


_CHAR_MAP_CACHE = {}


def _reader_char_map(rdr):
    key = id(rdr)
    cm = _CHAR_MAP_CACHE.get(key)
    if cm is None or len(cm) != len(rdr.chars):
        cm = {ch: i + 1 for i, ch in enumerate(rdr.chars)}
        _CHAR_MAP_CACHE[key] = cm
    return cm


def _forward_jp_views(rdr, crops):
    """Run backbone + batched C++ AVX2 head_sess once per crop for exact full-vocab LSE & top-2 peaks."""
    if not crops:
        return []
    embs = []
    lengths = []
    for crop in crops:
        _, w0 = crop.shape
        w = (w0 + 16 + 15) // 16 * 16
        x = np.ones((1, 1, 32, w), np.float32)
        x[0, 0, :, :w0] = crop.astype(np.float32) / 255.0
        f, zb = rdr.sess.run(None, {"image": x})
        T = zb.shape[1]
        n = min(T, (w0 * T + w - 1) // w + 1)
        embs.append(np.ascontiguousarray(f[0, :, :n].T, dtype=np.float32))
        lengths.append(n)
    emb_all = np.concatenate(embs, axis=0)
    ti_all, tv_all, sum_z_all = rdr.head_sess.run(None, {"x": emb_all})
    outs = []
    off = 0
    for emb, n in zip(embs, lengths):
        ti = ti_all[off : off + n]
        tv = tv_all[off : off + n]
        sz = sum_z_all[off : off + n]
        off += n
        lse = tv[:, 0].astype(np.float64) + np.log(np.maximum(sz.astype(np.float64), 1e-30))
        row = ti[:, 0]
        pm = 1.0 / np.maximum(sz.astype(np.float32), 1e-30)
        nb = row > 0
        first = nb.copy()
        if n > 1:
            first[1:] &= row[1:] != row[:-1]
        pos = np.nonzero(first)[0]
        chars_out = []
        peaks = []
        k_top = ti.shape[1]
        for p0 in pos:
            cid = int(row[p0])
            p1_i = int(p0) + 1
            while p1_i < n and int(row[p1_i]) == cid:
                p1_i += 1
            tb = int(p0) + int(np.argmax(pm[p0:p1_i]))
            id2 = 0
            pv2 = 0.0
            for j in range(k_top):
                tok = int(ti[tb, j])
                if tok > 0 and tok != cid:
                    id2 = tok
                    pv2 = math.exp(float(tv[tb, j]) - float(lse[tb]))
                    break
            chars_out.append(rdr.chars[cid - 1])
            peaks.append((tb, cid, pv2, id2))
        outs.append(dict(emb=emb, lse=lse, greedy="".join(chars_out), peaks=peaks))
    return outs


def _ctc_score_pool(emb, lse, rdr, char_map, pool):
    """Exact float64 CTC forward log-probability for each candidate using subset-column Gemm."""
    W_t, b_v, _ = rdr.head
    needed = sorted({0} | {char_map[ch] for c in pool for ch in c if ch in char_map})
    col_of = {tid: idx for idx, tid in enumerate(needed)}
    sub_lp = (emb @ W_t[:, needed] + b_v[needed]).astype(np.float64) - lse[:, None]
    T = sub_lp.shape[0]
    NEG = -1e18
    scores = {}
    for text in pool:
        try:
            seq = [char_map[ch] for ch in text]
        except KeyError:
            scores[text] = -1e6
            continue
        if not seq:
            scores[text] = -1e6
            continue
        L = 2 * len(seq) + 1
        tid_ext = [0] * L
        for i, c in enumerate(seq):
            tid_ext[2 * i + 1] = c
        loc_ext = [col_of[t] for t in tid_ext]
        lp = sub_lp[:, loc_ext]
        alpha = np.full(L, NEG, dtype=np.float64)
        alpha[0] = lp[0, 0]
        if L > 1:
            alpha[1] = lp[0, 1]
        skip_ok = np.array(
            [s >= 2 and tid_ext[s] != 0 and tid_ext[s] != tid_ext[s - 2] for s in range(L)],
            dtype=bool,
        )
        for t in range(1, T):
            a0 = alpha
            a1 = np.full(L, NEG, dtype=np.float64)
            a1[1:] = alpha[:-1]
            a2 = np.full(L, NEG, dtype=np.float64)
            if L > 2:
                a2[2:] = np.where(skip_ok[2:], alpha[:-2], NEG)
            alpha = np.logaddexp(np.logaddexp(a0, a1), a2) + lp[t]
        res = alpha[L - 1]
        if L > 1:
            res = np.logaddexp(res, alpha[L - 2])
        scores[text] = float(res)
    return scores


def _jp_em_len(text):
    return max(
        1.0,
        sum(0.55 if (ord(c) < 128 or c in JP_NARROW_CHARS) else 1.0 for c in text),
    )


def _jp_text_geometry(ink0, mask0, cand):
    """Measure rule-stripped core text width/height, per-em char width, aspect ratio, and effective rows."""
    if ink0 is None or mask0 is None or mask0.size == 0:
        return None
    h, w = mask0.shape
    m = (mask0 > 0).copy()
    if not m.any():
        return None
    cfrac = m.mean(axis=0)
    rfrac = m.mean(axis=1)
    ex = max(1, int(round(0.12 * w)))
    ey = max(1, int(round(0.18 * h)))
    for rx in range(ex):
        if cfrac[rx] > 0.65:
            m[:, rx] = False
        if cfrac[w - 1 - rx] > 0.65:
            m[:, w - 1 - rx] = False
    for ry in range(ey):
        if rfrac[ry] > 0.70:
            m[ry, :] = False
        if rfrac[h - 1 - ry] > 0.70:
            m[h - 1 - ry, :] = False
    if not m.any():
        m = mask0 > 0
    xs_all = np.flatnonzero(m.any(axis=0))
    if not xs_all.size:
        return None
    span_w = int(xs_all[-1] - xs_all[0] + 1)
    rcnt = m.sum(axis=1)
    r_thr = max(2, int(round(0.03 * span_w))) if h >= 24 else 1
    ys = np.flatnonzero(rcnt >= r_thr)
    if ys.size < 4:
        ys = np.flatnonzero(rcnt >= 1)
    if not ys.size:
        return None
    bands = []
    y0 = yp = int(ys[0])
    for yy in ys[1:]:
        yi = int(yy)
        if yi - yp > 5:
            bands.append((y0, yp + 1, int(rcnt[y0 : yp + 1].sum())))
            y0 = yi
        yp = yi
    bands.append((y0, yp + 1, int(rcnt[y0 : yp + 1].sum())))
    by0, by1, _ = max(bands, key=lambda b: b[2])
    while by0 > 0 and 1 <= rcnt[by0 - 1] <= round(0.70 * w):
        if by1 - (by0 - 1) > round(0.82 * h) and h >= 28:
            break
        by0 -= 1
    while by1 < h and 1 <= rcnt[by1] <= round(0.70 * w):
        if (by1 + 1) - by0 > round(0.82 * h) and h >= 28:
            break
        by1 += 1
    text_h = max(1, by1 - by0)
    xs = np.flatnonzero(m[by0:by1, :].any(axis=0))
    if not xs.size:
        return None
    bx0, bx1 = int(xs[0]), int(xs[-1]) + 1
    text_w = max(1, bx1 - bx0)
    char_w = text_w / _jp_em_len(cand)
    char_aspect = char_w / float(text_h)
    sub_ink = ink0[by0:by1, bx0:bx1]
    eff_rows = (
        1 + int((np.abs(np.diff(sub_ink.astype(np.int16), axis=0)) > 10).any(axis=1).sum())
        if text_h > 1
        else 1
    )
    squashed = (
        eff_rows < JP_CTC_MIN_EFF_ROWS
        or char_w < JP_CTC_MIN_CHAR_W
        or (char_w < JP_CTC_WIDE_CHAR_W and char_aspect < JP_CTC_MIN_ASPECT)
    )
    return dict(
        text_w=text_w,
        text_h=text_h,
        eff_rows=eff_rows,
        char_width=round(char_w, 3),
        char_aspect=round(char_aspect, 3),
        squashed=bool(squashed),
    )


def _format_visual_lattice(kept):
    """Build Rule-Zero bracketed candidate string, e.g., 新{閲|聞}図書費."""
    texts = [x["text"] for x in kept if x.get("text")]
    if not texts:
        return None
    if len(texts) == 1:
        return texts[0]
    if len({len(s) for s in texts}) == 1:
        out = []
        for k in range(len(texts[0])):
            opts = list(dict.fromkeys(s[k] for s in texts))
            out.append(opts[0] if len(opts) == 1 else "{" + "|".join(opts) + "}")
        return "".join(out)
    # Factor common prefix and non-overlapping common suffix for unequal lengths
    pref = 0
    min_len = min(len(s) for s in texts)
    while pref < min_len and len({s[pref] for s in texts}) == 1:
        pref += 1
    suf = 0
    while suf < min_len - pref and len({s[-1 - suf] for s in texts}) == 1:
        suf += 1
    mids = [s[pref : len(s) - suf if suf else len(s)] for s in texts]
    return texts[0][:pref] + "{" + "|".join(mids) + "}" + (texts[0][-suf:] if suf else "")


def calendar(text):
    parts = DATE.fullmatch(text)
    if not parts:
        return False
    try:
        date(*(int(parts[i]) for i in (1, 3, 4)))
    except ValueError:
        return False
    return True


def _inserted(source, candidate):
    return len(candidate) == len(source) + 1 and any(
        candidate[:i] + candidate[i + 1 :] == source and char.isalnum()
        for i, char in enumerate(candidate)
    )


def edit_type(item):
    """Classify narrow separator/1-char insertion edits (kept for compatibility)."""
    src, dst = item["source"], item["candidate"]
    kind = item["kind"]
    if not PLAIN.fullmatch(src) or not PLAIN.fullmatch(dst) or src == dst:
        return None
    inferred = (
        kind == "id" and item.get("origin") == "line" and not item.get("typed_column")
    )
    if calendar(dst) and (kind == "date" or inferred):
        if calendar(src):
            return None
        old = DATE_LIKE.fullmatch(src)
        if (
            old
            and (old[2] == dst[4] or old[4] == dst[4])
            and "".join(old.group(1, 3, 5)) == re.sub("[./-]", "", dst)
        ):
            return "date_marks"
        return None
    money = MONEY.fullmatch(dst)
    if money and (kind == "amount" or inferred):
        sign, whole, cents = money.groups()
        cents = cents or ""
        if not src.startswith(sign) or not src.endswith(cents):
            return None
        body = src[len(sign) : len(src) - len(cents)]
        if not re.fullmatch(r"[0-9]+(?:[.,][0-9]+)*", body) or "," not in body:
            return None
        if not cents and "." in body:
            return None
        if not cents and body.count(",") == 1 and len(body.rsplit(",", 1)[1]) != 3:
            return None
        if re.sub("[.,]", "", body) != whole.replace(",", ""):
            return None
        if len(body) == len(whole):
            return (
                "amount_group"
                if sum(a != b for a, b in zip(body, whole)) == 1
                else None
            )
        if len(body) + 1 == len(whole) and any(
            ch == "," and whole[:j] + whole[j + 1 :] == body
            for j, ch in enumerate(whole)
        ):
            return "amount_group"
        return None
    code = kind in ("code", "id") and CODE.fullmatch(dst)
    number = kind in ("account", "number") and NUMBER.fullmatch(dst)
    if not code and not number:
        return None
    if _inserted(src, dst):
        return "missing_character"
    return None


def classify_candidate(item, cand, *, force_strict=False):
    """Determine effective semantic field kind from candidate syntax (never from corrupted source)."""
    if not PLAIN.fullmatch(cand):
        return None
    strict_kind = (
        force_strict
        or item.get("origin") in ("expected", "label", "column")
        or bool(item.get("typed_column"))
    )
    k = item.get("kind")
    if strict_kind:
        if k == "date":
            return "date" if calendar(cand) else None
        if k == "amount":
            return (
                "amount"
                if (VALID_AMT.fullmatch(cand) or VALID_AMT_PLAIN.fullmatch(cand))
                else None
            )
        if k in ("id", "code"):
            return "id" if VALID_ID.fullmatch(cand) else None
        if k in ("account", "number"):
            return "account" if VALID_ACC.fullmatch(cand) else None
        return None
    if calendar(cand):
        return "date"
    if VALID_AMT.fullmatch(cand):
        return "amount"
    if VALID_ID.fullmatch(cand):
        return "id"
    if VALID_ACC.fullmatch(cand):
        return "account"
    return None


def rule_for(item, eff_kind, src, cand):
    if eff_kind == "date":
        if (
            src
            and not calendar(src)
            and re.sub(r"\D", "", src) == re.sub(r"\D", "", cand)
            and len(re.sub(r"\D", "", cand)) == 8
            and DATE_LIKE.fullmatch(src)
        ):
            return "date_marks"
        return "verified_value"
    if eff_kind == "amount":
        narrow = edit_type(dict(item, kind="amount", source=src, candidate=cand))
        return "amount_group" if narrow == "amount_group" else "verified_value"
    if (
        eff_kind in ("id", "account")
        and src
        and _inserted(src, cand)
        and (CODE.fullmatch(cand) or NUMBER.fullmatch(cand))
    ):
        return "missing_character"
    return "verified_value"


def _prob(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1


def _jp_only_confusable_diff(src, cand):
    if not src or len(src) != len(cand):
        return False
    diffs = [(a, b) for a, b in zip(src, cand) if a != b]
    return bool(diffs) and all(frozenset(pair) in JP_CONFUSABLE_PAIRS for pair in diffs)


def pair_evidence(field, candidate, edit):
    """Strict 2-reader agreement helper (retained for unit tests & diagnostics)."""
    reads = field.get("readings") or []
    expected = len(candidate)
    by_view = {}
    for r in reads:
        key = r.get("reader", 0), r.get("mode")
        if key in by_view or r.get("text") != candidate:
            return None
        by_view[key] = r
    modes = {key[1] for key in by_view}
    if "original" not in modes or not modes <= {
        "original",
        "padded",
        "binary",
        "interior",
    }:
        return None
    if set(by_view) != {(i, m) for i in (0, 1) for m in modes}:
        return None
    min_peak, worst_reject, max_count_error = 1.0, 0.0, 0.0
    for (_, mode), r in by_view.items():
        peaks = r.get("peaks") or []
        if (
            len(peaks) != expected
            or "".join(p.get("ch", "") for p in peaks) != candidate
        ):
            return None
        if not all(_prob(p.get("p")) for p in peaks) or not _prob(r.get("reject")):
            return None
        p = min(v["p"] for v in peaks)
        count = r.get("count")
        if not isinstance(count, (float, int)) or not math.isfinite(count):
            return None
        if len(r.get("centers") or []) != expected or abs(count - expected) > 0.35:
            return None
        if p < (0.98 if mode == "original" else 0.95):
            return None
        min_peak = min(min_peak, p)
        max_count_error = max(max_count_error, abs(count - expected))
        worst_reject = max(worst_reject, r["reject"])
    ceiling = 0.50 if edit == "date_marks" and len(modes) >= 3 else 0.10
    if worst_reject >= ceiling:
        return None
    return dict(
        views=len(modes),
        char_count=expected,
        min_peak=round(min_peak, 6),
        max_count_error=round(max_count_error, 4),
        max_reject=round(worst_reject, 6),
    )


def has_left_ink(gray_page, box, rot):
    """Detect unexplained horizontal ink left of an unsigned amount box (possible faint minus)."""
    h, w = gray_page.shape
    k = (rot // 90) % 4
    x, y, r, b = turn(box, w, h, k)
    th = b - y
    if th < 8 or x < 3:
        return False
    left = max(0, x - round(1.25 * th))
    up_img = np.rot90(gray_page, k)
    strip = up_img[y:b, left:x]
    if strip.size < 12:
        return False
    y0, y1 = max(1, round(0.22 * th)), min(th - 1, round(0.78 * th))
    if y1 <= y0:
        return False
    core = strip[y0:y1, :]
    if core.size == 0:
        return False
    bg = float(np.median(up_img[y:b, max(0, left) : min(up_img.shape[1], r)]))
    diff = bg - core.astype(np.float32)
    full_col = (bg - strip.astype(np.float32) > 22.0).mean(axis=0) > 0.78
    if full_col.any():
        diff = diff[:, ~full_col]
    if diff.size == 0:
        return False
    mask = (diff >= 14.0).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(mask)
    return any(
        area >= 4 and bw >= 2 and bh <= 0.45 * th for _, _, bw, bh, area in st[1:]
    )


def _auto_action(item):
    if item.get("pieces"):
        if (
            item.get("action") == "replace"
            and len(item.get("line_ids") or ()) == 1
            and item.get("different")
        ):
            return "spanning_split"
        return None
    action = item.get("action")
    ids = item.get("line_ids") or ()
    if action == "replace" and item.get("different"):
        if len(ids) == 1:
            return "single_replace"
        if len(ids) >= 2:
            return "fragment_replace"
    if (
        action == "add"
        and len(ids) == 0
        and item.get("origin") in ALLOWED_ADD_ORIGINS
    ):
        return "missing_add"
    return None


def _precheck(item, auto_act):
    if item.get("detached_mark"):
        return "符号の可能性がある離れた印字のため自動不採用"
    if not item.get("safe"):
        return "ほかの欄と重なる可能性があるため自動不採用"
    if item.get("duplicate_ids") or item.get("alternatives") or item.get("conflict"):
        return "重複検出または別読みが競合するため自動不採用"
    if not item.get("pieces") and item.get("context"):
        return "隣の欄にまたがる検出のため自動不採用"
    if item.get("partial") or (set(item.get("candidate") or "") & UNKNOWN_CHARS):
        return "再読候補に不明文字または部分不明が残るため自動不採用"
    if item.get("status") not in ("読み違い候補", "未検出", "結合行の確認", "部分不明"):
        return "自動反映の対象外ステータスのため自動不採用"
    if not auto_act:
        return "構造条件が自動反映の対象外のため自動不採用"
    return None


def _line_views(gray_page, box, rot, ink_box):
    left, t, r, b = box
    strip = gray_page[t:b, left:r]
    strip = np.rot90(strip, (rot // 90) % 4)
    x, y, w, h = ink_box
    if w < 4 or h < 6 or min(strip.shape) < 6:
        return None
    dx, dy = round(0.35 * h), round(0.19 * h)
    tight = strip[max(0, y - dy) : y + h + dy, max(0, x - dx) : x + w + dx]
    outer = round(0.34 * h)
    wide = strip[max(0, y - outer) : y + h + outer, max(0, x - h) : x + w + h]
    if min(tight.shape) < 6 or min(wide.shape) < 6:
        return None
    if any(p.shape[1] > 32 * p.shape[0] for p in (tight, wide)):
        return None
    return prepare_line(tight), prepare_line(wide)


@lru_cache(maxsize=1)
def _compact():
    reader = load_recheck(threads=1)
    if reader.sha256 != COMPACT_SHA:
        raise ValueError("Unexpected field verification model")
    return reader


@lru_cache(maxsize=1)
def _third_field():
    return FieldReader(MODEL_CLEAN / "field.onnx", threads=2, probes=False)


@lru_cache(maxsize=1)
def _pair_guard():
    return PairCheck(MODEL_DISTILLED, threads=2)


@lru_cache(maxsize=1)
def _shape_guard():
    return ShapeGuard(MODEL_DISTILLED, threads=2)


@lru_cache(maxsize=1)
def _stroke_probes():
    return (
        StrokeReader(MODEL_CLEAN / "stroke.onnx"),
        StrokeReader(MODEL_CLEAN / "phase.onnx"),
    )


@lru_cache(maxsize=1)
def _jp_verifiers():
    from ocr_pipe import LineReader

    paper = LineReader(
        str(MODEL_CLEAN.with_name("line_paper_clean") / "line_body.onnx"),
        threads=2,
        fix=False,
    )
    hard = LineReader(
        str(MODEL_CLEAN.with_name("h1_clean") / "line_body.onnx"),
        threads=2,
        fix=False,
    )
    if paper.fixes or hard.fixes:
        raise ValueError("Japanese verifier must have zero post-OCR rules")
    return paper, hard


def _prepare_alnum_crop(image, gray_page, page_dark, box, rot, kind_orig, eff_kind, src, cand, field, *, strict_kind):
    """Build pixel/quality metadata and sign-loss checks for one non-JP crop."""
    if not eff_kind:
        return None, "書式が自動反映の対象外のため自動不採用"
    might_be_amount = (
        eff_kind == "amount" or kind_orig == "amount" or "," in cand
    )
    if (
        might_be_amount
        and src[:1] in ("-", *UNKNOWN_CHARS)
        and not cand.startswith("-")
    ):
        return None, "負号または先頭不明記号が変化するため自動不採用"
    if not field or not isinstance(field, dict):
        return None, "再読証拠が不足しているため自動不採用"
    reads = field.get("readings") or []
    r01 = {}
    for rd in reads:
        if rd.get("mode") == "original":
            r01[rd.get("reader", 0)] = rd
    if 0 not in r01 or 1 not in r01:
        return None, "初回再読2モデルの結果が不足しているため自動不採用"
    r0, r1 = r01[0], r01[1]
    n = len(cand)
    if (
        r0.get("text") != cand
        or r1.get("text") != cand
        or len(r0.get("peaks") or ()) != n
        or len(r1.get("peaks") or ()) != n
        or not all(_prob(p.get("p")) for p in r0["peaks"])
        or not all(_prob(p.get("p")) for p in r1["peaks"])
        or not _prob(r0.get("reject"))
        or not _prob(r1.get("reject"))
    ):
        return None, "再読2モデルが一致しないため自動不採用"
    if (
        not isinstance(r0.get("count"), (int, float))
        or not isinstance(r1.get("count"), (int, float))
        or not math.isfinite(r0["count"])
        or not math.isfinite(r1["count"])
        or max(abs(r0["count"] - n), abs(r1["count"] - n)) > 0.42
    ):
        return None, "推定文字数が候補長とずれるため自動不採用"

    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    border0 = rule_mask(page_dark, box)
    crop0 = image[y1:y2, x1:x2]
    meta0, ink0, _ = prepare(crop0, rot, border0)
    box_u, meta_u, ink_u = box, meta0, ink0
    if meta0["edge"]:
        ex_box = [max(0, x1 - 5), max(0, y1 - 3), min(w, x2 + 5), min(h, y2 + 3)]
        border_e = rule_mask(page_dark, ex_box)
        crop_e = image[ex_box[1] : ex_box[3], ex_box[0] : ex_box[2]]
        meta_e, ink_e, _ = prepare(crop_e, rot, border_e)
        if (
            not meta_e["stamp"]
            and not meta_e["blank"]
            and not meta_e["unexplained_rule"]
            and not meta_e["edge"]
        ):
            box_u, meta_u, ink_u = ex_box, meta_e, ink_e
    if (
        meta_u["stamp"]
        or meta_u["blank"]
        or meta_u["unexplained_rule"]
        or meta_u["contrast"] < 35.0
        or meta_u["effective_rows"] < 7
    ):
        return None, "画質・押印・罫線の確認が必要なため自動不採用"
    if might_be_amount and not cand.startswith(("-", "+")):
        if meta_u["binary"]:
            return None, "二値画像の無符号金額は負号消失リスクのため自動不採用"
        if has_left_ink(gray_page, box_u, rot):
            return None, "金額左側に微かな印字・符号候補があるため自動不採用"
        sc = scan_evidence(image, dict(box=box_u, rotation=rot, image=meta_u))
        if sc["score"] is not None and sc["score"] >= sc["threshold"]:
            otsu = cv2.threshold(ink_u, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            s_net, p_net = _stroke_probes()
            if s_net.run([otsu])[0] >= 0.03 or p_net.run([otsu])[0] >= 0.088:
                return None, "再スキャン劣化による符号消失リスクのため自動不採用"
    if set(cand) - set(EXTENDED):
        return None, "字形検証モデルの対象外文字を含むため自動不採用"
    rule = rule_for(dict(kind=kind_orig, origin="expected" if strict_kind else "line"), eff_kind, src, cand)
    date_digit_change = bool(eff_kind == "date" and src and calendar(src) and src != cand)
    return (
        dict(
            box=box,
            box_u=box_u,
            rot=rot,
            src=src,
            cand=cand,
            eff_kind=eff_kind,
            rule=rule,
            date_digit_change=date_digit_change,
            src_has_unknown=bool(set(src) & UNKNOWN_CHARS),
            r0=r0,
            r1=r1,
            meta0=meta0,
            ink0=ink0,
            meta_u=meta_u,
            ink_u=ink_u,
            line_views=_line_views(gray_page, box_u, rot, meta_u["ink_box"]),
        ),
        None,
    )


def _finalize_alnum_batch(entries, reviewer_line_reader):
    """Run batched 3rd/4th OCR, ShapeGuard, PairCheck, and independent line read."""
    if not entries:
        return []
    jobs_u = [(e["ink_u"], e["box_u"], e["rot"], "original") for e in entries]
    r2_all = _third_field().run(jobs_u)
    r3_all = _compact().run(jobs_u)
    if len(r2_all) != len(entries) or len(r3_all) != len(entries):
        raise ValueError("Incomplete secondary field verification batch")
    shape_jobs = [(e["ink0"], e["box"], e["rot"], e["meta0"]["binary"]) for e in entries]
    sh_all = _shape_guard().run(shape_jobs)
    if len(sh_all) != len(entries):
        raise ValueError("Incomplete shape verification batch")

    # Exercise independent line recognizer (mockable via checked_read in tests)
    line_jobs = []
    line_slots = []
    for idx, e in enumerate(entries):
        lv = e["line_views"]
        if lv is not None and reviewer_line_reader is not None:
            line_slots.append((idx, len(line_jobs)))
            line_jobs.extend(lv)
    line_words, line_probs = (
        checked_read(reviewer_line_reader, line_jobs) if line_jobs else ([], [])
    )
    line_map = {}
    for idx, off in line_slots:
        w2 = list(line_words[off : off + 2])
        p2 = [float(x) for x in line_probs[off : off + 2]]
        line_map[idx] = (w2, p2)

    # First pass: model consensus + shape guard -> collect PairCheck glyph patches
    verdicts = [None] * len(entries)
    patch_items = []
    patch_meta = []
    for idx, (e, r2, r3, sh) in enumerate(zip(entries, r2_all, r3_all, sh_all)):
        cand = e["cand"]
        n = len(cand)
        r0, r1 = e["r0"], e["r1"]
        is_date_mark = e["rule"] == "date_marks"
        agree_extra = [o for o in (r2, r3) if o["text"] == cand]
        if not agree_extra:
            verdicts[idx] = (False, "追加2モデルとの読みが不一致のため自動不採用", None)
            continue
        if len(agree_extra) == 1:
            if (
                e["date_digit_change"]
                or e["meta_u"]["binary"]
                or e.get("src_has_unknown")
            ):
                verdicts[idx] = (False, "追加モデルが揃わないため自動不採用", None)
                continue
            if min(r0["min_conf"], r1["min_conf"]) < 0.96 or agree_extra[0]["min_conf"] < 0.92:
                verdicts[idx] = (False, "3モデル一致時の確信度が基準外のため自動不採用", None)
                continue
        obs_ok = [r0, r1, *agree_extra]
        min_c = min(o["min_conf"] for o in obs_ok)
        max_r = max(o["reject"] for o in obs_ok)
        max_ce = max(abs(r0["count"] - n), abs(r1["count"] - n))
        if e["date_digit_change"] and min_c < 0.93:
            verdicts[idx] = (False, "有効日付の数字変更は基準外のため自動不採用", None)
            continue
        if e.get("src_has_unknown") and min_c < 0.90:
            verdicts[idx] = (False, "不明文字解消時の確信度が基準外のため自動不採用", None)
            continue
        min_lim = 0.70 if is_date_mark else 0.82
        rej_lim = 0.48 if is_date_mark else 0.22
        if min_c < min_lim or max_r >= rej_lim:
            verdicts[idx] = (False, "文字ごとの確信度または棄却スコアが基準外のため自動不採用", None)
            continue
        if sh["score"] >= sh["threshold"]:
            verdicts[idx] = (False, "未知記号スコアが基準超のため自動不採用", None)
            continue
        band = cv2.boundingRect((e["ink_u"] > 58).astype(np.uint8))
        vis = r2 if (r2["text"] == cand and len(r2["peaks"]) == n) else r0
        start_off = len(patch_items)
        for pos, ch in enumerate(cand):
            xy = (
                vis["centers"][pos]
                if len(vis["centers"]) == n
                else vis["peaks"][pos]["xy"]
            )
            patch_items.append(patch(e["ink_u"], band, relative_x(xy, e["box_u"], e["rot"])))
        lw_info = line_map.get(idx)
        line_agree = bool(lw_info and lw_info[0] == [cand, cand])
        line_min = round(min(lw_info[1]), 6) if line_agree else (
            round(max((p for w_s, p in zip(lw_info[0], lw_info[1]) if w_s == cand), default=0.0), 6)
            if lw_info
            else 0.0
        )
        patch_meta.append(
            (
                idx,
                start_off,
                n,
                dict(
                    rule=e["rule"],
                    eff_kind=e["eff_kind"],
                    models_agreed=len(obs_ok),
                    views=1,
                    char_count=n,
                    min_peak=round(min_c, 6),
                    max_count_error=round(max_ce, 4),
                    max_reject=round(max_r, 6),
                    shape_score=round(float(sh["score"]), 6),
                    shape_threshold=round(float(sh["threshold"]), 6),
                    binary=bool(e["meta_u"]["binary"]),
                    line_agree=line_agree,
                    line_min=line_min,
                    compact_model=COMPACT_SHA if r3["text"] == cand else None,
                    compact_min=round(float(r3["min_conf"]), 6) if r3["text"] == cand else None,
                ),
            )
        )

    probs_all = list(_pair_guard().predict(patch_items)) if patch_items else []
    for idx, off, n, meta in patch_meta:
        e = entries[idx]
        cand = e["cand"]
        is_date_mark = e["rule"] == "date_marks"
        min_pair = 1.0
        ok = True
        fail_reason = None
        for ch, pr in zip(cand, probs_all[off : off + n]):
            ps = float(pr[EXTENDED.index(ch)])
            min_pair = min(min_pair, ps)
            if ch in "0O1I,.+-":
                for grp in CONF_GROUPS:
                    if ch in grp:
                        p_grp = sum(float(pr[EXTENDED.index(g)]) for g in grp)
                        ratio = ps / max(1e-6, p_grp)
                        ps_lim = 0.72 if (is_date_mark and ch in ".-/") else 0.88
                        if ps < ps_lim or ratio < 0.94:
                            ok = False
                            fail_reason = f"類似字形「{ch}」の識別確信度が基準外のため自動不採用"
                            break
                if not ok:
                    break
            elif ps < 0.55:
                ok = False
                fail_reason = f"文字「{ch}」の字形検証スコアが基準外のため自動不採用"
                break
        meta["pair_min"] = round(min_pair, 6)
        if not ok:
            verdicts[idx] = (False, fail_reason, meta)
        else:
            verdicts[idx] = (True, LABELS[e["rule"]], meta)
    return verdicts


def _verify_jp_batch(entries, reviewer_line_reader):
    """Verify short JP line replacements (3 readers + forced CTC fallback on disputes/sub-threshold)."""
    if not entries:
        return []
    need_hard = any(not e["is_piece"] for e in entries)
    paper_reader, hard_reader = _jp_verifiers()
    readers = [
        ("print", reviewer_line_reader, 0.94 if not need_hard else None),
        ("paper", paper_reader, 0.94 if not need_hard else None),
    ]
    if need_hard:
        readers.append(("hard", hard_reader, None))
    crops = [view for e in entries for view in e["views"]]
    results = {}
    for name, rdr, _ in readers:
        words, probs = checked_read(rdr, crops)
        results[name] = (list(words), [float(p) for p in probs])

    verdicts = [None] * len(entries)
    slow_indices = []
    can_ctc = need_hard and all(
        getattr(r, "head", None) is not None
        and getattr(r, "head_sess", None) is not None
        and hasattr(r, "sess")
        and hasattr(r, "chars")
        for r in (reviewer_line_reader, paper_reader, hard_reader)
    )
    for i, e in enumerate(entries):
        cand = e["cand"]
        used = ("print", "paper") if e["is_piece"] else ("print", "paper", "hard")
        ok = True
        per_model = {}
        for name in used:
            w2 = results[name][0][2 * i : 2 * i + 2]
            p2 = results[name][1][2 * i : 2 * i + 2]
            if w2 != [cand, cand]:
                ok = False
                break
            per_model[name] = (min(p2), max(p2))
        if ok:
            if e["is_piece"]:
                ok = min(p_min for p_min, _ in per_model.values()) >= 0.94
            else:
                ok = min(p_min for p_min, _ in per_model.values()) >= 0.96 or (
                    per_model["paper"][0] >= 0.975
                    and per_model["hard"][0] >= 0.975
                    and per_model["print"][0] >= 0.88
                    and per_model["print"][1] >= 0.92
                )
        min_conf = min((p_min for p_min, _ in per_model.values()), default=0.0)
        if ok:
            meta = dict(
                rule="verified_jp",
                eff_kind="jp_line",
                models_agreed=len(used),
                views=2,
                char_count=len(cand),
                min_peak=round(min_conf, 6),
                max_count_error=0.0,
                max_reject=0.0,
                shape_score=0.0,
                shape_threshold=1.0,
                binary=False,
                line_agree=True,
                line_min=round(min_conf, 6),
            )
            if not e["is_piece"]:
                meta["jp_method"] = "consensus_fast"
            verdicts[i] = (True, LABELS["verified_jp"], meta, None)
        elif not e["is_piece"] and can_ctc:
            # Restrict forced CTC scoring strictly to disagreed or sub-threshold standalone jp_line items
            slow_indices.append(i)
        else:
            verdicts[i] = (
                False,
                f"和文{len(used)}モデルが両余白で一致しないため自動不採用",
                None,
                None,
            )

    if slow_indices:
        slow_crops = [view for i in slow_indices for view in entries[i]["views"]]
        jp_models = (
            ("print", reviewer_line_reader),
            ("paper", paper_reader),
            ("hard", hard_reader),
        )
        fwd = {nm: _forward_jp_views(rdr, slow_crops) for nm, rdr in jp_models}
        cmaps = {nm: _reader_char_map(rdr) for nm, rdr in jp_models}
        master_terms = _jp_advisory_master()
        for si, i in enumerate(slow_indices):
            e = entries[i]
            cand = e["cand"]
            src = e.get("src") or ""
            pool = []
            seen_c = set()

            def add_cand(s):
                if s and 1 <= len(s) <= 18 and not (set(s) & UNKNOWN_CHARS) and s not in seen_c:
                    pool.append(s)
                    seen_c.add(s)

            add_cand(cand)
            for nm, _ in jp_models:
                for g in results[nm][0][2 * i : 2 * i + 2]:
                    add_cand(g)
            if src and not (set(src) & UNKNOWN_CHARS):
                add_cand(src)
            sub_cands = []
            for nm, rdr in jp_models:
                o_t = fwd[nm][2 * si]
                gw = o_t["greedy"]
                for ci, (_tb, _c1, pv2, id2) in enumerate(o_t["peaks"]):
                    if ci < len(gw) and id2 > 0:
                        ch2 = rdr.chars[id2 - 1]
                        if ch2 != gw[ci] and ch2 not in UNKNOWN_CHARS and ch2.strip():
                            sub_cands.append((pv2, gw[:ci] + ch2 + gw[ci + 1 :]))
            sub_cands.sort(key=lambda x: -x[0])
            for pv2, alt in sub_cands:
                if pv2 >= 0.03 or len(pool) < 2:
                    add_cand(alt)
                if len(pool) >= 10:
                    break

            view_scores = {}
            for nm, rdr in jp_models:
                o_t = fwd[nm][2 * si]
                o_w = fwd[nm][2 * si + 1]
                view_scores[(nm, 0)] = _ctc_score_pool(o_t["emb"], o_t["lse"], rdr, cmaps[nm], pool)
                view_scores[(nm, 1)] = _ctc_score_pool(o_w["emb"], o_w["lse"], rdr, cmaps[nm], pool)
            # Keep 6-view mean strictly for candidate ranking & visual_candidates p_vis display
            mean_ctc = {
                c: sum(view_scores[(nm, vi)][c] for nm, _ in jp_models for vi in (0, 1)) / 6.0
                for c in pool
            }
            ranked = sorted(pool, key=lambda c: -mean_ctc[c])
            top = ranked[0]

            view_keys = [(nm, vi) for nm, _ in jp_models for vi in (0, 1)]
            per_view_cand_top = {}
            per_view_margin = {}
            per_view_nll = {}
            for vk in view_keys:
                sc = view_scores[vk]
                s_cand = sc[cand]
                others = [sc[c] for c in pool if c != cand]
                s_other = max(others) if others else -50.0
                per_view_cand_top[vk] = bool(s_cand > s_other)
                per_view_margin[vk] = float(s_cand - s_other)
                per_view_nll[vk] = float(-s_cand / max(1, len(cand)))
            ctc_views_agreed = sum(1 for vk in view_keys if per_view_cand_top[vk])
            models_both_agree = sum(
                1 for nm, _ in jp_models if per_view_cand_top[(nm, 0)] and per_view_cand_top[(nm, 1)]
            )
            min_margin = min(per_view_margin.values())
            max_nll = max(per_view_nll.values())
            all_view_min = min(
                min(results[nm][1][2 * i : 2 * i + 2]) for nm, _ in jp_models
            )
            print_w2 = results["print"][0][2 * i : 2 * i + 2]
            print_p2 = results["print"][1][2 * i : 2 * i + 2]

            geom = e.get("geom")
            geom_missing = (
                not isinstance(geom, dict)
                or geom.get("char_width") is None
                or geom.get("char_aspect") is None
                or geom.get("eff_rows") is None
                or geom.get("squashed") is None
            )
            squash_blocked = True if geom_missing else bool(geom["squashed"])
            ctc_ok = (
                ctc_views_agreed == 6
                and models_both_agree == 3
                and min_margin >= JP_CTC_DELTA
                and max_nll <= JP_CTC_NLL
            )

            if ctc_ok and not squash_blocked:
                verdicts[i] = (
                    True,
                    LABELS["verified_jp_ctc"],
                    dict(
                        rule="verified_jp",
                        jp_method="ctc_forced",
                        eff_kind="jp_line",
                        models_agreed=3,
                        views=2,
                        ctc_views_agreed=6,
                        char_count=len(cand),
                        min_peak=round(all_view_min, 6),
                        ctc_min_margin=round(min_margin, 4),
                        ctc_max_nll=round(max_nll, 4),
                        char_width=geom["char_width"],
                        char_aspect=geom["char_aspect"],
                        effective_rows=geom["eff_rows"],
                        max_count_error=0.0,
                        max_reject=0.0,
                        shape_score=0.0,
                        shape_threshold=1.0,
                        binary=False,
                        line_agree=(print_w2 == [cand, cand]),
                        line_min=round(min(print_p2), 6),
                    ),
                    None,
                )
            else:
                logits = np.array([mean_ctc[c] for c in ranked], dtype=np.float64)
                logits -= logits.max()
                probs_vis = np.exp(logits)
                probs_vis /= probs_vis.sum()
                vis_all = [
                    dict(text=c, p_vis=round(float(p), 4), ctc=round(mean_ctc[c], 3))
                    for c, p in zip(ranked, probs_vis)
                ]
                kept = [x for x in vis_all if x["p_vis"] >= JP_LATTICE_P_FLOOR][:5]
                if not kept and vis_all:
                    kept = [vis_all[0]]
                lattice_str = _format_visual_lattice(kept)
                hits = [x for x in kept if x["text"] in master_terms]
                master_ref = (
                    dict(
                        term=hits[0]["text"],
                        p_vis=hits[0]["p_vis"],
                        candidates_checked=len(kept),
                        applied_to_text=False,
                        basis="画素候補のうち参考マスタ一致1件（原本誤植保護のため本文は未置換）",
                    )
                    if (len(hits) == 1 and hits[0]["p_vis"] >= JP_MASTER_P_FLOOR)
                    else None
                )
                fail_meta = dict(
                    jp_method="ctc_forced",
                    models_agreed=models_both_agree,
                    ctc_views_agreed=ctc_views_agreed,
                    min_peak=round(all_view_min, 6),
                    ctc_min_margin=round(min_margin, 4),
                    ctc_max_nll=round(max_nll, 4),
                    ctc_top=top,
                    blocked_by_squash=bool(ctc_ok and squash_blocked),
                )
                if geom_missing:
                    fail_meta["geom_missing"] = True
                else:
                    fail_meta.update(
                        char_width=geom["char_width"],
                        char_aspect=geom["char_aspect"],
                        effective_rows=geom["eff_rows"],
                        squashed=squash_blocked,
                    )
                if geom_missing:
                    reason = "和文の文字幅・横潰れ計測値がないため強制CTC採用の対象外"
                elif squash_blocked:
                    reason = (
                        f"横潰れ・文字幅不足(1文字幅{geom['char_width']:.1f}px・"
                        f"縦横比{geom['char_aspect']:.2f}・実効高{geom['eff_rows']}px)"
                        "のため強制CTC採用の対象外"
                    )
                elif ctc_views_agreed < 6:
                    reason = f"和文3モデル×2余白の全6ビューでCTC第1候補が一致しない({ctc_views_agreed}/6)ため自動不採用"
                elif min_margin < JP_CTC_DELTA:
                    reason = f"和文6ビューCTC最小スコア差が基準未満({min_margin:.2f} < {JP_CTC_DELTA:.1f})のため自動不採用"
                else:
                    reason = f"和文6ビューCTC最大負対数尤度が基準超({max_nll:.2f} > {JP_CTC_NLL:.1f})のため自動不採用"
                verdicts[i] = (
                    False,
                    reason,
                    fail_meta,
                    dict(
                        visual_lattice=lattice_str,
                        visual_candidates=kept,
                        master_reference=master_ref,
                    ),
                )
    return verdicts


def _jp_precheck(image, gray_page, page_dark, box, rot, src, cand, *, is_piece):
    if not cand or not (2 <= len(cand) <= 16 if not is_piece else 1 <= len(cand) <= 16):
        return None, "和文の長さが自動反映の対象外のため自動不採用"
    if any(ch in "¥￥" for ch in src + cand) or any(
        ch in "\r\n\t□■?\ufffd〓" for ch in cand
    ):
        return None, "通貨記号または候補に不明文字を含む和文のため自動不採用"
    if not is_piece and _jp_only_confusable_diff(src, cand):
        return None, "類似和文ペアのみの差分のため自動不採用"
    x1, y1, x2, y2 = box
    border0 = rule_mask(page_dark, box)
    meta0, ink0, mask0 = prepare(image[y1:y2, x1:x2], rot, border0)
    if meta0["binary"] or meta0["stamp"] or meta0["blank"] or meta0["contrast"] < 65.0:
        return None, "二値・押印・低コントラストの和文のため自動不採用"
    views = _line_views(gray_page, box, rot, meta0["ink_box"])
    if views is None:
        return None, "和文の切り出しが不十分なため自動不採用"
    geom = None if is_piece else _jp_text_geometry(ink0, mask0, cand)
    return dict(src=src, cand=cand, views=views, is_piece=is_piece, geom=geom), None


def assess(image, reader, items, rotation=0):
    """Assess all actionable single, fragment, spanning and missing-add items in batches."""
    reviewer = getattr(reader, "reviewer", None)
    line_reader = getattr(reviewer, "reader", None)
    if line_reader is None:
        return
    gray_page = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    )
    page_dark = gray_page < 200
    alnum_entries, alnum_targets = [], []
    jp_entries, jp_targets = [], []
    # Map spanning_split item id -> list of piece checks
    span_state = {}

    for item in items:
        item.pop("visual_lattice", None)
        item.pop("visual_candidates", None)
        item.pop("master_reference", None)
        auto_act = _auto_action(item)
        if not auto_act:
            if item.get("candidate") and (item.get("different") or not item.get("source")):
                item["verification"] = dict(
                    passed=False,
                    auto_action=None,
                    reason=_precheck(item, None) or "自動反映の対象外のため自動不採用",
                )
            continue
        check = item["verification"] = dict(passed=False, auto_action=auto_act)
        stop = _precheck(item, auto_act)
        if stop:
            check["reason"] = stop
            continue

        if auto_act == "spanning_split":
            parts = item["pieces"]
            st = dict(item=item, count=len(parts), results=[None] * len(parts), fail=None)
            span_state[item["id"]] = st
            for pi, part in enumerate(parts):
                p_cand = part.get("candidate") or ""
                pf = part.get("_crop_field")
                if part["kind"] == "jp_line":
                    je, err = _jp_precheck(
                        image, gray_page, page_dark, part["box"], rotation, "", p_cand, is_piece=True
                    )
                    if err:
                        st["fail"] = f"結合行の和文欄: {err}"
                        break
                    jp_targets.append(("span", item["id"], pi))
                    jp_entries.append(je)
                else:
                    p_norm = norm(p_cand)
                    ek = classify_candidate(part, p_norm, force_strict=True)
                    ae, err = _prepare_alnum_crop(
                        image,
                        gray_page,
                        page_dark,
                        part["box"],
                        rotation,
                        part["kind"],
                        ek,
                        "",
                        p_norm,
                        pf,
                        strict_kind=True,
                    )
                    if err:
                        st["fail"] = f"結合行の欄({part['kind']}): {err}"
                        break
                    alnum_targets.append(("span", item["id"], pi))
                    alnum_entries.append(ae)
            if st["fail"]:
                check["reason"] = st["fail"]
            continue

        cand = item.get("candidate") or ""
        src = item.get("source") or ""
        if item["kind"] == "jp_line":
            if auto_act != "single_replace":
                check["reason"] = "和文の複数行結合・追記は自動不採用"
                continue
            je, err = _jp_precheck(
                image, gray_page, page_dark, item["box"], rotation, src, cand, is_piece=False
            )
            if err:
                check["reason"] = err
                continue
            jp_targets.append(("item", item, 0))
            jp_entries.append(je)
        else:
            cand_norm = norm(cand)
            src_norm = norm(src)
            strict_k = (
                item.get("origin") in ("expected", "label", "column")
                or bool(item.get("typed_column"))
            )
            ek = classify_candidate(item, cand_norm, force_strict=strict_k)
            ae, err = _prepare_alnum_crop(
                image,
                gray_page,
                page_dark,
                item["box"],
                rotation,
                item["kind"],
                ek,
                src_norm,
                cand_norm,
                item.get("_crop_field"),
                strict_kind=strict_k,
            )
            if err:
                check["reason"] = err
                continue
            alnum_targets.append(("item", item, 0))
            alnum_entries.append(ae)

    alnum_verdicts = _finalize_alnum_batch(alnum_entries, line_reader)
    jp_verdicts = _verify_jp_batch(jp_entries, line_reader)

    combined = [
        (t, (ok, reason, meta, None))
        for t, (ok, reason, meta) in zip(alnum_targets, alnum_verdicts)
    ] + list(zip(jp_targets, jp_verdicts))
    for target, (ok, reason, meta, extra) in combined:
        kind_t, obj, pi = target
        if kind_t == "item":
            v = obj["verification"]
            v.update(passed=ok, reason=reason)
            if meta:
                v.update(meta)
            if extra and not ok:
                for ek, ev in extra.items():
                    if ev is not None:
                        obj[ek] = ev
        else:
            st = span_state[obj]
            if st["fail"]:
                continue
            if not ok:
                st["fail"] = f"結合行の一部が基準外: {reason}"
            else:
                st["results"][pi] = meta

    for st in span_state.values():
        item = st["item"]
        v = item["verification"]
        if st["fail"] or any(r is None for r in st["results"]):
            v.update(passed=False, reason=st["fail"] or "結合行の全欄を検証できず自動不採用")
            continue
        rs = st["results"]
        alnum_rs = [r for r in rs if r["eff_kind"] != "jp_line"]
        v.update(
            passed=True,
            rule="spanning_split",
            reason=LABELS["spanning_split"],
            char_count=len(item["candidate"]),
            models_agreed=min(r["models_agreed"] for r in rs),
            views=min(r["views"] for r in rs),
            min_peak=round(min(r["min_peak"] for r in rs), 6),
            max_count_error=round(max(r["max_count_error"] for r in rs), 4),
            max_reject=round(max(r["max_reject"] for r in rs), 6),
            shape_score=round(max(r["shape_score"] for r in rs), 6),
            shape_threshold=round(min(r["shape_threshold"] for r in rs), 6),
            pair_min=round(min((r["pair_min"] for r in alnum_rs), default=1.0), 6),
            binary=any(r["binary"] for r in rs),
            piece_verifications=rs,
        )


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _code_column(item, items, rotation):
    """Seek a repeated structure without using a transcript or an expected length."""
    axis = (rotation // 90) % 2
    box = item["box"]
    is_code = bool(CODE.fullmatch(item["candidate"]))
    pattern = CODE if is_code else NUMBER
    kinds = ("id", "code") if is_code else (item["kind"],)
    size = len(re.split("[-/]", item["candidate"])[-1])
    seen = 0
    support = []
    ownership = Counter(j for p in items for j in p["line_ids"] + p["duplicate_ids"])
    for peer in items:
        if peer is item or peer["kind"] not in kinds or not peer["source"]:
            continue
        other = peer["box"]
        shared = min(box[axis + 2], other[axis + 2]) - max(box[axis], other[axis])
        smaller = min(box[axis + 2] - box[axis], other[axis + 2] - other[axis])
        if smaller <= 0 or shared < 0.6 * smaller or _overlaps(box, other):
            continue
        seen += 1
        value = peer["source"]
        if (
            peer["safe"]
            and not peer.get("conflict")
            and not peer["unknown"]
            and not peer.get("pieces")
            and not peer["partial"]
            and not peer["duplicate_ids"]
            and not peer.get("alternatives")
            and len(peer["line_ids"]) == 1
            and ownership[peer["line_ids"][0]] == 1
            and not any(_overlaps(other, used) for used in support)
            and value == peer["candidate"]
            and pattern.fullmatch(value)
            and len(re.split("[-/]", value)[-1]) == size
        ):
            support.append(other)
    return len(support), seen


def apply_edits(result, review, enabled=True):
    """Resolve all claims cleanly and tag every item with automated triage status."""
    items, lines = review["items"], result["lines"]
    claimed = Counter(
        i for item in items for i in item["line_ids"] + item["duplicate_ids"]
    )
    replacements = {}
    removed = set()
    adopted_items = []
    added_boxes = []

    for item in items:
        item["auto_value"] = None
        item.pop("auto_pieces", None)
        v = item.get("verification")
        if not v or not v.get("passed"):
            continue
        if not enabled or review["state"] != "done" or review["errors"]:
            v.update(passed=False, reason="自動反映オフまたはページの確認が未完了")
            continue
        auto_act = _auto_action(item)
        if not auto_act or v.get("auto_action") != auto_act:
            v.update(passed=False, reason="構造条件が一致せず自動不採用")
            continue
        ids = item["line_ids"]
        if (
            not item["safe"]
            or item["partial"]
            or item["duplicate_ids"]
            or bool(set(item["candidate"] or "") & UNKNOWN_CHARS)
            or item.get("conflict")
            or item.get("detached_mark")
            or item.get("alternatives")
            or (not item.get("pieces") and item.get("context"))
            or not item["candidate"]
            or v.get("char_count") != len(item["candidate"])
        ):
            v.update(passed=False, reason="候補の競合・不明文字のため自動不採用")
            continue
        if auto_act == "missing_add":
            if any(_overlaps(item["box"], bounds(ln["box"])) for ln in lines) or any(
                _overlaps(item["box"], b) for b in added_boxes
            ):
                v.update(passed=False, reason="既存検出行または別追記と重なるため自動不採用")
                continue
            if any(
                _overlaps(item["box"], s["box"])
                for s in result.get("seals", [])
                if s.get("sure")
            ):
                v.update(passed=False, reason="確実な押印枠と重なるため自動不採用")
                continue
            added_boxes.append(item["box"])
            adopted_items.append((auto_act, item))
            continue

        # replace actions: single_replace, fragment_replace, spanning_split
        if (
            any(
                not (0 <= idx < len(lines)) or claimed[idx] != 1 or idx in removed
                for idx in ids
            )
            or "".join(lines[idx]["text"] for idx in ids) != item["source"]
        ):
            v.update(passed=False, reason="元の行が複数の候補と重なるため自動不採用")
            continue
        if any(
            lines[idx].get("vert")
            or lines[idx].get("kind") not in ("印字", None)
            for idx in ids
        ):
            v.update(passed=False, reason="縦書き・手書き・不明文字を含むため自動不採用")
            continue
        own = set(ids)
        if any(
            j not in own and _covered(item["box"], bounds(other["box"]))
            for j, other in enumerate(lines)
        ) or any(
            _overlaps(item["box"], s["box"])
            for s in result.get("seals", [])
            if s.get("sure")
        ):
            v.update(passed=False, reason="別行または押印枠と重なるため自動不採用")
            continue
        if v.get("rule") == "missing_character":
            support, seen = _code_column(item, items, review["rotation"])
            v.update(column_support=support, column_seen=seen)
            if v.get("binary") and (support < 2 or 3 * support < 2 * seen):
                v.update(passed=False, reason="同じ列で書式・桁数が一致する別行が不足")
                continue
            if not v.get("binary") and seen >= 2 and 3 * support < 2 * seen:
                v.update(passed=False, reason="同じ列の書式・桁数と不整合")
                continue
        removed.update(ids)
        replacements[min(ids)] = item["candidate"]
        adopted_items.append((auto_act, item))

    additions = []
    for auto_act, item in adopted_items:
        item.update(auto_value=item["candidate"], needs_review=False)
        if auto_act == "spanning_split":
            item["auto_pieces"] = [
                dict(box=p["box"], kind=p["kind"], text=p["candidate"])
                for p in item["pieces"]
            ]
        elif auto_act == "missing_add":
            additions.append(item["candidate"])

    rows = []
    for i, line in enumerate(lines):
        if i in replacements:
            rows.append(replacements[i])
        if i not in removed:
            rows.append(line["text"])
    rows.extend(additions)

    # Populate machine triage metadata on EVERY item (zero human intervention model)
    triage_counts = Counter()
    advisory_master_count = 0
    for item in items:
        if item.get("auto_value") is not None:
            item.pop("visual_lattice", None)
            item.pop("visual_candidates", None)
            item.pop("master_reference", None)
            item["triage"] = "adopted"
            item["triage_label"] = "自動採用"
            item["triage_reason"] = (item.get("verification") or {}).get("reason") or "複数モデル検証を通過"
        elif item.get("status") == "一致":
            item["triage"] = "matched"
            item["triage_label"] = "初回一致"
            item["triage_reason"] = "初回全体OCRと再読モデルが一致"
        else:
            item["triage"] = "rejected"
            item["triage_label"] = (
                "自動不採用（初回読み維持）"
                if item.get("source")
                else "自動不採用（追記見送り）"
            )
            item["triage_reason"] = (
                (item.get("verification") or {}).get("reason")
                or (item["reasons"][0] if item.get("reasons") else item.get("status", "基準外"))
            )
            if item.get("master_reference"):
                advisory_master_count += 1
        triage_counts[item["triage"]] += 1

    review.update(
        auto_policy=POLICY,
        auto_enabled=bool(enabled),
        auto_applied=len(adopted_items),
        text="\n".join(rows),
        needs_review=sum(i["needs_review"] for i in items),
        advisory_master_count=advisory_master_count,
        triage_counts=dict(
            adopted=triage_counts["adopted"],
            matched=triage_counts["matched"],
            rejected=triage_counts["rejected"],
        ),
    )
