"""Exact CTC forward forced scoring, visual/CTC feature extraction, Japanese PairCheck wrapper,
and intra-document peer corroboration for the 5-proposal evaluation.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "ocr"
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))

import demo_autofill as af  # noqa: E402
from field_audit.observe import rule_mask  # noqa: E402
from field_audit.pair_check import H as PAIR_H, W as PAIR_W, patch as extract_patch  # noqa: E402
from field_audit.vision import prepare  # noqa: E402
from ocr_pipe import LineReader  # noqa: E402

UNKNOWN_CHARS = frozenset("□■?\ufffd〓")


MODEL_LAG_32PX = {"paper": 12.15, "hard": 12.15, "print": 0.0}


def tight_text_band(ink: np.ndarray) -> tuple[int, int, int, int]:
    """Locate a tight text-row bounding box (x, y, w, h) suppressing border rules and outer specks."""
    h, w = ink.shape
    mask = (ink > 52).copy()
    if not mask.any():
        return (0, 0, w, h)
    # Suppress outer vertical and horizontal border rules before row/col projection
    cfrac = mask.mean(axis=0)
    rfrac = mask.mean(axis=1)
    edge_x = max(1, int(round(0.15 * w)))
    edge_y = max(1, int(round(0.22 * h)))
    for rx in range(edge_x):
        if cfrac[rx] > 0.62:
            mask[:, rx] = False
        if cfrac[w - 1 - rx] > 0.62:
            mask[:, w - 1 - rx] = False
    for ry in range(edge_y):
        if rfrac[ry] > 0.68:
            mask[ry, :] = False
        if rfrac[h - 1 - ry] > 0.68:
            mask[h - 1 - ry, :] = False
    if not mask.any():
        return (0, 0, w, h)
    rcnt = mask.sum(axis=1)
    # Use gentle row threshold on normal crops, slightly stricter on tall padded crops (e.g. 01_print)
    thr = max(4, int(round(0.03 * w))) if h >= 30 else max(2, int(round(0.008 * w)))
    active = rcnt >= thr
    ys = np.flatnonzero(active)
    if not ys.size:
        bx, by, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
        return (int(bx), int(by), int(bw), int(bh))
    # Bridge row gaps <= 4 px (multi-stroke kanji) and select highest-mass contiguous band
    bands: list[tuple[int, int, int]] = []
    y0 = int(ys[0])
    y_prev = y0
    for yy in ys[1:]:
        yi = int(yy)
        if yi - y_prev > 5:
            bands.append((y0, y_prev + 1, int(rcnt[y0 : y_prev + 1].sum())))
            y0 = yi
        y_prev = yi
    bands.append((y0, y_prev + 1, int(rcnt[y0 : y_prev + 1].sum())))
    mid = 0.5 * h
    by0, by1, _ = max(bands, key=lambda b: b[2] - 0.5 * abs(0.5 * (b[0] + b[1]) - mid))
    # Restore faint top/bottom rows directly attached (±2 px) to the chosen band so thin bars aren't clipped
    while by0 > 0 and rcnt[by0 - 1] >= 1 and rfrac[by0 - 1] <= 0.68:
        by0 -= 1
        if by1 - by0 >= h:
            break
    while by1 < h and rcnt[by1] >= 1 and rfrac[by1] <= 0.68:
        by1 += 1
        if by1 - by0 >= h:
            break
    if by1 - by0 < 4:
        bx, by, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
        return (int(bx), int(by), int(bw), int(bh))
    sub = mask[by0:by1, :]
    xs = np.flatnonzero(sub.sum(axis=0) >= (2 if (by1 - by0) >= 16 else 1))
    if not xs.size:
        xs = np.flatnonzero(sub.any(axis=0))
    if not xs.size:
        return (0, by0, w, by1 - by0)
    bx0, bx1 = int(xs[0]), int(xs[-1]) + 1
    return (bx0, by0, max(1, bx1 - bx0), max(1, by1 - by0))


def align_char_centers(
    text_len: int,
    band: tuple[int, int, int, int],
    meta0: dict,
    ink_w: int,
    loc_model: dict | None,
    loc_model_name: str = "paper",
) -> tuple[list[float], list[float], float]:
    """Map CTC peak frames to ink x-coords using per-model TRAIN-calibrated emission lag."""
    bx, _by, bw, _bh = band
    L = max(1, text_len)
    cell_w = bw / float(L)
    cx_geom = [bx + (k + 0.5) * cell_w for k in range(L)]
    if loc_model is None or len(loc_model.get("peaks") or ()) != text_len:
        return cx_geom, list(cx_geom), 0.0
    ib_x, _ib_y, ib_w, ib_h = meta0["ink_box"]
    dx_pad = round(0.35 * ib_h)
    vx0 = max(0, ib_x - dx_pad)
    vx1 = min(ink_w, ib_x + ib_w + dx_pad)
    vw = max(1, vx1 - vx0)
    scale_inv = vw / max(1, loc_model["w0"])
    lag_32 = MODEL_LAG_32PX.get(loc_model_name, 0.0)
    cx_raw = [
        vx0 + ((loc_model["peaks"][k][0] + 0.5) * loc_model["w_pad"] / loc_model["T_full"]) * scale_inv
        for k in range(L)
    ]
    cx_final = [
        float(np.clip(cx_raw[k] - lag_32 * scale_inv, 2.0, max(2.0, ink_w - 2.0)))
        for k in range(L)
    ]
    return cx_final, cx_raw, lag_32 * scale_inv


class JPPairChecker:
    """Wrapper around experimental jp_pairs.onnx."""

    def __init__(self, model_dir: Path, threads: int = 2):
        meta = json.loads((model_dir / "jp_pairs.json").read_text(encoding="utf-8"))
        self.alphabet: list[str] = meta["alphabet"]
        self.char_to_idx: dict[str, int] = {ch: i for i, ch in enumerate(self.alphabet)}
        self.other_idx = len(self.alphabet)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(model_dir / "jp_pairs.onnx"), opts, providers=["CPUExecutionProvider"])

    def predict(self, patches: list[np.ndarray]) -> np.ndarray:
        if not patches:
            return np.zeros((0, len(self.alphabet) + 1), dtype=np.float32)
        arr = np.asarray(patches, dtype=np.float32)[:, None] / 255.0
        (logits,) = self.sess.run(["logits"], {"ink": arr})
        mx = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - mx)
        return e / e.sum(axis=1, keepdims=True)


def forward_pass_full(rdr: LineReader, crops: list[np.ndarray]) -> list[dict]:
    """Run LineReader backbone ONCE per crop and return embedding, valid T, full-vocab LSE,
    top-2 token info, frame entropies, and greedy string with peak frame indices.
    """
    if not crops:
        return []
    W_t, b_v, _tau = rdr.head
    outputs = []
    for crop in crops:
        h, w0 = crop.shape
        w = (w0 + 16 + 15) // 16 * 16
        x = np.ones((1, 1, 32, w), np.float32)
        x[0, 0, :, :w0] = crop.astype(np.float32) / 255.0
        f, zb = rdr.sess.run(None, {"image": x})
        T = zb.shape[1]
        n = min(T, (w0 * T + w - 1) // w + 1)
        emb = f[0, :, :n].T  # [n, D]
        logits = emb @ W_t + b_v  # [n, V]
        mx = logits.max(axis=1, keepdims=True)
        exp_z = np.exp(logits - mx)
        sum_z = exp_z.sum(axis=1, keepdims=True)
        lse = (mx + np.log(sum_z))[:, 0]  # [n]
        probs = exp_z / sum_z
        # Greedy decode + per-char peak frame
        row = logits.argmax(axis=1)
        pm = probs[np.arange(n), row]
        nb = row > 0
        first = nb.copy()
        first[1:] &= row[1:] != row[:-1]
        pos = np.nonzero(first)[0]
        chars_out = []
        peaks = []  # (tb, ch_id, p1, p2, id2, margin_p, ent)
        for p0 in pos:
            cid = int(row[p0])
            p1_i = int(p0) + 1
            while p1_i < n and row[p1_i] == cid:
                p1_i += 1
            tb = int(p0) + int(np.argmax(pm[p0:p1_i]))
            row_p = probs[tb]
            # Top-2 non-blank tokens
            nb_p = row_p[1:]
            top2_idx = np.argpartition(nb_p, -2)[-2:] + 1
            top2_idx = top2_idx[np.argsort(-row_p[top2_idx])]
            id1, id2 = int(top2_idx[0]), int(top2_idx[1])
            pv1, pv2 = float(row_p[id1]), float(row_p[id2])
            # Shannon entropy over full vocab at peak frame
            nz = row_p > 1e-12
            ent = float(-(row_p[nz] * np.log(row_p[nz])).sum())
            chars_out.append(rdr.chars[cid - 1])
            peaks.append((tb, cid, pv1, pv2, id2, pv1 - pv2, ent))
        greedy = "".join(chars_out)
        conf_mean = float(pm[nb].mean()) if nb.any() else 0.0
        outputs.append(
            dict(
                emb=emb,
                logits=logits,
                lse=lse,
                n=n,
                w_pad=w,
                w0=w0,
                T_full=T,
                greedy=greedy,
                conf=conf_mean,
                peaks=peaks,
            )
        )
    return outputs


def ctc_score_subset(lse: np.ndarray, logits: np.ndarray, char_map: dict[str, int], text: str) -> float:
    """Exact CTC forward log-probability for `text` using precomputed full-vocab `lse`."""
    try:
        seq = [char_map[ch] for ch in text]
    except KeyError:
        return -1e6
    if not seq:
        return -1e6
    T = logits.shape[0]
    L = 2 * len(seq) + 1
    ext = [0] * L
    for i, c in enumerate(seq):
        ext[2 * i + 1] = c
    lp = logits[:, ext] - lse[:, None]  # [T, L] exact log-probs!
    NEG = -1e18
    alpha = np.full(L, NEG, dtype=np.float64)
    alpha[0] = lp[0, 0]
    if L > 1:
        alpha[1] = lp[0, 1]
    for t in range(1, T):
        a0 = alpha
        a1 = np.full(L, NEG, dtype=np.float64)
        a1[1:] = alpha[:-1]
        a2 = np.full(L, NEG, dtype=np.float64)
        for s in range(2, L):
            if ext[s] != 0 and ext[s] != ext[s - 2]:
                a2[s] = alpha[s - 2]
        nxt = np.logaddexp(np.logaddexp(a0, a1), a2) + lp[t]
        alpha = nxt
    res = alpha[L - 1]
    if L > 1:
        res = np.logaddexp(res, alpha[L - 2])
    return float(res)


class JPAnalyzer:
    """Unified extractor for Baseline, Proposal 1 (CTC), 2 (ML features), 3 (jp_pairs), 4 (doc), 5 (lattice)."""

    def __init__(self, pair_model_dir: Path | None = None, threads: int = 2):
        self.readers = {
            "print": LineReader(str(OCR_DIR / "models/line_print_only/line_body.onnx"), threads=threads, fix=False),
            "paper": LineReader(str(OCR_DIR / "models/line_paper_clean/line_body.onnx"), threads=threads, fix=False),
            "hard": LineReader(str(OCR_DIR / "models/h1_clean/line_body.onnx"), threads=threads, fix=False),
        }
        self.char_maps = {
            nm: {ch: i + 1 for i, ch in enumerate(rdr.chars)}
            for nm, rdr in self.readers.items()
        }
        self.pair_checker = JPPairChecker(pair_model_dir, threads=threads) if pair_model_dir else None

    def analyze_item(
        self,
        im_bgr: np.ndarray,
        gray_page: np.ndarray,
        page_dark: np.ndarray,
        box: list[int],
        rot: int,
        src: str,
        doc_peers: dict[str, int] | None = None,
    ) -> dict | None:
        """Extract all signals and timings for one short JP line box."""
        t0 = time.perf_counter()
        x1, y1, x2, y2 = box
        if x2 <= x1 + 3 or y2 <= y1 + 3:
            return None
        border0 = rule_mask(page_dark, box)
        crop_bgr = im_bgr[y1:y2, x1:x2]
        meta0, ink0, _ = prepare(crop_bgr, rot, border0)
        if meta0["blank"] or meta0["stamp"] or meta0["contrast"] < 30.0:
            return None
        views = af._line_views(gray_page, box, rot, meta0["ink_box"])
        if views is None:
            return None

        # --- Stage A: 3 models x 2 views (same cost as current baseline gate) ---
        view_outs = {}
        greedy_all = []
        for nm, rdr in self.readers.items():
            outs = forward_pass_full(rdr, list(views))
            view_outs[nm] = outs
            greedy_all.extend([o["greedy"] for o in outs])
        t_base_ms = (time.perf_counter() - t0) * 1000.0

        # Check current print-consensus-4 baseline verdict
        cand_base = greedy_all[0]
        base_ok = False
        if (
            cand_base
            and 2 <= len(cand_base) <= 16
            and not meta0["binary"]
            and meta0["contrast"] >= 65.0
            and not any(ch in "¥￥" for ch in src + cand_base)
            and not any(ch in "\r\n\t□■?\ufffd〓" for ch in cand_base)
            and not af._jp_only_confusable_diff(src, cand_base)
            and all(w == cand_base for w in greedy_all)
        ):
            per_m = {
                nm: (
                    min(o["conf"] for o in view_outs[nm]),
                    max(o["conf"] for o in view_outs[nm]),
                )
                for nm in ("print", "paper", "hard")
            }
            base_ok = min(pm[0] for pm in per_m.values()) >= 0.96 or (
                per_m["paper"][0] >= 0.975
                and per_m["hard"][0] >= 0.975
                and per_m["print"][0] >= 0.88
                and per_m["print"][1] >= 0.92
            )

        # --- Stage B (Proposal 1): Candidate pool + exact CTC forward scoring ---
        t1 = time.perf_counter()
        pool: list[str] = []
        seen_c = set()

        def add_cand(s: str):
            if s and 1 <= len(s) <= 18 and not (set(s) & UNKNOWN_CHARS) and s not in seen_c:
                pool.append(s)
                seen_c.add(s)

        for g in greedy_all:
            add_cand(g)
        if src and not (set(src) & UNKNOWN_CHARS):
            add_cand(src)

        # Add 1-char substitutions from uncertain top-2 CTC peak frames (always at least weakest frame!)
        sub_cands: list[tuple[float, str]] = []
        for nm, rdr in self.readers.items():
            o = view_outs[nm][0]  # tight view
            gw = o["greedy"]
            for ci, (_tb, _c1, pv1, pv2, id2, mg_p, _ent) in enumerate(o["peaks"]):
                if ci < len(gw):
                    ch2 = rdr.chars[id2 - 1]
                    if ch2 != gw[ci] and ch2 not in UNKNOWN_CHARS and ch2.strip():
                        alt = gw[:ci] + ch2 + gw[ci + 1 :]
                        sub_cands.append((pv2, alt))
        sub_cands.sort(key=lambda x: -x[0])
        for pv2, alt in sub_cands:
            if pv2 >= 0.03 or len(pool) < 2:
                add_cand(alt)
            if len(pool) >= 10:
                break

        if not pool:
            return None
        # Compute exact CTC forward log-probability for every candidate across all 3 models x 2 views
        ctc_scores: dict[str, dict[str, float]] = {}  # model -> cand -> mean(tight, wide)
        ctc_tight: dict[str, dict[str, float]] = {}
        ctc_wide: dict[str, dict[str, float]] = {}
        for nm in ("print", "paper", "hard"):
            cm = self.char_maps[nm]
            o_t, o_w = view_outs[nm]
            ctc_tight[nm] = {c: ctc_score_subset(o_t["lse"], o_t["logits"], cm, c) for c in pool}
            ctc_wide[nm] = {c: ctc_score_subset(o_w["lse"], o_w["logits"], cm, c) for c in pool}
            ctc_scores[nm] = {c: 0.5 * (ctc_tight[nm][c] + ctc_wide[nm][c]) for c in pool}

        # Combined visual ranking across all 3 models (equal-weight mean log-prob)
        mean_ctc = {c: (ctc_scores["print"][c] + ctc_scores["paper"][c] + ctc_scores["hard"][c]) / 3.0 for c in pool}
        ranked = sorted(pool, key=lambda c: -mean_ctc[c])
        top = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        per_model_top = {nm: max(pool, key=lambda c: ctc_scores[nm][c]) for nm in ("print", "paper", "hard")}
        per_model_margin = {}
        per_model_nll = {}
        per_model_view_diff = {}
        for nm in ("print", "paper", "hard"):
            s_top = ctc_scores[nm][top]
            other_scores = [ctc_scores[nm][c] for c in pool if c != top]
            s_2nd = max(other_scores) if other_scores else -50.0
            per_model_margin[nm] = float(s_top - s_2nd)
            per_model_nll[nm] = float(-s_top / max(1, len(top)))
            per_model_view_diff[nm] = float(abs(ctc_tight[nm][top] - ctc_wide[nm][top]))

        min_ctc_margin = min(per_model_margin.values())
        mean_ctc_margin = sum(per_model_margin.values()) / 3.0
        max_ctc_nll = max(per_model_nll.values())
        mean_ctc_nll = sum(per_model_nll.values()) / 3.0
        models_top_agree = sum(1 for nm in ("print", "paper", "hard") if per_model_top[nm] == top)
        greedy_agree = sum(1 for g in greedy_all if g == top)
        paper_hard_vs_print_disagree = int(
            per_model_top["paper"] == per_model_top["hard"] and per_model_top["print"] != per_model_top["paper"]
        )

        # Peak frame stats (minimum margin, max entropy, min/2nd-min peak prob)
        all_p1, all_mg, all_ent = [], [], []
        for nm in ("print", "paper", "hard"):
            for o in view_outs[nm]:
                for _tb, _c1, pv1, _pv2, _id2, mg_p, ent in o["peaks"]:
                    all_p1.append(pv1)
                    all_mg.append(mg_p)
                    all_ent.append(ent)
        all_p1_sorted = sorted(all_p1) if all_p1 else [0.0]
        min_p1 = all_p1_sorted[0]
        second_min_p1 = all_p1_sorted[1] if len(all_p1_sorted) > 1 else min_p1
        min_mg = min(all_mg) if all_mg else 0.0
        max_ent = max(all_ent) if all_ent else 5.0
        t_ctc_ms = (time.perf_counter() - t1) * 1000.0

        # --- Stage C (Proposal 3): Japanese PairCheck on disputed / weakest character positions ---
        t2 = time.perf_counter()
        pair_min_ratio = 1.0
        pair_min_p = 1.0
        pair_min_logodds = 6.0
        pair_covered = 0
        pair_checked_positions = []
        pair_char_scores: dict[str, float] = {c: 0.0 for c in pool}  # log-prob sum over checked positions
        pair_rerank_top = top
        pair_rerank_min_ratio = 0.0
        pair_rerank_min_p = 0.0
        pair_rerank_covered = 0

        if self.pair_checker is not None:
            # Find positions where top vs runner-up (or other equal-len candidates) differ
            equal_cands = [c for c in pool if len(c) == len(top)]
            diff_pos = [
                k for k in range(len(top))
                if any(c[k] != top[k] for c in equal_cands)
            ]
            # Pick localization reference model (prefer print: ~0px lag; else paper/hard with -12.15px lag correction)
            loc_model = None
            loc_model_name = "paper"
            for nm in ("print", "paper", "hard"):
                if len(view_outs[nm][0]["peaks"]) == len(top):
                    loc_model = view_outs[nm][0]
                    loc_model_name = nm
                    break
            if diff_pos:
                # Use tight text-row band + TRAIN-calibrated per-model CTC lag correction
                ink_h, ink_w = ink0.shape
                band = tight_text_band(ink0)
                if band[3] >= 4:
                    cx_final, cx_raw, est_lag = align_char_centers(len(top), band, meta0, ink_w, loc_model, loc_model_name)
                    shifts = (-1.5, 0.0, 1.5)
                    patches = []
                    pos_list = []
                    for pos_k in diff_pos:
                        for dx in shifts:
                            patches.append(extract_patch(ink0, band, cx_final[pos_k] + dx, height=24))
                        pos_list.append(pos_k)
                    probs_all = self.pair_checker.predict(patches)
                    # Average softmax probabilities across the 3 horizontal micro-shifts
                    n_s = len(shifts)
                    probs = probs_all.reshape(len(pos_list), n_s, -1).mean(axis=1)
                    ratios = []
                    p_targets = []
                    logodds = []
                    pos_probs = {}
                    for pi, pos_k in enumerate(pos_list):
                        pr = probs[pi]
                        pos_probs[pos_k] = pr
                        ch_t = top[pos_k]
                        idx_t = self.pair_checker.char_to_idx.get(ch_t)
                        alt_chars = sorted({c[pos_k] for c in equal_cands if c[pos_k] != ch_t})
                        alt_in = [self.pair_checker.char_to_idx[a] for a in alt_chars if a in self.pair_checker.char_to_idx]
                        if idx_t is not None and alt_in:
                            pt = float(pr[idx_t])
                            pa = max(float(pr[ai]) for ai in alt_in)
                            rat = pt / max(1e-7, pt + pa)
                            lo = math.log(max(pt, 1e-6) / max(pa, 1e-6))
                            ratios.append(rat)
                            p_targets.append(pt)
                            logodds.append(lo)
                            pair_checked_positions.append(dict(
                                pos=pos_k, target=ch_t, alts=alt_chars,
                                p_target=round(pt, 4), p_alt=round(pa, 4), ratio=round(rat, 4),
                                cx_raw=round(cx_raw[pos_k], 2), cx_aligned=round(cx_final[pos_k], 2),
                                lag_px=round(est_lag, 2), band=list(band),
                            ))
                        # Always accumulate log-prob across checked diff positions for equal-length reranking
                        for c in equal_cands:
                            ci_c = self.pair_checker.char_to_idx.get(c[pos_k])
                            if ci_c is not None:
                                pair_char_scores[c] += math.log(max(float(pr[ci_c]), 1e-5))
                            else:
                                pair_char_scores[c] += math.log(max(float(pr[self.pair_checker.other_idx]), 1e-5))
                    if ratios:
                        pair_covered = 1
                        pair_min_ratio = min(ratios)
                        pair_min_p = min(p_targets)
                        pair_min_logodds = min(logodds)
                    # Compute visual CTC posterior (raw, without pair) to shortlist rerank candidates
                    ctc_logits = np.array([mean_ctc[c] for c in equal_cands], dtype=np.float64)
                    ctc_logits -= ctc_logits.max()
                    ctc_p_eq = np.exp(ctc_logits)
                    ctc_p_eq /= ctc_p_eq.sum()
                    shortlist = [c for c, pv in zip(equal_cands, ctc_p_eq) if pv >= 0.08]
                    if len(shortlist) >= 2:
                        rr_best = max(shortlist, key=lambda c: pair_char_scores[c])
                        rr_ratios, rr_ps = [], []
                        for pos_k in pos_list:
                            ch_r = rr_best[pos_k]
                            alt_r = sorted({c[pos_k] for c in equal_cands if c[pos_k] != ch_r})
                            if not alt_r:
                                continue
                            ir = self.pair_checker.char_to_idx.get(ch_r)
                            ain = [self.pair_checker.char_to_idx[a] for a in alt_r if a in self.pair_checker.char_to_idx]
                            if ir is not None and ain:
                                pr = pos_probs[pos_k]
                                pt_r = float(pr[ir])
                                pa_r = max(float(pr[ai]) for ai in ain)
                                rr_ratios.append(pt_r / max(1e-7, pt_r + pa_r))
                                rr_ps.append(pt_r)
                        if rr_ratios:
                            pair_rerank_top = rr_best
                            pair_rerank_min_ratio = min(rr_ratios)
                            pair_rerank_min_p = min(rr_ps)
                            pair_rerank_covered = 1
        t_pair_ms = (time.perf_counter() - t2) * 1000.0

        # --- Stage D (Proposal 4): Intra-document clean peer corroboration ---
        t3 = time.perf_counter()
        doc_peer_count = int(doc_peers.get(top, 0)) if doc_peers else 0
        doc_support = int(doc_peer_count >= 1)
        t_doc_ms = (time.perf_counter() - t3) * 1000.0

        # --- Stage E (Proposal 5): Rule-Zero visual posterior distribution for lattice ---
        # Visual posterior over `pool` using calibrated alpha=1.0 on mean CTC + optional beta=0.35 on pair_char_scores
        vis_logits = np.array([mean_ctc[c] + 0.35 * pair_char_scores[c] for c in pool], dtype=np.float64)
        vis_logits -= vis_logits.max()
        vis_probs = np.exp(vis_logits)
        vis_probs /= vis_probs.sum()
        lattice = sorted(
            [dict(text=c, p_vis=float(p), ctc=round(mean_ctc[c], 3), pair_lp=round(pair_char_scores[c], 3)) for c, p in zip(pool, vis_probs)],
            key=lambda x: -x["p_vis"],
        )

        # Geometry features
        eff_rows = float(meta0["effective_rows"])
        ib_w = float(meta0["ink_box"][2])
        ib_h = float(meta0["ink_box"][3])
        char_w = ib_w / max(1, len(top))
        squash_ratio = char_w / max(1.0, ib_h)
        ink_density = float(meta0["ink_pixels"]) / max(1.0, ib_w * ib_h)

        feat = dict(
            ctc_margin_min=min_ctc_margin,
            ctc_margin_mean=mean_ctc_margin,
            ctc_margin_print=per_model_margin["print"],
            ctc_margin_paper=per_model_margin["paper"],
            ctc_margin_hard=per_model_margin["hard"],
            ctc_nll_max=max_ctc_nll,
            ctc_nll_mean=mean_ctc_nll,
            ctc_nll_print=per_model_nll["print"],
            ctc_nll_paper=per_model_nll["paper"],
            ctc_nll_hard=per_model_nll["hard"],
            models_top_agree=float(models_top_agree),
            greedy_agree=float(greedy_agree),
            paper_hard_vs_print=float(paper_hard_vs_print_disagree),
            view_diff_max=max(per_model_view_diff.values()),
            min_p1=min_p1,
            second_min_p1=second_min_p1,
            min_mg=min_mg,
            max_ent=max_ent,
            eff_rows=eff_rows,
            squash_ratio=squash_ratio,
            contrast=float(meta0["contrast"]),
            binary=float(meta0["binary"]),
            ink_density=ink_density,
            src_unknown=float(bool(set(src) & UNKNOWN_CHARS)),
            length=float(len(top)),
            # Proposal 3 features (added only for +pair models)
            pair_covered=float(pair_covered),
            pair_min_ratio=float(pair_min_ratio),
            pair_min_p=float(pair_min_p),
            pair_min_logodds=float(pair_min_logodds),
        )

        return dict(
            source=src,
            top=top,
            runner=runner,
            greedy_all=greedy_all,
            base_candidate=cand_base,
            base_ok=bool(base_ok),
            per_model_top=per_model_top,
            per_model_margin={k: round(v, 4) for k, v in per_model_margin.items()},
            per_model_nll={k: round(v, 4) for k, v in per_model_nll.items()},
            ctc_scores={nm: {c: round(v, 3) for c, v in d.items()} for nm, d in ctc_scores.items()},
            pair_checked=pair_checked_positions,
            pair_covered=bool(pair_covered),
            pair_min_ratio=round(pair_min_ratio, 4),
            pair_min_p=round(pair_min_p, 4),
            pair_min_logodds=round(pair_min_logodds, 4),
            pair_rerank_top=pair_rerank_top,
            pair_rerank_covered=bool(pair_rerank_covered),
            pair_rerank_min_ratio=round(pair_rerank_min_ratio, 4),
            pair_rerank_min_p=round(pair_rerank_min_p, 4),
            doc_peer_count=doc_peer_count,
            doc_support=bool(doc_support),
            lattice=lattice,
            features=feat,
            timing_ms=dict(
                base=round(t_base_ms, 3),
                ctc=round(t_ctc_ms, 3),
                pair=round(t_pair_ms, 3),
                doc=round(t_doc_ms, 3),
            ),
        )


def collect_doc_peers(page_results: list[dict], exclude_page_idx: int, exclude_box: list[int] | None = None) -> Counter[str]:
    """Collect clean high-confidence peer strings across all lines of the same 2-page document."""
    peers: Counter[str] = Counter()
    for pi, res in enumerate(page_results):
        for ln in res.get("lines", []):
            txt = ln.get("text", "")
            if not txt or len(txt) < 2 or len(txt) > 16:
                continue
            if ln.get("has_unknown") or (set(txt) & UNKNOWN_CHARS):
                continue
            if float(ln.get("conf") or 0.0) < 0.96:
                continue
            if ln.get("script") != "日本語":
                continue
            if pi == exclude_page_idx and exclude_box is not None:
                pts = ln["box"]
                bx = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
                if min(bx[2], exclude_box[2]) > max(bx[0], exclude_box[0]) and min(bx[3], exclude_box[3]) > max(bx[1], exclude_box[1]):
                    continue
            peers[txt] += 1
    return peers


def format_lattice(lattice: list[dict], p_floor: float = 0.05) -> str:
    """Emit bracketed visual candidate string (Rule-Zero OCR layer), e.g., 新{聞|閲|関}図書費."""
    kept = [x["text"] for x in lattice if x["p_vis"] >= p_floor]
    if not kept:
        kept = [lattice[0]["text"]]
    if len(kept) == 1:
        return kept[0]
    if len({len(s) for s in kept}) != 1:
        return "{" + "|".join(kept[:4]) + "}"
    L = len(kept[0])
    out = []
    for k in range(L):
        opts = list(dict.fromkeys(s[k] for s in kept[:5]))
        if len(opts) == 1:
            out.append(opts[0])
        else:
            out.append("{" + "|".join(opts) + "}")
    return "".join(out)
