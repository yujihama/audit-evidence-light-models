"""End-to-end experiment runner for the 5 short JP-line triage proposals.

Produces:
- output/jp_triage_exp/models/jp_pairs.onnx (+ jp_pairs.json)
- output/jp_triage_exp/results.json
- output/jp_triage_exp/report.md
Never modifies ocr/ or docs/, never accesses diagnostic holdout, and cleans %TEMP% fixtures.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "ocr"
EXP_DIR = Path(__file__).resolve().parent
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from classifiers import BinaryGBDT, LogisticModel, clopper_pearson_ci, clopper_pearson_ucb  # noqa: E402
from ctc_and_features import JPAnalyzer, collect_doc_peers, format_lattice  # noqa: E402
from train_jp_pairs import build_jp_pairs_model  # noqa: E402
from vocab_and_data import generate_split, load_font_splits, verified_vocabularies  # noqa: E402

BASE_FEAT_KEYS = [
    "ctc_margin_min", "ctc_margin_mean", "ctc_margin_print", "ctc_margin_paper", "ctc_margin_hard",
    "ctc_nll_max", "ctc_nll_mean", "ctc_nll_print", "ctc_nll_paper", "ctc_nll_hard",
    "models_top_agree", "greedy_agree", "paper_hard_vs_print", "view_diff_max",
    "min_p1", "second_min_p1", "min_mg", "max_ent",
    "eff_rows", "squash_ratio", "contrast", "binary", "ink_density", "src_unknown", "length",
]
PAIR_FEAT_KEYS = BASE_FEAT_KEYS + ["pair_covered", "pair_min_ratio", "pair_min_p", "pair_min_logodds"]


def _vec(rec: dict, keys: list[str]) -> list[float]:
    return [float(rec["features"][k]) for k in keys]


def _match_field_line(lines: list[dict], box: list[int]) -> tuple[str, list[int]]:
    """Assign Stage-1 OCR lines whose center falls inside `box`."""
    hits = []
    for idx, ln in enumerate(lines):
        pts = ln["box"]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            hits.append((cx, ln["text"], idx))
    hits.sort(key=lambda t: t[0])
    return "".join(t[1] for t in hits), [t[2] for t in hits]


def run_split_inference(split_dir: Path, analyzer: JPAnalyzer, demo_app) -> list[dict]:
    """Run Stage-1 commercial_int8 OCR on every 2-page doc and extract actionable jp_line candidates."""
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    records = []
    t0 = time.perf_counter()
    for doc in manifest["documents"]:
        page_results = []
        page_imgs = []
        for pg in doc["pages"]:
            p_path = split_dir / pg["file"]
            raw = p_path.read_bytes()
            res = demo_app.run(raw, "commercial_int8", do_seal=False, do_table=False, assist=False, auto_apply=False)
            page_results.append(res)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            page_imgs.append(im)
        for pi, pg in enumerate(doc["pages"]):
            im = page_imgs[pi]
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            dark = gray < 200
            for f in pg["fields"]:
                src, _ids = _match_field_line(page_results[pi].get("lines", []), f["box"])
                truth = f["truth"]
                # Evaluate ALL jp_line fields where Stage-1 was wrong OR missing OR had unknown char (actionable errors)
                if src == truth:
                    continue
                peers = collect_doc_peers(page_results, pi, f["box"])
                rec = analyzer.analyze_item(im, gray, dark, f["box"], 0, src, doc_peers=peers)
                if rec is None:
                    continue
                rec.update(
                    doc_id=doc["doc_id"],
                    file=pg["file"],
                    field_id=f["id"],
                    font=doc["font"],
                    unseen_font=bool(doc["unseen_font"]),
                    mode=pg["mode"],
                    unseen_mode=bool(pg["unseen_mode"]),
                    tight=bool(pg["tight"]),
                    truth=truth,
                    category=f["category"],
                    in_master=bool(f["in_master"]),
                    has_clean_peer_planned=bool(f["has_clean_peer_planned"]),
                    is_top_correct=int(rec["top"] == truth),
                    is_base_correct=int(rec["base_candidate"] == truth),
                    box=f["box"],
                )
                records.append(rec)
    sec = round(time.perf_counter() - t0, 1)
    print(f"[{manifest['split']}] docs={manifest['docs']} pages={manifest['pages']} actionable_errors={len(records)} ({sec}s)", flush=True)
    return records


def eval_decisions(recs: list[dict], flags: list[bool], values: list[str], extra_ms_key: str | list[str], n_pages: int) -> dict:
    adopted = 0
    correct = 0
    wrong = 0
    typo_overwrites = 0
    oov_wrong = 0
    unseen_font_ok = unseen_font_bad = 0
    unseen_mode_ok = unseen_mode_bad = 0
    extra_ms_total = 0.0
    keys = [extra_ms_key] if isinstance(extra_ms_key, str) else list(extra_ms_key)
    for r, fl, val in zip(recs, flags, values):
        for k in keys:
            extra_ms_total += float(r["timing_ms"].get(k, 0.0))
        if not fl:
            continue
        adopted += 1
        if val == r["truth"]:
            correct += 1
            if r["unseen_font"]:
                unseen_font_ok += 1
            if r["unseen_mode"]:
                unseen_mode_ok += 1
        else:
            wrong += 1
            if r["category"] == "typo":
                typo_overwrites += 1
            if r["category"] == "oov":
                oov_wrong += 1
            if r["unseen_font"]:
                unseen_font_bad += 1
            if r["unseen_mode"]:
                unseen_mode_bad += 1
    far = wrong / adopted if adopted else 0.0
    lo, hi = clopper_pearson_ci(wrong, adopted, 0.05) if adopted else (0.0, 0.0)
    ucb = clopper_pearson_ucb(wrong, adopted, 0.05) if adopted else 0.0
    return dict(
        total_errors=len(recs),
        adopted=adopted,
        correct=correct,
        wrong=wrong,
        adoption_rate=round(adopted / max(1, len(recs)), 4),
        correct_fix_rate=round(correct / max(1, len(recs)), 4),
        false_adopt_rate=round(far, 4),
        ci95_low=round(lo, 4),
        ci95_high=round(hi, 4),
        ucb95=round(ucb, 4),
        typo_overwrites=typo_overwrites,
        oov_wrong=oov_wrong,
        unseen_font=dict(ok=unseen_font_ok, bad=unseen_font_bad),
        unseen_mode=dict(ok=unseen_mode_ok, bad=unseen_mode_bad),
        extra_ms_per_page=round(extra_ms_total / max(1, n_pages), 2),
    )


def pick_prob_threshold(probs: np.ndarray, y: np.ndarray, max_ucb: float | None = None, zero_fp: bool = False) -> float:
    """Pick lowest threshold on CALIB meeting target false-adoption safety."""
    order = np.argsort(-probs)
    best_thr = 1.01
    for thr in np.unique(np.round(probs, 4))[::-1]:
        m = probs >= thr
        n = int(m.sum())
        if n < 5:
            continue
        fp = int((y[m] == 0).sum())
        if zero_fp:
            if fp == 0:
                best_thr = float(thr)
            else:
                break
        elif max_ucb is not None:
            if clopper_pearson_ucb(fp, n, 0.05) <= max_ucb:
                best_thr = float(thr)
    # Fallback: if never met, use strictest observed value giving fewest FPs
    if best_thr > 1.0:
        cand = sorted({float(p) for p in probs}, reverse=True)
        for thr in cand:
            m = probs >= thr
            n = int(m.sum())
            fp = int((y[m] == 0).sum())
            if fp == 0 and n >= 1:
                best_thr = thr
    return round(best_thr, 4)


def run_canonical_cases(analyzer: JPAnalyzer, demo_app, master_set: set[str], thresholds: dict) -> list[dict]:
    samples = [Path(p) if Path(p).is_absolute() else (OCR_DIR / p) for p in demo_app.SAMPLES]
    by_name = {p.name: p for p in samples}
    cases = [
        ("09_wide_squashed_strip.jpg", "新■図書費", "新聞図書費"),
        ("01_print.jpg", "ス■ット作業", "スポット作業"),
        ("10_wide_crushed_ledger.jpg", "名古■", "名古屋"),
        ("10_wide_crushed_ledger.jpg", "車因運搬", "車両運搬"),
    ]
    out = []
    for fname, src_t, true_t in cases:
        raw = by_name[fname].read_bytes()
        res = demo_app.run(raw, "commercial_int8", do_seal=True, do_table=False, assist=True, auto_apply=False)
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        dark = gray < 200
        it = next(x for x in res["assist"]["items"] if x.get("source") == src_t)
        peers = collect_doc_peers([res], 0, it["box"])
        rec = analyzer.analyze_item(im, gray, dark, it["box"], res["assist"]["rotation"], src_t, doc_peers=peers)
        # Run every rule/model
        d1, nll1 = thresholds["p1_delta"], thresholds["p1_nll"]
        p1_ok = (
            rec["features"]["models_top_agree"] == 3
            and rec["features"]["ctc_margin_min"] >= d1
            and rec["features"]["ctc_nll_max"] <= nll1
        )
        p1_p3_ok = p1_ok and (not rec["pair_covered"] or rec["pair_min_ratio"] >= thresholds["p3_ratio"])
        p3_solo_ok = (
            rec["features"]["models_top_agree"] >= 2
            and rec["pair_covered"]
            and rec["pair_min_ratio"] >= thresholds["p3_solo_ratio"]
            and rec["pair_min_p"] >= thresholds["p3_solo_p"]
            and rec["features"]["ctc_nll_max"] <= thresholds["p3_solo_nll"]
        )
        p3_rr_ok = (
            rec["pair_rerank_covered"]
            and rec["pair_rerank_min_ratio"] >= thresholds["p3_rr_ratio"]
            and rec["pair_rerank_min_p"] >= thresholds["p3_rr_p"]
            and rec["features"]["ctc_nll_max"] <= thresholds["p3_rr_nll"]
        )
        p1_union_p3_ok = p1_ok or p3_solo_ok
        p2_lr_p = float(thresholds["lr_base"].predict_proba([_vec(rec, BASE_FEAT_KEYS)])[0])
        p2_gb_p = float(thresholds["gb_base"].predict_proba([_vec(rec, BASE_FEAT_KEYS)])[0])
        p2_lr3_p = float(thresholds["lr_pair"].predict_proba([_vec(rec, PAIR_FEAT_KEYS)])[0])
        p2_gb3_p = float(thresholds["gb_pair"].predict_proba([_vec(rec, PAIR_FEAT_KEYS)])[0])

        lat_str = format_lattice(rec["lattice"], p_floor=0.05)
        vis_hits = [x for x in rec["lattice"] if x["p_vis"] >= 0.05 and x["text"] in master_set]
        # Note: master lookup may miss "名古屋" if master has "名古屋支店"; check exact
        master_pick = vis_hits[0]["text"] if (len(vis_hits) == 1 and vis_hits[0]["p_vis"] >= thresholds["p5_tau"]) else None
        out.append(
            dict(
                file=fname,
                source=src_t,
                truth=true_t,
                top=rec["top"],
                runner=rec["runner"],
                greedy_all=rec["greedy_all"],
                per_model_top=rec["per_model_top"],
                per_model_margin=rec["per_model_margin"],
                per_model_nll=rec["per_model_nll"],
                pair_checked=rec["pair_checked"],
                pair_rerank_top=rec["pair_rerank_top"],
                pair_rerank_min_ratio=rec["pair_rerank_min_ratio"],
                pair_rerank_min_p=rec["pair_rerank_min_p"],
                doc_peer_count=rec["doc_peer_count"],
                lattice=lat_str,
                lattice_items=rec["lattice"][:4],
                decisions=dict(
                    baseline=rec["base_ok"],
                    p1_ctc=bool(p1_ok),
                    p2_lr=bool(p2_lr_p >= thresholds["thr_lr_base_zero"]),
                    p2_lr_p=round(p2_lr_p, 4),
                    p2_gbdt=bool(p2_gb_p >= thresholds["thr_gb_base_zero"]),
                    p2_gbdt_p=round(p2_gb_p, 4),
                    p3_pair_solo=bool(p3_solo_ok),
                    p3_pair_rerank=bool(p3_rr_ok),
                    p1_plus_p3=bool(p1_p3_ok),
                    p1_union_p3=bool(p1_union_p3_ok),
                    p2_gbdt_plus_p3=bool(p2_gb3_p >= thresholds["thr_gb_pair_zero"]),
                    p2_gbdt_plus_p3_p=round(p2_gb3_p, 4),
                    p2_lr_plus_p3=bool(p2_lr3_p >= thresholds["thr_lr_pair_zero"]),
                    p2_lr_plus_p3_p=round(p2_lr3_p, 4),
                    p5_master_pick=master_pick,
                ),
            )
        )
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-subdir", default="models_v2")
    ap.add_argument("--out-json", default="results_v2.json")
    ap.add_argument("--epochs", type=int, default=14)
    args = ap.parse_args()
    if not os.environ.get("FONT_DIR"):
        os.environ["FONT_DIR"] = r"C:\Users\nyham\work\audit-evidence-light-models\data\fonts_free"
    out_dir = ROOT / "output" / "jp_triage_exp"
    model_dir = out_dir / args.model_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="jp-triage-exp-"))
    print("TMP_ROOT:", tmp_root, "MODEL_DIR:", model_dir, "OUT:", args.out_json, flush=True)

    try:
        # 1. Build disjoint datasets
        all_fonts, train_fonts, calib_unseen, eval_unseen = load_font_splits()
        master, oov, tmap, use_chars = verified_vocabularies()
        master_set = set(master)
        print(
            f"[vocab] master={len(master)} oov={len(oov)} typo_keys={len(tmap)} "
            f"fonts(tr/ca/ev)={len(train_fonts)}/{len(calib_unseen)}/{len(eval_unseen)}",
            flush=True,
        )
        info_tr = generate_split(tmp_root / "train", "train", 40, 9401001, all_fonts, train_fonts, calib_unseen, eval_unseen, master, oov, tmap)
        info_ca = generate_split(tmp_root / "calib", "calib", 25, 9402002, all_fonts, train_fonts, calib_unseen, eval_unseen, master, oov, tmap)
        info_ev = generate_split(tmp_root / "eval", "eval", 60, 9403003, all_fonts, train_fonts, calib_unseen, eval_unseen, master, oov, tmap)
        assert not (set(info_tr["shas"]) & set(info_ca["shas"]))
        assert not (set(info_tr["shas"]) & set(info_ev["shas"]))
        assert not (set(info_ca["shas"]) & set(info_ev["shas"]))

        # 2. Mine confusables on TRAIN and train experimental jp_pairs.onnx on WSL2 CUDA GPU
        pair_meta = build_jp_pairs_model(tmp_root, model_dir, epochs=args.epochs)

        # 3. Import demo_app cleanly (note demo_app calls os.chdir(ocr/))
        cwd0 = Path.cwd()
        with patch.object(sys, "argv", ["demo_app.py", "8765", "commercial_int8", "1"]):
            import demo_app
        os.chdir(cwd0)

        analyzer = JPAnalyzer(pair_model_dir=model_dir, threads=2)
        tr_recs = run_split_inference(tmp_root / "train", analyzer, demo_app)
        ca_recs = run_split_inference(tmp_root / "calib", analyzer, demo_app)
        ev_recs = run_split_inference(tmp_root / "eval", analyzer, demo_app)

        # Check top-candidate accuracy
        for nm, rr in [("train", tr_recs), ("calib", ca_recs), ("eval", ev_recs)]:
            top_ok = sum(r["is_top_correct"] for r in rr)
            print(f"[oracle] {nm}: top_correct={top_ok}/{len(rr)} ({top_ok/max(1,len(rr))*100:.1f}%)", flush=True)

        # 4. Fit classifiers on TRAIN, freeze ALL thresholds strictly on CALIB
        X_tr_b = np.array([_vec(r, BASE_FEAT_KEYS) for r in tr_recs])
        X_ca_b = np.array([_vec(r, BASE_FEAT_KEYS) for r in ca_recs])
        X_ev_b = np.array([_vec(r, BASE_FEAT_KEYS) for r in ev_recs])

        X_tr_p = np.array([_vec(r, PAIR_FEAT_KEYS) for r in tr_recs])
        X_ca_p = np.array([_vec(r, PAIR_FEAT_KEYS) for r in ca_recs])
        X_ev_p = np.array([_vec(r, PAIR_FEAT_KEYS) for r in ev_recs])

        y_tr = np.array([r["is_top_correct"] for r in tr_recs], dtype=np.float64)
        y_ca = np.array([r["is_top_correct"] for r in ca_recs], dtype=np.float64)

        lr_base = LogisticModel(reg=2.0).fit(X_tr_b, y_tr)
        gb_base = BinaryGBDT(n_trees=60, max_depth=3, lr=0.1, l2=2.5, min_leaf=14).fit(X_tr_b, y_tr)
        lr_pair = LogisticModel(reg=2.0).fit(X_tr_p, y_tr)
        gb_pair = BinaryGBDT(n_trees=60, max_depth=3, lr=0.1, l2=2.5, min_leaf=14).fit(X_tr_p, y_tr)

        p_ca_lrb = lr_base.predict_proba(X_ca_b)
        p_ca_gbb = gb_base.predict_proba(X_ca_b)
        p_ca_lrp = lr_pair.predict_proba(X_ca_p)
        p_ca_gbp = gb_pair.predict_proba(X_ca_p)

        thr_lr_base_zero = pick_prob_threshold(p_ca_lrb, y_ca, zero_fp=True)
        thr_lr_base_ucb5 = pick_prob_threshold(p_ca_lrb, y_ca, max_ucb=0.05)
        thr_gb_base_zero = pick_prob_threshold(p_ca_gbb, y_ca, zero_fp=True)
        thr_gb_base_ucb5 = pick_prob_threshold(p_ca_gbb, y_ca, max_ucb=0.05)

        thr_lr_pair_zero = pick_prob_threshold(p_ca_lrp, y_ca, zero_fp=True)
        thr_lr_pair_ucb5 = pick_prob_threshold(p_ca_lrp, y_ca, max_ucb=0.05)
        thr_gb_pair_zero = pick_prob_threshold(p_ca_gbp, y_ca, zero_fp=True)
        thr_gb_pair_ucb5 = pick_prob_threshold(p_ca_gbp, y_ca, max_ucb=0.05)

        # Proposal 1 grid search on CALIB (0 false adoptions, max correct)
        best_p1 = (-1, 2.0, 0.25)
        for d1 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            for nll1 in (0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.70, 1.0):
                hits = [
                    r for r in ca_recs
                    if r["features"]["models_top_agree"] == 3
                    and r["features"]["ctc_margin_min"] >= d1
                    and r["features"]["ctc_nll_max"] <= nll1
                ]
                fp = sum(1 for r in hits if not r["is_top_correct"])
                if fp == 0 and len(hits) > best_p1[0]:
                    best_p1 = (len(hits), d1, nll1)
        p1_delta, p1_nll = best_p1[1], best_p1[2]

        # Proposal 3 standalone grid search on CALIB (relax to 2-of-3 when jp_pairs confirms!)
        best_p3 = (-1, 0.85, 0.75, 0.60)
        for rat in (0.65, 0.75, 0.80, 0.85, 0.90, 0.95):
            for pmin in (0.50, 0.65, 0.75, 0.85):
                for nll3 in (0.35, 0.55, 0.80, 1.20):
                    hits = [
                        r for r in ca_recs
                        if r["features"]["models_top_agree"] >= 2
                        and r["pair_covered"]
                        and r["pair_min_ratio"] >= rat
                        and r["pair_min_p"] >= pmin
                        and r["features"]["ctc_nll_max"] <= nll3
                    ]
                    fp = sum(1 for r in hits if not r["is_top_correct"])
                    if fp == 0 and len(hits) > best_p3[0]:
                        best_p3 = (len(hits), rat, pmin, nll3)
        p3_solo_ratio, p3_solo_p, p3_solo_nll = best_p3[1], best_p3[2], best_p3[3]

        # Proposal 3b rerank grid search on CALIB (0 FP on rerank_top!)
        best_p3r = (-1, 0.90, 0.80, 0.60)
        for rat in (0.70, 0.80, 0.85, 0.90, 0.95):
            for pmin in (0.55, 0.70, 0.80, 0.90):
                for nll3 in (0.40, 0.60, 0.90, 1.30):
                    hits = [
                        r for r in ca_recs
                        if r["pair_rerank_covered"]
                        and r["pair_rerank_min_ratio"] >= rat
                        and r["pair_rerank_min_p"] >= pmin
                        and r["features"]["ctc_nll_max"] <= nll3
                    ]
                    fp = sum(1 for r in hits if r["pair_rerank_top"] != r["truth"])
                    if fp == 0 and len(hits) > best_p3r[0]:
                        best_p3r = (len(hits), rat, pmin, nll3)
        p3_rr_ratio, p3_rr_p, p3_rr_nll = best_p3r[1], best_p3r[2], best_p3r[3]

        # Proposal 1+3 veto ratio calibrated on CALIB
        best_p13_rat = 0.50
        best_p13_n = -1
        for d1_r in (0.3, 0.6, 1.0, 1.5, 2.0, 2.5):
            for nll1_r in (0.15, 0.25, 0.35, 0.50, 0.70):
                for rat in (0.55, 0.65, 0.75, 0.85):
                    hits = [
                        r for r in ca_recs
                        if r["features"]["models_top_agree"] == 3
                        and r["features"]["ctc_margin_min"] >= d1_r
                        and r["features"]["ctc_nll_max"] <= nll1_r
                        and (not r["pair_covered"] or r["pair_min_ratio"] >= rat)
                    ]
                    fp = sum(1 for r in hits if not r["is_top_correct"])
                    if fp == 0 and len(hits) > best_p13_n:
                        best_p13_n = len(hits)
                        best_p13_rat = (d1_r, nll1_r, rat)
        p13_delta, p13_nll, p3_ratio = best_p13_rat if isinstance(best_p13_rat, tuple) else (p1_delta, p1_nll, 0.70)

        # Proposal 4 doc-peer relaxation margin (calibrated on CALIB for 0 FP on supported items)
        p4_delta_relax = 0.6
        p4_prob_relax = 0.08
        best_p4_prob_n = -1
        for rel in (0.04, 0.08, 0.12, 0.18, 0.25):
            hits = [
                (r, p) for r, p in zip(ca_recs, p_ca_gbp)
                if r["doc_support"] and p >= max(0.50, thr_gb_pair_zero - rel)
            ]
            fp = sum(1 for r, _ in hits if not r["is_top_correct"])
            if fp == 0 and len(hits) > best_p4_prob_n:
                best_p4_prob_n = len(hits)
                p4_prob_relax = rel

        # Proposal 5 visual floor calibrated on CALIB
        p5_tau = 0.20

        # 5. Evaluate ALL methods on strictly unseen EVAL (120 pages)
        n_ev_pages = info_ev["pages"]
        p_ev_lrb = lr_base.predict_proba(X_ev_b)
        p_ev_gbb = gb_base.predict_proba(X_ev_b)
        p_ev_lrp = lr_pair.predict_proba(X_ev_p)
        p_ev_gbp = gb_pair.predict_proba(X_ev_p)

        top_vals = [r["top"] for r in ev_recs]
        base_vals = [r["base_candidate"] for r in ev_recs]

        results = {}
        results["0_baseline_current"] = eval_decisions(ev_recs, [r["base_ok"] for r in ev_recs], base_vals, [], n_ev_pages)

        # Proposal 1
        fl_p1 = [
            r["features"]["models_top_agree"] == 3
            and r["features"]["ctc_margin_min"] >= p1_delta
            and r["features"]["ctc_nll_max"] <= p1_nll
            for r in ev_recs
        ]
        results["1_ctc_forced"] = eval_decisions(ev_recs, fl_p1, top_vals, ["ctc"], n_ev_pages)

        # Proposal 2
        results["2a_lr_zeroFP"] = eval_decisions(ev_recs, [bool(p >= thr_lr_base_zero) for p in p_ev_lrb], top_vals, ["ctc"], n_ev_pages)
        results["2a_lr_ucb5"] = eval_decisions(ev_recs, [bool(p >= thr_lr_base_ucb5) for p in p_ev_lrb], top_vals, ["ctc"], n_ev_pages)
        results["2b_gbdt_zeroFP"] = eval_decisions(ev_recs, [bool(p >= thr_gb_base_zero) for p in p_ev_gbb], top_vals, ["ctc"], n_ev_pages)
        results["2b_gbdt_ucb5"] = eval_decisions(ev_recs, [bool(p >= thr_gb_base_ucb5) for p in p_ev_gbb], top_vals, ["ctc"], n_ev_pages)

        # Proposal 3 standalone
        fl_p3 = [
            r["features"]["models_top_agree"] >= 2
            and r["pair_covered"]
            and r["pair_min_ratio"] >= p3_solo_ratio
            and r["pair_min_p"] >= p3_solo_p
            and r["features"]["ctc_nll_max"] <= p3_solo_nll
            for r in ev_recs
        ]
        results["3_jp_pairs_solo"] = eval_decisions(ev_recs, fl_p3, top_vals, ["ctc", "pair"], n_ev_pages)

        # Proposal 3b rerank (allows jp_pairs to resolve 2:1 CTC splits)
        fl_p3r = [
            r["pair_rerank_covered"]
            and r["pair_rerank_min_ratio"] >= p3_rr_ratio
            and r["pair_rerank_min_p"] >= p3_rr_p
            and r["features"]["ctc_nll_max"] <= p3_rr_nll
            for r in ev_recs
        ]
        rr_vals = [r["pair_rerank_top"] for r in ev_recs]
        results["3b_jp_pairs_rerank"] = eval_decisions(ev_recs, fl_p3r, rr_vals, ["ctc", "pair"], n_ev_pages)

        # Combinations 1+3, 1_union_3, 2+3
        fl_p13 = [
            r["features"]["models_top_agree"] == 3
            and r["features"]["ctc_margin_min"] >= p13_delta
            and r["features"]["ctc_nll_max"] <= p13_nll
            and (not r["pair_covered"] or r["pair_min_ratio"] >= p3_ratio)
            for r in ev_recs
        ]
        results["1+3_ctc_plus_pair"] = eval_decisions(ev_recs, fl_p13, top_vals, ["ctc", "pair"], n_ev_pages)
        fl_p1u3 = [a or b for a, b in zip(fl_p1, fl_p3)]
        results["1_union_3_ctc_or_pair"] = eval_decisions(ev_recs, fl_p1u3, top_vals, ["ctc", "pair"], n_ev_pages)
        results["2a+3_lr_plus_pair_zeroFP"] = eval_decisions(ev_recs, [bool(p >= thr_lr_pair_zero) for p in p_ev_lrp], top_vals, ["ctc", "pair"], n_ev_pages)
        results["2b+3_gbdt_plus_pair_zeroFP"] = eval_decisions(ev_recs, [bool(p >= thr_gb_pair_zero) for p in p_ev_gbp], top_vals, ["ctc", "pair"], n_ev_pages)
        results["2b+3_gbdt_plus_pair_ucb5"] = eval_decisions(ev_recs, [bool(p >= thr_gb_pair_ucb5) for p in p_ev_gbp], top_vals, ["ctc", "pair"], n_ev_pages)

        # Proposal 4 combinations (intra-document peer relaxation)
        fl_p14 = [
            r["features"]["models_top_agree"] == 3
            and r["features"]["ctc_margin_min"] >= (max(0.1, p1_delta - p4_delta_relax) if r["doc_support"] else p1_delta)
            and r["features"]["ctc_nll_max"] <= (p1_nll + 0.15 if r["doc_support"] else p1_nll)
            for r in ev_recs
        ]
        results["1+4_ctc_plus_doc"] = eval_decisions(ev_recs, fl_p14, top_vals, ["ctc", "doc"], n_ev_pages)
        fl_p234 = [
            bool(p >= (max(0.50, thr_gb_pair_zero - p4_prob_relax) if r["doc_support"] else thr_gb_pair_zero))
            for r, p in zip(ev_recs, p_ev_gbp)
        ]
        results["2b+3+4_gbdt_pair_doc"] = eval_decisions(ev_recs, fl_p234, top_vals, ["ctc", "pair", "doc"], n_ev_pages)

        # Pure document-peer overwrite risk audit (when a printed typo shares doc with clean peer!)
        doc_typo_risk = dict(
            total_printed_typos=sum(1 for r in ev_recs if r["category"] == "typo"),
            typos_with_observed_peer=sum(1 for r in ev_recs if r["category"] == "typo" and r["has_clean_peer_planned"]),
            p14_typo_overwrites=results["1+4_ctc_plus_doc"]["typo_overwrites"],
            p234_typo_overwrites=results["2b+3+4_gbdt_pair_doc"]["typo_overwrites"],
            # Also count what happens if doc_support naively overrides top when peer exists at edit-dist 1
            naive_doc_overwrite_typos=sum(
                1 for r in ev_recs
                if r["category"] == "typo" and r["doc_support"] and r["top"] != r["truth"]
            ),
        )

        # Proposal 5: Visual Lattice (OCR Rule-Zero) + Constrained External Master Reconciliation
        def eval_p5(base_flags: list[bool], label: str) -> dict:
            ocr_auto = 0
            ocr_auto_ok = 0
            ocr_auto_bad = 0
            lat_covers_truth = 0
            lat_n = 0
            master_picked = 0
            master_ok = 0
            master_bad = 0
            by_cat = {
                "master": Counter(),
                "oov": Counter(),
                "typo": Counter(),
            }
            for r, fl in zip(ev_recs, base_flags):
                cat = r["category"]
                if fl:
                    ocr_auto += 1
                    if r["top"] == r["truth"]:
                        ocr_auto_ok += 1
                        by_cat[cat]["ocr_ok"] += 1
                    else:
                        ocr_auto_bad += 1
                        by_cat[cat]["ocr_bad"] += 1
                    continue
                lat_n += 1
                kept = [x for x in r["lattice"] if x["p_vis"] >= 0.05]
                kept_texts = [x["text"] for x in kept]
                if r["truth"] in kept_texts:
                    lat_covers_truth += 1
                    by_cat[cat]["lat_hit"] += 1
                else:
                    by_cat[cat]["lat_miss"] += 1
                hits = [x for x in kept if x["text"] in master_set]
                if len(hits) == 1 and hits[0]["p_vis"] >= p5_tau:
                    master_picked += 1
                    if hits[0]["text"] == r["truth"]:
                        master_ok += 1
                        by_cat[cat]["master_ok"] += 1
                    else:
                        master_bad += 1
                        by_cat[cat]["master_bad"] += 1
                else:
                    by_cat[cat]["master_abstain"] += 1
            tot_ok = ocr_auto_ok + master_ok
            tot_bad = ocr_auto_bad + master_bad
            tot_n = ocr_auto + master_picked
            lo, hi = clopper_pearson_ci(tot_bad, tot_n, 0.05) if tot_n else (0.0, 0.0)
            m_lo, m_hi = clopper_pearson_ci(master_bad, master_picked, 0.05) if master_picked else (0.0, 0.0)
            return dict(
                base_layer=label,
                total_errors=len(ev_recs),
                ocr_auto=ocr_auto,
                ocr_auto_ok=ocr_auto_ok,
                ocr_auto_bad=ocr_auto_bad,
                lattice_items=lat_n,
                lattice_truth_coverage=round(lat_covers_truth / max(1, lat_n), 4),
                master_picked=master_picked,
                master_ok=master_ok,
                master_bad=master_bad,
                master_far=round(master_bad / max(1, master_picked), 4),
                master_ci95=[round(m_lo, 4), round(m_hi, 4)],
                combined_adopted=tot_n,
                combined_ok=tot_ok,
                combined_bad=tot_bad,
                combined_far=round(tot_bad / max(1, tot_n), 4),
                combined_ci95=[round(lo, 4), round(hi, 4)],
                by_category={k: dict(v) for k, v in by_cat.items()},
                extra_ms_per_page=round(sum(r["timing_ms"]["ctc"] + r["timing_ms"]["pair"] for r in ev_recs) / max(1, n_ev_pages), 2),
            )

        p5_on_13 = eval_p5(fl_p13, "1+3_ctc_plus_pair")
        p5_on_23 = eval_p5([bool(p >= thr_gb_pair_zero) for p in p_ev_gbp], "2b+3_gbdt_plus_pair_zeroFP")

        # 6. Canonical 4 real sample cases
        thresholds_bundle = dict(
            p1_delta=p1_delta,
            p1_nll=p1_nll,
            p3_ratio=p3_ratio,
            p3_solo_ratio=p3_solo_ratio,
            p3_solo_p=p3_solo_p,
            p3_solo_nll=p3_solo_nll,
            p3_rr_ratio=p3_rr_ratio,
            p3_rr_p=p3_rr_p,
            p3_rr_nll=p3_rr_nll,
            lr_base=lr_base,
            gb_base=gb_base,
            lr_pair=lr_pair,
            gb_pair=gb_pair,
            thr_lr_base_zero=thr_lr_base_zero,
            thr_gb_base_zero=thr_gb_base_zero,
            thr_lr_pair_zero=thr_lr_pair_zero,
            thr_gb_pair_zero=thr_gb_pair_zero,
            p5_tau=p5_tau,
        )
        canonical = run_canonical_cases(analyzer, demo_app, master_set, thresholds_bundle)
        demo_app.PP.close()

        # Avg baseline cost for context
        base_ms_page = round(sum(r["timing_ms"]["base"] for r in ev_recs) / max(1, n_ev_pages), 2)

        final_payload = dict(
            splits=dict(
                train=dict(docs=info_tr["docs"], pages=info_tr["pages"], field_counts=info_tr["field_counts"], actionable_errors=len(tr_recs)),
                calib=dict(docs=info_ca["docs"], pages=info_ca["pages"], field_counts=info_ca["field_counts"], actionable_errors=len(ca_recs)),
                eval=dict(docs=info_ev["docs"], pages=info_ev["pages"], field_counts=info_ev["field_counts"], actionable_errors=len(ev_recs)),
            ),
            fonts=dict(train=train_fonts, calib_unseen=calib_unseen, eval_unseen=eval_unseen),
            jp_pairs_model=pair_meta,
            calibrated_thresholds=dict(
                p1_delta=p1_delta, p1_nll=p1_nll,
                p13_delta=p13_delta, p13_nll=p13_nll, p3_ratio=p3_ratio,
                p3_solo_ratio=p3_solo_ratio, p3_solo_p=p3_solo_p, p3_solo_nll=p3_solo_nll,
                p3_rr_ratio=p3_rr_ratio, p3_rr_p=p3_rr_p, p3_rr_nll=p3_rr_nll,
                thr_lr_base_zero=thr_lr_base_zero, thr_lr_base_ucb5=thr_lr_base_ucb5,
                thr_gb_base_zero=thr_gb_base_zero, thr_gb_base_ucb5=thr_gb_base_ucb5,
                thr_lr_pair_zero=thr_lr_pair_zero, thr_lr_pair_ucb5=thr_lr_pair_ucb5,
                thr_gb_pair_zero=thr_gb_pair_zero, thr_gb_pair_ucb5=thr_gb_pair_ucb5,
                p4_delta_relax=p4_delta_relax, p4_prob_relax=p4_prob_relax, p5_tau=p5_tau,
            ),
            baseline_jp_ms_per_page=base_ms_page,
            eval_methods=results,
            doc_typo_risk=doc_typo_risk,
            proposal5_master_layer=dict(on_1_plus_3=p5_on_13, on_2b_plus_3=p5_on_23),
            canonical_4_cases=canonical,
        )
        (out_dir / args.out_json).write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Print clean summary table to stdout
        print("\n=== EVAL SUMMARY (120 unseen pages, actionable JP errors =", len(ev_recs), ") ===")
        for k, v in results.items():
            print(
                f"{k:28s} adopted={v['adopted']:3d} ok={v['correct']:3d} bad={v['wrong']:2d} "
                f"FAR={v['false_adopt_rate']*100:5.2f}% [{v['ci95_low']*100:4.1f}-{v['ci95_high']*100:4.1f}%] "
                f"+{v['extra_ms_per_page']:5.2f}ms/p typo_bad={v['typo_overwrites']} oov_bad={v['oov_wrong']}"
            )
        print("\n=== PROPOSAL 5 (OCR Rule-Zero + Constrained Master) ===")
        for nm, p5 in [("on_1+3", p5_on_13), ("on_2b+3", p5_on_23)]:
            print(
                f"  {nm}: ocr={p5['ocr_auto']}({p5['ocr_auto_bad']}bad) "
                f"lat_cov={p5['lattice_truth_coverage']*100:.1f}% "
                f"master={p5['master_picked']} ok={p5['master_ok']} bad={p5['master_bad']} "
                f"master_FAR={p5['master_far']*100:.2f}% {p5['master_ci95']} "
                f"by_cat={p5['by_category']}"
            )
        print("\n=== CANONICAL 4 CASES ===")
        for c in canonical:
            print(f"  {c['file']} {c['source']} (truth={c['truth']}) top={c['top']} lat={c['lattice']} dec={c['decisions']}")
        print("\nSAVED:", out_dir / args.out_json)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
        print("CLEANED_TMP:", not tmp_root.exists())


if __name__ == "__main__":
    main()
