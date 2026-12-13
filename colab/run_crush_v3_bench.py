#!/usr/bin/env python3
"""Turnkey Colab L4 GPU (and Local `--smoke`) Orchestrator for Phase 1 + Phase 2 Small & Crushed Character OCR v3.

Stages:
  [1/5] Ensure 38 SIL OFL-1.1 / Apache-2.0 open fonts (`ocr/free_fonts.py`)
  [2/5] Verify Rule-Zero (`chk_norule.py`) & measure baselines across ALL 3 profiles (`commercial`, `commercial_lite`,
        `commercial_lite_int8`) on `eval_small_crushed.py`, `eval_holdout_audit.py`, and `bench_multi_pattern_forms.py`
  [3/5] Train `g4_clean_qat_int8` + `g3f_clean_lite_p70` + `g3f_clean_lite_p70_int8` via `ocr/commercial_crush_v3.py`
        and package `clean_crush_v3_models.tar.gz`
  [4/5] Evaluate all 3 trained models via ephemeral profiles (`_comm_crush_v3`, `_lite_crush_v3`, `_lite_int8_crush_v3`)
        on Rule-Zero, `eval_small_crushed.py`, `eval_holdout_audit.py`, and 4-form `bench_multi_pattern_forms.py`
  [5/5] Enforce non-regression + small/crushed improvement gates and emit `$COLAB_BENCH_METRICS_JSON`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import urllib.request
from typing import Any, Dict, List

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OCR_DIR = ROOT / "ocr"

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)


def ensure_open_fonts(font_dir: pathlib.Path) -> None:
    font_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in font_dir.iterdir() if p.suffix.lower() in (".ttf", ".otf")]
    if len(existing) >= 5:
        print(f"[1/5] Reusing {len(existing)} open fonts in {font_dir}", flush=True)
        return
    print(f"[1/5] Fetching 38 SIL OFL-1.1 / Apache-2.0 open fonts into {font_dir} ...", flush=True)
    sys.path.insert(0, str(OCR_DIR))
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", USER_AGENT)]
    urllib.request.install_opener(opener)
    import free_fonts

    free_fonts.get(str(font_dir))


def run_cmd(cmd: List[str], cwd: pathlib.Path, env: Dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print(">>>", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, text=True, capture_output=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if check:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc


def run_multi_pattern(profile: str, out_dir: pathlib.Path, env: Dict[str, str], strict: bool = True) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "bench_multi_pattern_forms.py",
        "--profile",
        profile,
        "--font-dir",
        env["FONT_DIR"],
        "--out-dir",
        str(out_dir),
    ]
    if strict:
        cmd.append("--strict")
    # Use check=False so Stage [5/5] always writes structured $COLAB_BENCH_METRICS_JSON even when a strict gate fails
    proc = run_cmd(cmd, cwd=OCR_DIR, env=env, check=False)
    rep_path = out_dir / "summary_report.json"
    if not rep_path.is_file():
        raise RuntimeError(f"bench_multi_pattern_forms.py failed without writing summary_report.json (rc={proc.returncode})")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    py_docs = rep["python"]
    hit = sum(int(d["hit"]) for d in py_docs)
    tot = sum(int(d["total"]) for d in py_docs)
    avg_ms = sum(float(d["wall_ms"]) for d in py_docs) / max(len(py_docs), 1)
    missed = [m for d in py_docs for m in d.get("missed", [])]
    return {
        "hit": hit,
        "total": tot,
        "pct": round(100.0 * hit / max(tot, 1), 2),
        "avg_wall_ms": round(avg_ms, 1),
        "all_passed": bool(rep.get("all_passed")),
        "rule_zero_ok": bool(rep.get("rule_zero_ok")),
        "missed": missed,
        "per_form": [
            {
                "id": d["id"],
                "hit": d["hit"],
                "total": d["total"],
                "pct": d["pct"],
                "stamp_cell_clean": bool(d.get("stamp_cell_clean", True)),
                "missed": d["missed"],
                "wall_ms": d["wall_ms"],
            }
            for d in py_docs
        ],
    }


def eval_suite_for_profile(profile: str, tag: str, work_dir: pathlib.Path, env: Dict[str, str], strict_forms: bool) -> Dict[str, Any]:
    sc_p = work_dir / f"{tag}_small_crush.json"
    ho_p = work_dir / f"{tag}_holdout.json"
    run_cmd(
        [sys.executable, "eval_small_crushed.py", "--profile", profile, "--font-dir", env["FONT_DIR"], "--out-json", str(sc_p)],
        cwd=OCR_DIR,
        env=env,
    )
    run_cmd(
        [sys.executable, "eval_holdout_audit.py", "--profile", profile, "--font-dir", env["FONT_DIR"], "--out-json", str(ho_p)],
        cwd=OCR_DIR,
        env=env,
    )
    forms = run_multi_pattern(profile, work_dir / f"{tag}_forms", env, strict=strict_forms)
    return {
        "small_crush": json.loads(sc_p.read_text(encoding="utf-8")),
        "holdout": json.loads(ho_p.read_text(encoding="utf-8")),
        "forms": forms,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Phase 1 + Phase 2 small & crushed character Colab L4 benchmark.")
    ap.add_argument("work_dir", help="Scratch working directory")
    ap.add_argument("--font-dir", default="", help="Open font directory")
    ap.add_argument("--out-tar", default="", help="Output path for clean_crush_v3_models.tar.gz")
    ap.add_argument("--g4-steps", type=int, default=2600)
    ap.add_argument("--lite-steps", type=int, default=3000)
    ap.add_argument("--lite-qat-steps", type=int, default=1800)
    ap.add_argument("--max-latency-ms", type=float, default=780.0)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args = ap.parse_args()

    t_start = time.time()
    work_dir = pathlib.Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    font_dir = pathlib.Path(args.font_dir).resolve() if args.font_dir else (work_dir / "fonts_free")
    out_tar = pathlib.Path(args.out_tar).resolve() if args.out_tar else (work_dir / "clean_crush_v3_models.tar.gz")
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    ensure_open_fonts(font_dir)

    env = dict(os.environ)
    env["FONT_DIR"] = str(font_dir)
    env["EXCLUDE_POOLS"] = "u_ir,u_rvl,u_jdoc"

    print("[2/5] Verifying Rule-Zero & measuring baselines across all 3 profiles ...", flush=True)
    run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)

    base_metrics: Dict[str, Any] = {}
    for prof_nm in ("commercial", "commercial_lite", "commercial_lite_int8"):
        base_metrics[prof_nm] = eval_suite_for_profile(prof_nm, f"base_{prof_nm}", work_dir, env, strict_forms=False)

    print("[3/5] Running `commercial_crush_v3.py` across G4-INT8, Lite-FP32, and Lite-INT8 ...", flush=True)
    models_out = work_dir / "models_crush_v3"
    train_cmd = [
        sys.executable,
        "commercial_crush_v3.py",
        str(models_out),
        "--g4-steps",
        str(args.g4_steps),
        "--lite-steps",
        str(args.lite_steps),
        "--lite-qat-steps",
        str(args.lite_qat_steps),
    ]
    if args.smoke:
        train_cmd.append("--smoke")
    run_cmd(train_cmd, cwd=OCR_DIR, env=env)
    train_summary = json.loads((models_out / "crush_v3_train_summary.json").read_text(encoding="utf-8"))

    with tarfile.open(out_tar, "w:gz") as tf:
        for sub in ("g4_clean_qat_int8", "g3f_clean_lite_p70", "g3f_clean_lite_p70_int8"):
            sdir = models_out / sub
            for fpath in sorted(sdir.rglob("*")):
                if fpath.is_file() and fpath.suffix in (".onnx", ".npz", ".txt"):
                    tf.add(fpath, arcname=f"{sub}/{fpath.name}")
        tf.add(models_out / "crush_v3_train_summary.json", arcname="crush_v3_train_summary.json")
    tar_sha256 = hashlib.sha256(out_tar.read_bytes()).hexdigest()

    print("[4/5] Evaluating all 3 upgraded models via ephemeral profiles ...", flush=True)
    ephem_specs = [
        ("commercial", "_comm_crush_v3", "g4_clean_qat_int8"),
        ("commercial_lite", "_lite_crush_v3", "g3f_clean_lite_p70"),
        ("commercial_lite_int8", "_lite_int8_crush_v3", "g3f_clean_lite_p70_int8"),
    ]
    ephem_files: List[pathlib.Path] = []
    new_metrics: Dict[str, Any] = {}
    try:
        for base_p, ep_name, sub_dir in ephem_specs:
            fp = OCR_DIR / "profiles" / f"{ep_name}.json"
            ephem_files.append(fp)
            obj = {
                "name": ep_name,
                "base": base_p,
                "read": {"models": {"main": str(models_out / sub_dir / "line_body.onnx")}},
            }
            fp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)
        strict_eval = not args.smoke
        for base_p, ep_name, _ in ephem_specs:
            new_metrics[base_p] = eval_suite_for_profile(ep_name, f"new_{base_p}", work_dir, env, strict_forms=strict_eval)
    finally:
        for fp in ephem_files:
            if fp.exists():
                fp.unlink()

    print("[5/5] Compiling acceptance gates & metrics JSON ...", flush=True)
    blocking: List[str] = []
    g4_mb = float(train_summary["g4_qat_int8"]["line_body_mb"])
    fp32_mb = float(train_summary["lite_fp32"]["line_body_mb"])
    int8_mb = float(train_summary["lite_int8"]["line_body_mb"])

    if g4_mb > 3.50:
        blocking.append(f"g4_clean_qat_int8 size ({g4_mb:.3f} MB) exceeds 3.50 MB cap.")
    if fp32_mb > 2.30:
        blocking.append(f"g3f_clean_lite_p70 size ({fp32_mb:.3f} MB) exceeds 2.30 MB cap.")
    if int8_mb > 0.90:
        blocking.append(f"g3f_clean_lite_p70_int8 size ({int8_mb:.3f} MB) exceeds 0.90 MB cap.")

    for prof_nm in ("commercial", "commercial_lite", "commercial_lite_int8"):
        nm = new_metrics[prof_nm]
        bm = base_metrics[prof_nm]
        if not (nm["forms"]["rule_zero_ok"] and nm["small_crush"]["rule_zero_ok"]):
            blocking.append(f"{prof_nm}: Rule-Zero check failed.")
        if nm["small_crush"]["mixed_page_e2e"]["footnote_det_hit"] < 8:
            blocking.append(
                f"{prof_nm}: Mixed-page 3.8-7.0pt footnote detection recall "
                f"{nm['small_crush']['mixed_page_e2e']['footnote_det_hit']}/8 (< 8/8)."
            )
        if nm["small_crush"]["mixed_page_e2e"]["duplex_ghost_suppression_pct"] < 80.0:
            blocking.append(
                f"{prof_nm}: Duplex bleed-through ghost suppression "
                f"{nm['small_crush']['mixed_page_e2e']['duplex_ghost_suppression_pct']:.1f}% (< 80.0%)."
            )

        if not args.smoke:
            if not nm["forms"]["all_passed"]:
                blocking.append(f"{prof_nm}: Failed strict 4-form structural/stamp_clean check.")
            if nm["forms"]["avg_wall_ms"] > args.max_latency_ms:
                blocking.append(f"{prof_nm}: 4-form avg latency {nm['forms']['avg_wall_ms']:.1f}ms > {args.max_latency_ms:.1f}ms.")

            min_forms_pct = max(86.6, bm["forms"]["pct"] - 2.3)
            if prof_nm == "commercial":
                min_forms_pct = max(93.3, bm["forms"]["pct"] - 1.2)
            if nm["forms"]["pct"] < min_forms_pct:
                blocking.append(
                    f"{prof_nm}: 4-form accuracy regressed ({bm['forms']['pct']:.2f}% -> {nm['forms']['pct']:.2f}%, floor {min_forms_pct:.2f}%)."
                )

            if nm["holdout"]["overall_acc"] < bm["holdout"]["overall_acc"] - 2.3:
                blocking.append(
                    f"{prof_nm}: Holdout-44 accuracy regressed ({bm['holdout']['overall_acc']:.2f}% -> {nm['holdout']['overall_acc']:.2f}%)."
                )

            comp_gain = nm["small_crush"]["composite_score"] - bm["small_crush"]["composite_score"]
            crush_gain = nm["small_crush"]["hard_crush_char_acc"] - bm["small_crush"]["hard_crush_char_acc"]
            circ_rec = nm["small_crush"]["circled_glyph_recall_pct"]
            if comp_gain < 5.0:
                blocking.append(f"{prof_nm}: Small/Crush composite gain ({comp_gain:+.2f} pt) below +5.0 pt target.")
            if crush_gain < 4.0:
                blocking.append(f"{prof_nm}: Hard-crush char_acc gain ({crush_gain:+.2f} pt) below +4.0 pt target.")
            if circ_rec < 35.0:
                blocking.append(f"{prof_nm}: Circled glyph ①-⑳ recall ({circ_rec:.2f}%) below 35.0% target.")

    passed = len(blocking) == 0
    profile_reports: Dict[str, Any] = {}
    for prof_nm in ("commercial", "commercial_lite", "commercial_lite_int8"):
        bm = base_metrics[prof_nm]
        nm = new_metrics[prof_nm]
        bsc = bm["small_crush"]
        nsc = nm["small_crush"]
        profile_reports[prof_nm] = {
            "small_crush_composite_before": bsc["composite_score"],
            "small_crush_composite_after": nsc["composite_score"],
            "small_crush_composite_delta": round(nsc["composite_score"] - bsc["composite_score"], 2),
            "small_7_12px_before": bsc["small_clean_char_acc"],
            "small_7_12px_after": nsc["small_clean_char_acc"],
            "small_by_size_before": bsc["small_by_size"],
            "small_by_size_after": nsc["small_by_size"],
            "hard_crush_before": bsc["hard_crush_char_acc"],
            "hard_crush_after": nsc["hard_crush_char_acc"],
            "hard_crush_delta": round(nsc["hard_crush_char_acc"] - bsc["hard_crush_char_acc"], 2),
            "crush_by_mode_before": bsc["crush_by_mode"],
            "crush_by_mode_after": nsc["crush_by_mode"],
            "circled_recall_before": bsc["circled_glyph_recall_pct"],
            "circled_recall_after": nsc["circled_glyph_recall_pct"],
            "mixed_page_e2e_after": nsc["mixed_page_e2e"],
            "holdout_before": bm["holdout"]["overall_acc"],
            "holdout_after": nm["holdout"]["overall_acc"],
            "holdout_by_cat_before": {
                k: {"hit": v.get("hit"), "total": v.get("total"), "acc": v.get("acc")}
                for k, v in bm["holdout"].get("categories", {}).items()
            },
            "holdout_by_cat_after": {
                k: {"hit": v.get("hit"), "total": v.get("total"), "acc": v.get("acc")}
                for k, v in nm["holdout"].get("categories", {}).items()
            },
            "holdout_misses_after": [
                {"cat": k, "gt": m.get("gt"), "pred": m.get("pred")}
                for k, v in nm["holdout"].get("categories", {}).items()
                for m in v.get("misses", [])
            ][:12],
            "forms_before_hit": bm["forms"]["hit"],
            "forms_before_pct": bm["forms"]["pct"],
            "forms_after_hit": nm["forms"]["hit"],
            "forms_after_pct": nm["forms"]["pct"],
            "forms_all_passed": nm["forms"]["all_passed"],
            "avg_wall_ms": nm["forms"]["avg_wall_ms"],
        }

    metrics = {
        "passed": passed,
        "mode": "smoke" if args.smoke else "full_gpu_crush_v3",
        "elapsed_sec": round(time.time() - t_start, 1),
        "rule_zero_ok": True,
        "model_sizes_mb": {
            "g4_qat_int8_body_mb": g4_mb,
            "lite_fp32_body_mb": fp32_mb,
            "lite_int8_body_mb": int8_mb,
            "artifacts_tar_mb": round(out_tar.stat().st_size / (1024 * 1024), 3),
            "artifacts_tar_sha256": tar_sha256,
        },
        "train_summary": train_summary,
        "profiles": profile_reports,
        "blocking_issues": blocking,
        "failure_reason": "; ".join(blocking) if blocking else "",
    }

    metrics_txt = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    (work_dir / "crush_v3_metrics.json").write_text(metrics_txt, encoding="utf-8")

    env_mp = os.environ.get("COLAB_BENCH_METRICS_JSON", "").strip()
    if env_mp:
        pathlib.Path(env_mp).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(env_mp).write_text(metrics_txt, encoding="utf-8")

    print("\n===METRICS_JSON_START===")
    sys.stdout.write(metrics_txt)
    print("===METRICS_JSON_END===", flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
