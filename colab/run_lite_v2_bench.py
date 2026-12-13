#!/usr/bin/env python3
"""Turnkey Colab L4 GPU (and Local `--smoke`) Orchestrator for `lite` & `lite-int8` Distillation + QAT v2.

Stages:
  [1/5] Ensure 38 SIL OFL-1.1 / Apache-2.0 open fonts (`ocr/free_fonts.py`)
  [2/5] Verify Rule-Zero (`chk_norule.py`) & measure baselines for BOTH `commercial_lite` and `commercial_lite_int8`
  [3/5] Train `g3f_clean_lite_p70` (FP32 ~2.13 MB) + `g3f_clean_lite_p70_int8` (QDQ INT8 ~0.80 MB) with 3,459-char
        `clean_v3` vocabulary from `g4_clean_qat_int8` teacher & package `clean_lite_v2_models.tar.gz`
  [4/5] Run governance (`chk_norule.py`), holdout (`eval_holdout_audit.py`), and strict 4-form (`bench_multi_pattern_forms.py --strict`)
        evaluations for BOTH trained models via ephemeral `_lite_v2_eval` & `_lite_int8_v2_eval` profiles
  [5/5] Emit structured acceptance gate verdict & metrics JSON to `$COLAB_BENCH_METRICS_JSON`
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
    run_cmd(cmd, cwd=OCR_DIR, env=env, check=strict)
    rep = json.loads((out_dir / "summary_report.json").read_text(encoding="utf-8"))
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Run `lite` & `lite-int8` distillation + QAT-INT8 benchmark gates.")
    ap.add_argument("work_dir", help="Scratch working directory for trained models & intermediate reports")
    ap.add_argument("--font-dir", default="", help="Directory for SIL OFL / Apache-2.0 open fonts")
    ap.add_argument("--out-tar", default="", help="Output path for trained clean_lite_v2_models.tar.gz")
    ap.add_argument("--distill-steps", type=int, default=6000)
    ap.add_argument("--qat-steps", type=int, default=2200)
    ap.add_argument("--target-lite-forms-pct", type=float, default=88.0, help="Target 4-form % for commercial_lite (>= 80/90)")
    ap.add_argument("--target-int8-forms-pct", type=float, default=86.6, help="Target 4-form % for commercial_lite_int8 (>= 78/90)")
    ap.add_argument("--max-latency-ms", type=float, default=750.0, help="Max 4-core CPU latency per page (ms)")
    ap.add_argument("--max-fp32-body-mb", type=float, default=2.30, help="Max FP32 g3f_clean_lite_p70 line_body.onnx size (MB)")
    ap.add_argument("--max-int8-body-mb", type=float, default=0.90, help="Max QDQ INT8 g3f_clean_lite_p70_int8 line_body.onnx size (MB)")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test mode")
    args = ap.parse_args()

    t_start = time.time()
    work_dir = pathlib.Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    font_dir = pathlib.Path(args.font_dir).resolve() if args.font_dir else (work_dir / "fonts_free")
    out_tar = pathlib.Path(args.out_tar).resolve() if args.out_tar else (work_dir / "clean_lite_v2_models.tar.gz")
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    ensure_open_fonts(font_dir)

    env = dict(os.environ)
    env["FONT_DIR"] = str(font_dir)
    env["EXCLUDE_POOLS"] = "u_ir,u_rvl,u_jdoc"

    print("[2/5] Verifying Rule-Zero governance & measuring baseline `commercial_lite` / `commercial_lite_int8` metrics ...", flush=True)
    run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)

    base_lite_hold_p = work_dir / "base_lite_holdout.json"
    base_int8_hold_p = work_dir / "base_lite_int8_holdout.json"
    run_cmd(
        [sys.executable, "eval_holdout_audit.py", "--profile", "commercial_lite", "--font-dir", str(font_dir), "--out-json", str(base_lite_hold_p)],
        cwd=OCR_DIR,
        env=env,
    )
    run_cmd(
        [sys.executable, "eval_holdout_audit.py", "--profile", "commercial_lite_int8", "--font-dir", str(font_dir), "--out-json", str(base_int8_hold_p)],
        cwd=OCR_DIR,
        env=env,
    )
    base_lite_hold = json.loads(base_lite_hold_p.read_text(encoding="utf-8"))
    base_int8_hold = json.loads(base_int8_hold_p.read_text(encoding="utf-8"))

    # Baseline lite/lite-int8 currently fail --strict (58/90 & 57/90, stamp_clean=False), so record non-strict baseline
    base_lite_forms = run_multi_pattern("commercial_lite", work_dir / "base_lite_forms", env, strict=False)
    base_int8_forms = run_multi_pattern("commercial_lite_int8", work_dir / "base_lite_int8_forms", env, strict=False)

    print("[3/5] Running `commercial_lite_v2.py` (FP32 Distillation + QAT-INT8) ...", flush=True)
    models_out = work_dir / "models_lite_v2"
    train_cmd = [
        sys.executable,
        "commercial_lite_v2.py",
        str(models_out),
        "--distill-steps",
        str(args.distill_steps),
        "--qat-steps",
        str(args.qat_steps),
    ]
    if args.smoke:
        train_cmd.append("--smoke")
    run_cmd(train_cmd, cwd=OCR_DIR, env=env)
    train_summary = json.loads((models_out / "lite_v2_train_summary.json").read_text(encoding="utf-8"))

    with tarfile.open(out_tar, "w:gz") as tf:
        for sub in ("g3f_clean_lite_p70", "g3f_clean_lite_p70_int8"):
            sdir = models_out / sub
            for fpath in sorted(sdir.rglob("*")):
                if fpath.is_file() and fpath.suffix in (".onnx", ".npz", ".txt"):
                    tf.add(fpath, arcname=f"{sub}/{fpath.name}")
        tf.add(models_out / "lite_v2_train_summary.json", arcname="lite_v2_train_summary.json")
    tar_sha256 = hashlib.sha256(out_tar.read_bytes()).hexdigest()

    print("[4/5] Evaluating trained `lite` & `lite-int8` models via ephemeral profiles ...", flush=True)
    p_lite_eval = OCR_DIR / "profiles" / "_lite_v2_eval.json"
    p_int8_eval = OCR_DIR / "profiles" / "_lite_int8_v2_eval.json"

    prof_lite = {
        "name": "_lite_v2_eval",
        "base": "commercial_lite",
        "read": {"models": {"main": str(models_out / "g3f_clean_lite_p70" / "line_body.onnx")}},
    }
    prof_int8 = {
        "name": "_lite_int8_v2_eval",
        "base": "commercial_lite_int8",
        "read": {"models": {"main": str(models_out / "g3f_clean_lite_p70_int8" / "line_body.onnx")}},
    }

    try:
        p_lite_eval.write_text(json.dumps(prof_lite, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        p_int8_eval.write_text(json.dumps(prof_int8, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)

        new_lite_hold_p = work_dir / "new_lite_holdout.json"
        new_int8_hold_p = work_dir / "new_lite_int8_holdout.json"
        run_cmd(
            [sys.executable, "eval_holdout_audit.py", "--profile", "_lite_v2_eval", "--font-dir", str(font_dir), "--out-json", str(new_lite_hold_p)],
            cwd=OCR_DIR,
            env=env,
        )
        run_cmd(
            [sys.executable, "eval_holdout_audit.py", "--profile", "_lite_int8_v2_eval", "--font-dir", str(font_dir), "--out-json", str(new_int8_hold_p)],
            cwd=OCR_DIR,
            env=env,
        )
        new_lite_hold = json.loads(new_lite_hold_p.read_text(encoding="utf-8"))
        new_int8_hold = json.loads(new_int8_hold_p.read_text(encoding="utf-8"))

        strict_eval = not args.smoke
        new_lite_forms = run_multi_pattern("_lite_v2_eval", work_dir / "new_lite_forms", env, strict=strict_eval)
        new_int8_forms = run_multi_pattern("_lite_int8_v2_eval", work_dir / "new_lite_int8_forms", env, strict=strict_eval)
    finally:
        if p_lite_eval.exists():
            p_lite_eval.unlink()
        if p_int8_eval.exists():
            p_int8_eval.unlink()

    print("[5/5] Compiling acceptance gate verdict & metrics JSON ...", flush=True)
    blocking: List[str] = []
    fp32_mb = float(train_summary["fp32"]["line_body_mb"])
    int8_mb = float(train_summary["int8"]["line_body_mb"])
    int8_agree = float(train_summary["int8"]["fp32_real_agree"])

    if not (new_lite_forms["rule_zero_ok"] and new_int8_forms["rule_zero_ok"]):
        blocking.append("Rule-zero check failed (read.fixes must be empty).")
    if not (new_lite_hold["has_ringi_shohyo"] and new_int8_hold["has_ringi_shohyo"]):
        blocking.append("Audit vocabulary check failed: '稟' or '憑' missing from trained lite/lite-int8 chars.txt.")
    if fp32_mb > args.max_fp32_body_mb:
        blocking.append(f"FP32 g3f_clean_lite_p70 line_body.onnx ({fp32_mb:.3f} MB) exceeds {args.max_fp32_body_mb:.2f} MB cap.")
    if int8_mb > args.max_int8_body_mb:
        blocking.append(f"QDQ INT8 g3f_clean_lite_p70_int8 line_body.onnx ({int8_mb:.3f} MB) exceeds {args.max_int8_body_mb:.2f} MB cap.")

    if not args.smoke:
        if int8_agree < 0.930:
            blocking.append(f"INT8 vs FP32 lite agreement ({int8_agree:.4f}) below 0.930 floor.")
        if not new_lite_forms["all_passed"]:
            blocking.append("Trained commercial_lite failed strict 4-form structural/stamp_clean/min-pct check.")
        if not new_int8_forms["all_passed"]:
            blocking.append("Trained commercial_lite_int8 failed strict 4-form structural/stamp_clean/min-pct check.")
        if new_lite_forms["pct"] < args.target_lite_forms_pct:
            blocking.append(
                f"commercial_lite 4-form accuracy ({new_lite_forms['pct']:.2f}% [{new_lite_forms['hit']}/{new_lite_forms['total']}]) "
                f"below target {args.target_lite_forms_pct:.1f}%. Missed: {new_lite_forms['missed']}"
            )
        if new_int8_forms["pct"] < args.target_int8_forms_pct:
            blocking.append(
                f"commercial_lite_int8 4-form accuracy ({new_int8_forms['pct']:.2f}% [{new_int8_forms['hit']}/{new_int8_forms['total']}]) "
                f"below target {args.target_int8_forms_pct:.1f}%. Missed: {new_int8_forms['missed']}"
            )
        if new_lite_forms["avg_wall_ms"] > args.max_latency_ms or new_int8_forms["avg_wall_ms"] > args.max_latency_ms:
            blocking.append(
                f"Latency exceeded {args.max_latency_ms:.1f} ms cap (lite={new_lite_forms['avg_wall_ms']:.1f}ms, int8={new_int8_forms['avg_wall_ms']:.1f}ms)."
            )
        if new_lite_hold["overall_acc"] < base_lite_hold["overall_acc"] + 15.0:
            blocking.append(
                f"commercial_lite holdout gain too small ({base_lite_hold['overall_acc']:.2f}% -> {new_lite_hold['overall_acc']:.2f}%)."
            )
        if new_int8_hold["overall_acc"] < base_int8_hold["overall_acc"] + 15.0:
            blocking.append(
                f"commercial_lite_int8 holdout gain too small ({base_int8_hold['overall_acc']:.2f}% -> {new_int8_hold['overall_acc']:.2f}%)."
            )
    else:
        if int8_agree < 0.700:
            blocking.append(f"Smoke INT8 vs FP32 agreement ({int8_agree:.4f}) unexpectedly low (< 0.700).")

    passed = len(blocking) == 0
    metrics = {
        "passed": passed,
        "mode": "smoke" if args.smoke else "full_gpu_lite_v2",
        "elapsed_sec": round(time.time() - t_start, 1),
        "rule_zero_ok": True,
        "vocab_expansion": {
            "before": train_summary["old_vocab_size"],
            "after": train_summary["new_vocab_size"],
            "added_chars_count": train_summary["added_chars_count"],
            "has_ringi_shohyo": bool(new_lite_hold["has_ringi_shohyo"] and new_int8_hold["has_ringi_shohyo"]),
        },
        "model_sizes_mb": {
            "lite_fp32_body_mb": fp32_mb,
            "lite_int8_body_mb": int8_mb,
            "artifacts_tar_mb": round(out_tar.stat().st_size / (1024 * 1024), 3),
            "artifacts_tar_sha256": tar_sha256,
        },
        "train_agreement": {
            "fp32_vs_teacher_real_agree": train_summary["fp32"]["teacher_real_agree"],
            "int8_vs_fp32_real_agree": int8_agree,
            "fp32_blank_clean_rate": train_summary["fp32"]["blank_clean_rate"],
        },
        "commercial_lite": {
            "holdout_baseline_acc": base_lite_hold["overall_acc"],
            "holdout_new_acc": new_lite_hold["overall_acc"],
            "holdout_delta_pct": round(new_lite_hold["overall_acc"] - base_lite_hold["overall_acc"], 2),
            "holdout_categories": {k: v["acc"] for k, v in new_lite_hold["categories"].items()},
            "forms_baseline_hit": base_lite_forms["hit"],
            "forms_baseline_pct": base_lite_forms["pct"],
            "forms_new_hit": new_lite_forms["hit"],
            "forms_new_pct": new_lite_forms["pct"],
            "forms_delta_hit": new_lite_forms["hit"] - base_lite_forms["hit"],
            "avg_wall_ms": new_lite_forms["avg_wall_ms"],
            "all_passed": new_lite_forms["all_passed"],
            "remaining_missed": new_lite_forms["missed"],
            "per_form": new_lite_forms["per_form"],
        },
        "commercial_lite_int8": {
            "holdout_baseline_acc": base_int8_hold["overall_acc"],
            "holdout_new_acc": new_int8_hold["overall_acc"],
            "holdout_delta_pct": round(new_int8_hold["overall_acc"] - base_int8_hold["overall_acc"], 2),
            "holdout_categories": {k: v["acc"] for k, v in new_int8_hold["categories"].items()},
            "forms_baseline_hit": base_int8_forms["hit"],
            "forms_baseline_pct": base_int8_forms["pct"],
            "forms_new_hit": new_int8_forms["hit"],
            "forms_new_pct": new_int8_forms["pct"],
            "forms_delta_hit": new_int8_forms["hit"] - base_int8_forms["hit"],
            "avg_wall_ms": new_int8_forms["avg_wall_ms"],
            "all_passed": new_int8_forms["all_passed"],
            "remaining_missed": new_int8_forms["missed"],
            "per_form": new_int8_forms["per_form"],
        },
        "blocking_issues": blocking,
        "failure_reason": "; ".join(blocking) if blocking else "",
    }

    local_metrics_path = work_dir / "lite_v2_metrics.json"
    metrics_txt = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    local_metrics_path.write_text(metrics_txt, encoding="utf-8")

    env_metrics_p = os.environ.get("COLAB_BENCH_METRICS_JSON", "").strip()
    if env_metrics_p:
        pathlib.Path(env_metrics_p).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(env_metrics_p).write_text(metrics_txt, encoding="utf-8")

    print("\n===METRICS_JSON_START===")
    sys.stdout.write(metrics_txt)
    print("===METRICS_JSON_END===", flush=True)

    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
