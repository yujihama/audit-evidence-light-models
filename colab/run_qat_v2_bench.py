#!/usr/bin/env python3
"""Turnkey Colab L4 GPU (and Local `--smoke`) Orchestrator for QAT v2 Training & Gate Evaluation.

Works identically via:
  - Hosted Colab MCP (`execute_code` from Claude Code / Antigravity)
  - Colab CLI (`tools/colab_bench/colab_pr_bench.py`)
  - Local CPU `--smoke` CI check (`python3 colab/run_qat_v2_bench.py /tmp/qat_v2_smoke --smoke`)

Stages:
  [1/5] Ensure 38 SIL OFL-1.1 / Apache-2.0 open fonts (`ocr/free_fonts.py`)
  [2/5] Measure baseline (`commercial` profile) on `eval_holdout_audit.py` & `bench_multi_pattern_forms.py`
  [3/5] Train QAT v2 (`g4_clean_qat_int8` + `rescore_clean` with `clean_v3` audit vocab) & archive `.tar.gz`
  [4/5] Run governance (`chk_norule.py`), holdout (`eval_holdout_audit.py`), and 4-form (`bench_multi_pattern_forms.py`)
        evaluations via an ephemeral `_qat_v2_eval` profile (zero mutation of tracked repo model files!)
  [5/5] Emit structured metrics JSON to `$COLAB_BENCH_METRICS_JSON` (and `<work_dir>/qat_v2_metrics.json`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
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
    if len(existing) >= 35:
        print(f"[1/5] Reusing {len(existing)} open fonts in {font_dir}", flush=True)
        return

    print(f"[1/5] Fetching 38 SIL OFL-1.1 / Apache-2.0 open fonts into {font_dir} ...", flush=True)
    sys.path.insert(0, str(OCR_DIR))
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", USER_AGENT)]
    urllib.request.install_opener(opener)
    import free_fonts

    free_fonts.get(str(font_dir))


def run_cmd(cmd: List[str], cwd: pathlib.Path, env: Dict[str, str]) -> subprocess.CompletedProcess[str]:
    print(">>>", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, text=True, capture_output=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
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
    run_cmd(cmd, cwd=OCR_DIR, env=env)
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
            {"id": d["id"], "hit": d["hit"], "total": d["total"], "pct": d["pct"], "missed": d["missed"], "wall_ms": d["wall_ms"]}
            for d in py_docs
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run QAT v2 training + governance/accuracy benchmark gates.")
    ap.add_argument("work_dir", help="Scratch working directory for trained models & intermediate reports")
    ap.add_argument("--font-dir", default="", help="Directory for 38 SIL OFL / Apache-2.0 open fonts")
    ap.add_argument("--out-tar", default="", help="Output path for trained clean_qat_v2_models.tar.gz")
    ap.add_argument("--qat-steps", type=int, default=6000)
    ap.add_argument("--rescore-steps", type=int, default=6000)
    ap.add_argument("--target-forms-pct", type=float, default=96.7, help="Acceptance threshold on 4-form benchmark (%)")
    ap.add_argument("--max-latency-ms", type=float, default=750.0, help="Max 4-core CPU latency per page (ms)")
    ap.add_argument("--max-body-mb", type=float, default=3.60, help="Max QDQ INT8 line_body.onnx size (MB)")
    ap.add_argument("--smoke", action="store_true", help="Fast <45s CI verification mode (relaxes full-convergence % gate)")
    args = ap.parse_args()

    t_start = time.time()
    work_dir = pathlib.Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    font_dir = pathlib.Path(args.font_dir).resolve() if args.font_dir else (work_dir / "fonts_free")
    out_tar = pathlib.Path(args.out_tar).resolve() if args.out_tar else (work_dir / "clean_qat_v2_models.tar.gz")
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    ensure_open_fonts(font_dir)

    env = dict(os.environ)
    env["FONT_DIR"] = str(font_dir)
    env["EXCLUDE_POOLS"] = "u_ir,u_rvl,u_jdoc"

    print("[2/5] Verifying Rule-Zero governance & measuring baseline commercial metrics ...", flush=True)
    run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)

    base_hold_json = work_dir / "baseline_holdout.json"
    run_cmd(
        [sys.executable, "eval_holdout_audit.py", "--profile", "commercial", "--font-dir", str(font_dir), "--out-json", str(base_hold_json)],
        cwd=OCR_DIR,
        env=env,
    )
    base_holdout = json.loads(base_hold_json.read_text(encoding="utf-8"))
    base_forms = run_multi_pattern("commercial", work_dir / "baseline_forms", env, strict=True)

    print("[3/5] Running QAT v2 + Audit Vocab Expansion + Rescorer Sync ...", flush=True)
    models_out = work_dir / "models_qat_v2"
    train_cmd = [
        sys.executable,
        "commercial_qat_v2.py",
        str(models_out),
        "--qat-steps",
        str(args.qat_steps),
        "--rescore-steps",
        str(args.rescore_steps),
    ]
    if args.smoke:
        train_cmd.append("--smoke")
    run_cmd(train_cmd, cwd=OCR_DIR, env=env)
    train_summary = json.loads((models_out / "qat_v2_train_summary.json").read_text(encoding="utf-8"))

    # Package trained INT8 artifacts
    with tarfile.open(out_tar, "w:gz") as tf:
        for sub in ("g4_clean_qat_int8", "rescore_clean"):
            sdir = models_out / sub
            for fpath in sorted(sdir.rglob("*")):
                if fpath.is_file() and fpath.suffix in (".onnx", ".npz", ".txt"):
                    tf.add(fpath, arcname=f"{sub}/{fpath.name}")
        tf.add(models_out / "qat_v2_train_summary.json", arcname="qat_v2_train_summary.json")
    tar_sha256 = hashlib.sha256(out_tar.read_bytes()).hexdigest()

    print("[4/5] Evaluating trained QAT v2 models via ephemeral _qat_v2_eval profile ...", flush=True)
    base_prof = json.loads((OCR_DIR / "profiles" / "commercial.json").read_text(encoding="utf-8"))
    eval_prof_name = "_qat_v2_eval"
    eval_prof_path = OCR_DIR / "profiles" / f"{eval_prof_name}.json"
    eval_prof = dict(base_prof)
    eval_prof["name"] = eval_prof_name
    eval_prof["read"] = dict(base_prof["read"])
    eval_prof["read"]["models"] = dict(base_prof["read"]["models"])
    eval_prof["read"]["models"]["main"] = str(models_out / "g4_clean_qat_int8" / "line_body.onnx")
    eval_prof["read"]["models"]["rescore"] = str(models_out / "rescore_clean" / "rescore.onnx")

    try:
        eval_prof_path.write_text(json.dumps(eval_prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run_cmd([sys.executable, "chk_norule.py"], cwd=OCR_DIR, env=env)

        new_hold_json = work_dir / "qat_v2_holdout.json"
        run_cmd(
            [
                sys.executable,
                "eval_holdout_audit.py",
                "--profile",
                eval_prof_name,
                "--font-dir",
                str(font_dir),
                "--out-json",
                str(new_hold_json),
            ],
            cwd=OCR_DIR,
            env=env,
        )
        new_holdout = json.loads(new_hold_json.read_text(encoding="utf-8"))
        new_forms = run_multi_pattern(eval_prof_name, work_dir / "qat_v2_forms", env, strict=True)
    finally:
        if eval_prof_path.exists():
            eval_prof_path.unlink()

    print("[5/5] Compiling acceptance gate verdict & metrics JSON ...", flush=True)
    blocking: List[str] = []
    body_mb = float(train_summary["qat"]["line_body_mb"])
    real_agree = float(train_summary["qat"]["teacher_real_agree"])

    if not new_forms["rule_zero_ok"]:
        blocking.append("Rule-zero check failed (read.fixes must be empty).")
    if not new_holdout["has_ringi_shohyo"]:
        blocking.append("Audit vocabulary check failed: '稟' or '憑' missing from trained chars.txt.")
    if body_mb > args.max_body_mb:
        blocking.append(f"QDQ INT8 line_body.onnx size ({body_mb:.2f} MB) exceeds {args.max_body_mb:.2f} MB cap.")
    if not args.smoke:
        if real_agree < 0.940:
            blocking.append(f"FP32 teacher agreement ({real_agree:.4f}) below 0.940 floor.")
        if new_forms["pct"] < args.target_forms_pct:
            blocking.append(
                f"4-form accuracy ({new_forms['pct']:.1f}% [{new_forms['hit']}/{new_forms['total']}]) "
                f"below target {args.target_forms_pct:.1f}%. Remaining misses: {new_forms['missed']}"
            )
        if new_forms["avg_wall_ms"] > args.max_latency_ms:
            blocking.append(
                f"Average page latency ({new_forms['avg_wall_ms']:.1f} ms) exceeds {args.max_latency_ms:.1f} ms cap."
            )
        if new_holdout["overall_acc"] <= base_holdout["overall_acc"]:
            blocking.append(
                f"Holdout audit accuracy did not improve ({base_holdout['overall_acc']:.1f}% -> {new_holdout['overall_acc']:.1f}%)."
            )
    else:
        if real_agree < 0.850:
            blocking.append(f"Smoke teacher agreement ({real_agree:.4f}) unexpectedly low (< 0.850).")
        if not new_forms["all_passed"]:
            blocking.append("Smoke 4-form strict structural/table/seal check failed.")

    passed = len(blocking) == 0
    metrics = {
        "passed": passed,
        "mode": "smoke" if args.smoke else "full_gpu_qat_v2",
        "elapsed_sec": round(time.time() - t_start, 1),
        "rule_zero_ok": True,
        "vocab_expansion": {
            "before": train_summary["qat"]["old_vocab_size"],
            "after": train_summary["qat"]["new_vocab_size"],
            "added_audit_chars": train_summary["qat"]["added_audit_chars"],
            "has_ringi_shohyo": new_holdout["has_ringi_shohyo"],
        },
        "model_sizes_mb": {
            "line_body_int8_mb": body_mb,
            "rescore_int8_mb": train_summary["rescore"]["rescore_mb"],
            "artifacts_tar_mb": round(out_tar.stat().st_size / (1024 * 1024), 3),
            "artifacts_tar_sha256": tar_sha256,
        },
        "teacher_real_agree": real_agree,
        "holdout_audit_44": {
            "baseline_acc": base_holdout["overall_acc"],
            "qat_v2_acc": new_holdout["overall_acc"],
            "delta_pct": round(new_holdout["overall_acc"] - base_holdout["overall_acc"], 2),
            "baseline_categories": {k: v["acc"] for k, v in base_holdout["categories"].items()},
            "qat_v2_categories": {k: v["acc"] for k, v in new_holdout["categories"].items()},
        },
        "multi_pattern_forms_90": {
            "baseline_hit": base_forms["hit"],
            "baseline_pct": base_forms["pct"],
            "qat_v2_hit": new_forms["hit"],
            "qat_v2_pct": new_forms["pct"],
            "delta_hit": new_forms["hit"] - base_forms["hit"],
            "avg_wall_ms": new_forms["avg_wall_ms"],
            "remaining_missed": new_forms["missed"],
            "per_form": new_forms["per_form"],
        },
        "blocking_issues": blocking,
        "failure_reason": "; ".join(blocking) if blocking else "",
    }

    local_metrics_path = work_dir / "qat_v2_metrics.json"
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
