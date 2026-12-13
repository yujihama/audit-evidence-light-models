#!/usr/bin/env python3
"""Orchestrate PR GPU Benchmarks on Google Colab (`google-colab-cli`) and publish `handoff_report.json` to Google Drive `colab-gpu-bench/reports/`.

Standalone application completely separated from `github-pr-bridge`:
  - Uses dedicated Google Drive workspace `colab-gpu-bench` (`reports`: 1Ya_osxuxjIPWegV0hCgzXDXfs3Ep9MBL)
  - Publishes reports to standalone `colab-gpu-bench-sink` GAS Web App (`COLAB_BENCH_SINK_URL` + `COLAB_BENCH_REPORT_TOKEN`)
    which holds ZERO GitHub repository write credentials, or via direct Google Drive v3 API (`GDRIVE_ACCESS_TOKEN`).

Safety & Governance Guardrails:
  1. Zero-Secret Colab VM: Packages a clean `.git`-excluded tarball of the checked-out PR commit;
     never uses `colab exec --env` (which logs plaintext env vars into `~/.config/colab-cli/history/*.jsonl`).
  2. Compute Unit (CU) Budget Guard: Parses `colab usage` before provisioning and aborts if balance < `--min-cu`.
  3. Strict GPU Allowlist & Availability Cascade: Validates GPU names (`H100`, `A100`, `G4`, `L4`, `T4`, `CPU`)
     to prevent `colab-cli`'s silent unknown-GPU -> A100 fallback trap, cascading (e.g., `L4,T4`) on capacity 412 errors.
  4. Guaranteed VM Teardown: Always calls `colab stop -s <session>` inside `finally:` and verifies cleanup via `colab sessions`.

License: MIT
Zero external Python package dependencies (Python 3.10+ stdlib + `colab` CLI).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import datetime as dt
import fnmatch
import json
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

VALID_GPUS = {"H100", "A100", "G4", "L4", "T4", "CPU"}
DEFAULT_REPORTS_FOLDER_ID = "1Ya_osxuxjIPWegV0hCgzXDXfs3Ep9MBL"
DEFAULT_ARTIFACTS_FOLDER_ID = "11fRzeAHbOhw6Tb_iGv934J5fMeszOrbH"
MAX_SINK_INLINE_ARTIFACT_BYTES = 30 * 1024 * 1024  # 30 MB raw per single GAS POST (~40 MB base64, under 45 MB GAS cap)
MAX_MCP_DRIVE_PART_BYTES = 7 * 1024 * 1024 + 512 * 1024  # 7.5 MB per Drive file (strictly under 10 MB MCP download cap)
MAX_TOTAL_CHUNKED_ARTIFACT_BYTES = 240 * 1024 * 1024  # 240 MB total across <= 32 chunked POSTs
DEFAULT_SINK_URL = "https://script.google.com/macros/s/AKfycby9jkBu1mlUprJ838TujOVPuWM3zNAXvOLJccwMvcQBFHmhNxIyqTFXZbd0Pr6Ik_ao/exec"
MAX_ITERATIONS_DEFAULT = 3
PROXY_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB chunks avoid Colab Jupyter proxy write timeouts

EXCLUDED_TAR_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    "target",
}


def run_proc(
    cmd: List[str],
    cwd: Optional[pathlib.Path] = None,
    check: bool = True,
    input_bytes: Optional[bytes] = None,
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        input=input_bytes,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        out = proc.stdout.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {err or out or proc.returncode}")
    return proc


def colab_base_cmd(colab_bin: str, auth_mode: str) -> List[str]:
    cmd = [colab_bin]
    if auth_mode:
        cmd.append(f"--auth={auth_mode}")
    return cmd


def query_cu_balance(colab_bin: str, auth_mode: str) -> Tuple[Optional[float], str]:
    proc = run_proc([*colab_base_cmd(colab_bin, auth_mode), "usage"], check=False)
    raw = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        return None, raw

    patterns = [
        r"(?:balance|available|remaining)[^\d]{0,20}(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:compute\s+units|cu\b|ccu\b)",
    ]
    for pat in patterns:
        m = re.search(pat, raw, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1)), raw
            except ValueError:
                pass
    return None, raw


def parse_gpu_cascade(cascade_str: str) -> List[str]:
    gpus = [g.strip().upper() for g in cascade_str.split(",") if g.strip()]
    if not gpus:
        raise ValueError("GPU cascade cannot be empty.")
    for g in gpus:
        if g not in VALID_GPUS:
            raise ValueError(
                f"Unsupported GPU type {g!r}. Must be one of {sorted(VALID_GPUS)} "
                "(preventing colab-cli's silent fallback to A100)."
            )
    return gpus


def build_repo_tarball(repo_dir: pathlib.Path, out_tar: pathlib.Path, exclude_globs: Optional[List[str]] = None) -> int:
    count = 0
    excl = list(exclude_globs or [])
    repo_resolved = repo_dir.resolve()
    with tarfile.open(out_tar, "w:gz") as tf:
        for root_str, dirs, files in os.walk(repo_resolved):
            dirs[:] = [d for d in sorted(dirs) if d not in EXCLUDED_TAR_DIRS and not d.endswith(".egg-info")]
            root_p = pathlib.Path(root_str)
            for fname in sorted(files):
                if fname in {".env", ".env.local"} or fname.endswith((".pem", ".key", ".pyc")):
                    continue
                fpath = root_p / fname
                if fpath.is_symlink():
                    continue
                rel = fpath.relative_to(repo_resolved).as_posix()
                if any(fnmatch.fnmatch(rel, pat) or rel.startswith(pat.rstrip("/") + "/") for pat in excl):
                    continue
                tf.add(fpath, arcname=rel)
                count += 1
    return count


def upload_file_resilient(base_c: List[str], session_name: str, local_path: pathlib.Path, remote_path: str) -> None:
    size = local_path.stat().st_size
    if size <= PROXY_CHUNK_BYTES:
        for attempt in range(1, 4):
            proc = run_proc([*base_c, "upload", "-s", session_name, str(local_path), remote_path], check=False)
            if proc.returncode == 0:
                return
            if attempt == 3:
                err = (proc.stderr + b" " + proc.stdout).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"colab upload failed after 3 attempts ({remote_path}): {err}")
            time.sleep(2.0 * attempt)
        return

    raw = local_path.read_bytes()
    n_parts = (len(raw) + PROXY_CHUNK_BYTES - 1) // PROXY_CHUNK_BYTES
    print(f"[upload] Splitting {local_path.name} ({size} bytes) into {n_parts} x 4MB chunks ...", flush=True)
    for idx in range(n_parts):
        part_local = local_path.parent / f"{local_path.name}.part{idx:04d}"
        part_local.write_bytes(raw[idx * PROXY_CHUNK_BYTES : (idx + 1) * PROXY_CHUNK_BYTES])
        part_remote = f"{remote_path}.part{idx:04d}"
        try:
            upload_file_resilient(base_c, session_name, part_local, part_remote)
        finally:
            part_local.unlink(missing_ok=True)


def download_artifacts_resilient(
    base_c: List[str], session_name: str, remote_tar: str, local_tar: pathlib.Path, n_parts: int
) -> bool:
    if n_parts and n_parts > 0:
        chunks: List[bytes] = []
        for idx in range(n_parts):
            part_local = local_tar.parent / f"{local_tar.name}.part{idx:04d}"
            part_remote = f"{remote_tar}.part{idx:04d}"
            ok = False
            for attempt in range(1, 4):
                p = run_proc([*base_c, "download", "-s", session_name, part_remote, str(part_local)], check=False)
                if p.returncode == 0 and part_local.is_file():
                    chunks.append(part_local.read_bytes())
                    part_local.unlink(missing_ok=True)
                    ok = True
                    break
                time.sleep(2.0 * attempt)
            if not ok:
                return False
        local_tar.write_bytes(b"".join(chunks))
        return True

    for attempt in range(1, 4):
        p = run_proc([*base_c, "download", "-s", session_name, remote_tar, str(local_tar)], check=False)
        if p.returncode == 0 and local_tar.is_file():
            return True
        time.sleep(2.0 * attempt)
    return False


def allocate_colab_session(
    colab_bin: str,
    auth_mode: str,
    session_name: str,
    gpu_cascade: List[str],
    high_mem: bool,
) -> str:
    errors: List[str] = []
    max_attempts = 3 if len(gpu_cascade) == 1 else 2
    for gpu in gpu_cascade:
        cmd = [*colab_base_cmd(colab_bin, auth_mode), "new", "-s", session_name]
        if gpu != "CPU":
            cmd.extend(["--gpu", gpu])
        if high_mem and gpu not in {"G4", "L4", "H100"}:
            cmd.append("--high-mem")

        for attempt in range(1, max_attempts + 1):
            print(f"[colab] Requesting runtime session={session_name} tier={gpu} (attempt {attempt}/{max_attempts}) ...", flush=True)
            proc = run_proc(cmd, check=False)
            if proc.returncode == 0:
                print(f"[colab] Allocated {gpu} session '{session_name}'.", flush=True)
                return gpu
            msg = (proc.stderr + b" " + proc.stdout).decode("utf-8", errors="replace").strip()
            run_proc([*colab_base_cmd(colab_bin, auth_mode), "stop", "-s", session_name], check=False)
            if attempt < max_attempts:
                wait_s = 15.0 * attempt
                print(f"[colab] Tier {gpu} busy ({msg[:160]}). Retrying {gpu} in {wait_s:.0f}s ...", flush=True)
                time.sleep(wait_s)
            else:
                print(f"[colab] Tier {gpu} unavailable ({msg[:200]}). Trying next fallback ...", flush=True)
                errors.append(f"{gpu}: {msg[:240]}")

    raise RuntimeError("All requested Colab accelerator tiers failed:\n  - " + "\n  - ".join(errors))


def evaluate_verdict(
    bench_out: Dict[str, Any],
    iteration: int,
    max_iterations: int,
) -> Tuple[str, List[str], str]:
    blocking: List[str] = []
    metrics = bench_out.get("metrics") or {}

    if not bench_out.get("ok"):
        err = bench_out.get("error") or ""
        exec_info = bench_out.get("execution") or {}
        if exec_info.get("timed_out"):
            blocking.append(f"Benchmark timed out after {exec_info.get('duration_sec')}s.")
        elif exec_info.get("exit_code") not in (None, 0):
            blocking.append(f"Benchmark command exited with non-zero status {exec_info.get('exit_code')}.")
        if err:
            blocking.append(err)

    if metrics.get("passed") is False:
        reason = str(metrics.get("failure_reason") or "metrics.json reported passed=false")
        blocking.append(reason)
    for item in metrics.get("blocking_issues") or []:
        blocking.append(str(item))

    if not blocking:
        return (
            "PASS",
            [],
            "All GPU benchmark checks passed. Ready for human review / merge decision.",
        )

    if iteration >= max_iterations:
        return (
            "NEEDS_HUMAN_DECISION",
            blocking,
            f"Reached max iteration cap ({iteration}/{max_iterations}) without convergence. Pause automated loop and escalate to human.",
        )

    return (
        "FIX_REQUIRED",
        blocking,
        f"Iteration {iteration}/{max_iterations} found blocking issues. Hand off report for targeted fix.",
    )


class _PostToGetRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code in (301, 302, 303) and req.get_method() == "POST":
            clean_headers = {
                k: v for k, v in req.header_items() if k.lower() not in ("content-length", "content-type")
            }
            return urllib.request.Request(newurl, data=None, headers=clean_headers, method="GET")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def bundle_returned_artifacts(art_dir: pathlib.Path) -> Optional[Tuple[str, bytes, str]]:
    """Locate single returned .tar.gz/.zip in art_dir or package art_dir contents into a deterministic .tar.gz."""
    if not art_dir.is_dir():
        return None
    files = sorted(p for p in art_dir.rglob("*") if p.is_file())
    if not files:
        return None
    if len(files) == 1 and files[0].name.endswith((".tar.gz", ".tgz", ".zip")):
        raw = files[0].read_bytes()
        mime = "application/zip" if files[0].name.endswith(".zip") else "application/gzip"
        return files[0].name, raw, mime

    tmp_tar = art_dir.parent / "_packed_colab_artifacts.tar.gz"
    try:
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for p in files:
                tf.add(p, arcname=p.relative_to(art_dir).as_posix())
        raw = tmp_tar.read_bytes()
    finally:
        tmp_tar.unlink(missing_ok=True)
    return "colab_artifacts.tar.gz", raw, "application/gzip"


def _post_json_to_sink(sink_url: str, req_dict: Dict[str, Any], timeout_sec: int = 180) -> Dict[str, Any]:
    payload = json.dumps(req_dict, ensure_ascii=False).encode("utf-8")
    curl_bin = shutil.which("curl")
    if curl_bin:
        proc = run_proc(
            [
                curl_bin,
                "-4",
                "-sS",
                "-L",
                "--max-time",
                str(timeout_sec),
                "-A",
                "colab-gpu-bench/1.4",
                "-H",
                "Content-Type: application/json; charset=utf-8",
                "-H",
                "Accept: application/json",
                "--data-binary",
                "@-",
                sink_url,
            ],
            input_bytes=payload,
        )
        return json.loads(proc.stdout.decode("utf-8", errors="replace"))

    req = urllib.request.Request(
        sink_url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(_PostToGetRedirectHandler())
    with opener.open(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _probe_sink_supports_chunk_api(sink_url: str) -> bool:
    try:
        curl_bin = shutil.which("curl")
        if curl_bin:
            p = run_proc([curl_bin, "-4", "-sS", "-L", "--max-time", "20", "-A", "colab-gpu-bench/1.4", sink_url], check=False)
            if p.returncode == 0:
                info = json.loads(p.stdout.decode("utf-8", errors="replace"))
                return bool(info.get("supports_chunk_api"))
        else:
            with urllib.request.urlopen(sink_url, timeout=20) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="replace"))
                return bool(info.get("supports_chunk_api"))
    except Exception:
        return False
    return False


def upload_report_via_colab_sink(
    sink_url: str,
    report_token: str,
    report_filename: str,
    report_obj: Dict[str, Any],
    artifact_tuple: Optional[Tuple[str, bytes, str]] = None,
) -> Dict[str, Any]:
    req_dict: Dict[str, Any] = {
        "report_token": report_token,
        "report_filename": report_filename,
        "report": report_obj,
    }
    if artifact_tuple is not None:
        art_name, art_bytes, art_mime = artifact_tuple
        full_sha = hashlib.sha256(art_bytes).hexdigest()
        if len(art_bytes) <= MAX_MCP_DRIVE_PART_BYTES:
            req_dict["artifact"] = {
                "filename": art_name,
                "mime_type": art_mime,
                "sha256": full_sha,
                "content_b64": base64.b64encode(art_bytes).decode("ascii"),
            }
        elif len(art_bytes) <= MAX_TOTAL_CHUNKED_ARTIFACT_BYTES:
            n_parts = (len(art_bytes) + MAX_MCP_DRIVE_PART_BYTES - 1) // MAX_MCP_DRIVE_PART_BYTES
            has_native_part_api = _probe_sink_supports_chunk_api(sink_url)
            mode_str = "GAS v2.1 upload_part" if has_native_part_api else "GAS v2.0 skip_email carrier"
            print(
                f"[drive] Splitting {art_name} ({len(art_bytes)} bytes) into {n_parts} x <=7.5MB MCP-safe Drive parts ({mode_str}) ...",
                flush=True,
            )
            parts_meta: List[Dict[str, Any]] = []
            carrier_reports: List[str] = []
            repo_name = str(report_obj.get("repo") or "owner/repo")
            pr_num = int(report_obj.get("pr_number") or 0)
            iter_num = int(report_obj.get("iteration") or 1)
            stem_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", report_filename[:-5])

            for idx in range(n_parts):
                chunk = art_bytes[idx * MAX_MCP_DRIVE_PART_BYTES : (idx + 1) * MAX_MCP_DRIVE_PART_BYTES]
                c_sha = hashlib.sha256(chunk).hexdigest()
                part_fname = f"{art_name}.part{idx:04d}"
                art_payload = {
                    "filename": part_fname,
                    "mime_type": "application/octet-stream",
                    "sha256": c_sha,
                    "content_b64": base64.b64encode(chunk).decode("ascii"),
                }
                if has_native_part_api:
                    part_req = {
                        "report_token": report_token,
                        "action": "upload_part",
                        "repo": repo_name,
                        "pr_number": pr_num,
                        "iteration": iter_num,
                        "part_index": idx,
                        "total_parts": n_parts,
                        "artifact": art_payload,
                    }
                else:
                    carrier_name = f"_partcarrier_{stem_slug}_p{idx:04d}.json"
                    part_req = {
                        "report_token": report_token,
                        "skip_email": True,
                        "report_filename": carrier_name,
                        "report": {
                            "schema_version": "1.0",
                            "is_artifact_part_carrier": True,
                            "parent_report_filename": report_filename,
                            "repo": repo_name,
                            "pr_number": pr_num,
                            "iteration": iter_num,
                            "part_index": idx,
                            "total_parts": n_parts,
                        },
                        "artifact": art_payload,
                    }
                p_res = _post_json_to_sink(sink_url, part_req)
                if not p_res.get("ok") or not p_res.get("artifact"):
                    raise RuntimeError(f"Failed uploading artifact part {idx + 1}/{n_parts}: {p_res}")
                am = dict(p_res["artifact"])
                am["part_index"] = idx
                parts_meta.append(am)
                if p_res.get("report_file_name"):
                    carrier_reports.append(str(p_res["report_file_name"]))
                print(
                    f"[drive]   uploaded part {idx + 1}/{n_parts}: id={am.get('file_id')} ({len(chunk)} bytes)",
                    flush=True,
                )

            chunked_manifest: Dict[str, Any] = {
                "is_chunked": True,
                "file_id": "",
                "file_name": art_name,
                "view_url": parts_meta[0].get("view_url", "") if parts_meta else "",
                "size_bytes": len(art_bytes),
                "total_bytes": len(art_bytes),
                "sha256": full_sha,
                "num_parts": n_parts,
                "max_part_bytes": MAX_MCP_DRIVE_PART_BYTES,
                "parts": parts_meta,
            }
            if carrier_reports:
                chunked_manifest["carrier_report_filenames"] = carrier_reports
            report_obj["drive_artifact"] = chunked_manifest
        else:
            print(
                f"[drive] Artifact {art_name} ({len(art_bytes)} bytes) exceeds {MAX_TOTAL_CHUNKED_ARTIFACT_BYTES} byte cap; uploading report JSON only.",
                flush=True,
            )

    res = _post_json_to_sink(sink_url, req_dict)
    if "drive_artifact" in report_obj and not res.get("artifact"):
        res["artifact"] = report_obj["drive_artifact"]
    return res


def upload_file_via_gdrive_api(
    access_token: str,
    folder_id: str,
    filename: str,
    raw_bytes: bytes,
    mime_type: str = "application/json",
) -> Dict[str, Any]:
    boundary = "===colab_bench_" + secrets.token_hex(12) + "==="
    meta = json.dumps({"name": filename, "parents": [folder_id]}).encode("utf-8")
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
        + meta
        + f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n".encode("utf-8")
        + raw_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,webViewLink",
        data=body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": f"multipart/related; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def format_pr_markdown_comment(report: Dict[str, Any], drive_url: str) -> str:
    hw = report.get("hardware") or {}
    cu = report.get("compute_units") or {}
    exec_info = report.get("execution") or {}
    verdict = report["verdict"]

    lines = [
        f"## Colab GPU Benchmark Report (`{verdict}`)",
        "",
        f"- **Repository / PR**: `{report['repo']}` #{report['pr_number']} (`{report['head_branch']}` @ `{report['commit_sha'][:7]}`)",
        f"- **Iteration**: `{report['iteration']} / {report['max_iterations']}`",
        f"- **Allocated Runtime**: `{hw.get('gpu_name', report['requested_tier_allocated'])}` (VRAM `{hw.get('gpu_vram_mb', 0)} MB`)",
        f"- **Duration**: `{exec_info.get('duration_sec', 0)}s` (exit `{exec_info.get('exit_code', 'N/A')}`)",
    ]
    if cu.get("spent_estimate") is not None:
        lines.append(
            f"- **Colab Compute Units**: `{cu.get('before')} -> {cu.get('after')}` (spent `{cu.get('spent_estimate'):.2f} CU`)"
        )
    if drive_url:
        lines.append(f"- **Drive Handoff Report**: [handoff_report.json]({drive_url})")
    if report.get("drive_artifact"):
        da = report["drive_artifact"]
        if da.get("is_chunked") and da.get("parts"):
            lines.append(
                f"- **Drive Trained Artifact (MCP-Chunked)**: `{da.get('file_name', 'artifact.tar.gz')}` "
                f"(`{da.get('size_bytes', 0)} bytes` across `{da.get('num_parts', len(da['parts']))}` <=7.5MB parts, sha256 `{str(da.get('sha256', ''))[:12]}...`)"
            )
        elif da.get("view_url"):
            lines.append(f"- **Drive Trained Artifact**: [{da.get('file_name', 'artifact.tar.gz')}]({da['view_url']}) (`{da.get('size_bytes', 0)} bytes`)")

    metrics = report.get("metrics") or {}
    if metrics:
        lines.extend(["", "### Metrics", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```"])

    if report.get("blocking_issues"):
        lines.extend(["", "### Blocking Issues"])
        for b in report["blocking_issues"]:
            lines.append(f"- {b}")

    lines.extend(["", f"**Next Action**: {report['next_recommended_action']}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PR code on Google Colab GPU and publish handoff_report.json to Drive.")
    parser.add_argument("--repo", required=True, help="GitHub repository in owner/repo format")
    parser.add_argument("--pr-number", type=int, default=0, help="Pull Request number")
    parser.add_argument("--head-branch", default="", help="PR head branch name")
    parser.add_argument("--commit-sha", default="", help="Checked-out git commit SHA")
    parser.add_argument("--repo-dir", default=".", help="Path to local checked-out PR repository")
    parser.add_argument("--bench-cmd", default="", help="Benchmark shell command to run inside Colab VM (overrides .colab_bench.json)")
    parser.add_argument("--requirements-file", default="", help="Optional requirements.txt relative to repo root")
    parser.add_argument("--pip-package", action="append", default=[], help="Extra pip package to install on Colab VM")
    parser.add_argument("--artifact-glob", action="append", default=[], help="Repo-relative glob of trained weights/outputs to pull back")
    parser.add_argument("--gpu-cascade", default="L4,T4", help="Comma-separated GPU fallback order (e.g. 'A100,L4,T4' or 'L4,T4')")
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM profile when supported")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if runtime has no NVIDIA GPU attached")
    parser.add_argument("--timeout", type=int, default=1800, help="Benchmark timeout in seconds (default: 1800)")
    parser.add_argument("--min-cu", type=float, default=100.0, help="Abort if Colab Compute Unit balance is below this threshold")
    parser.add_argument("--iteration", type=int, default=1, help="Current autonomous loop iteration number")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS_DEFAULT, help="Maximum loop iterations before human escalation")
    parser.add_argument("--colab-bin", default="colab", help="Path to `colab` CLI executable")
    parser.add_argument("--colab-auth", default="", choices=["", "oauth2", "adc"], help="Optional --auth flag for colab CLI")
    parser.add_argument("--out-report", default="./handoff_report.json", help="Local output path for handoff_report.json")
    parser.add_argument("--out-artifacts-dir", default="./colab_artifacts", help="Local directory to extract returned artifacts")
    parser.add_argument("--reports-folder-id", default=DEFAULT_REPORTS_FOLDER_ID, help="Google Drive colab-gpu-bench/reports folder ID")
    parser.add_argument("--artifacts-folder-id", default=DEFAULT_ARTIFACTS_FOLDER_ID, help="Google Drive colab-gpu-bench/artifacts folder ID")
    parser.add_argument("--sink-url", default=(os.environ.get("COLAB_BENCH_SINK_URL", "").strip() or DEFAULT_SINK_URL), help="Standalone colab-gpu-bench-sink GAS Web App URL")
    parser.add_argument("--no-drive-upload", action="store_true", help="Skip uploading report to Google Drive")
    parser.add_argument("--comment-pr", action="store_true", help="Post summary comment to GitHub PR via `gh pr comment`")
    args = parser.parse_args()

    repo_dir = pathlib.Path(args.repo_dir).resolve()
    if not repo_dir.is_dir():
        raise SystemExit(f"Repository directory not found: {repo_dir}")

    colab_bin = shutil.which(args.colab_bin) or args.colab_bin
    gpu_cascade = parse_gpu_cascade(args.gpu_cascade)

    commit_sha = args.commit_sha.strip()
    if not commit_sha and (repo_dir / ".git").exists():
        p = run_proc(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=False)
        if p.returncode == 0:
            commit_sha = p.stdout.decode("utf-8").strip()
    commit_sha = commit_sha or "unknown"

    head_branch = args.head_branch.strip()
    if not head_branch and (repo_dir / ".git").exists():
        p = run_proc(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir, check=False)
        if p.returncode == 0:
            head_branch = p.stdout.decode("utf-8").strip()
    head_branch = head_branch or "detached"

    cu_before, _ = query_cu_balance(colab_bin, args.colab_auth)
    if cu_before is not None:
        print(f"[budget] Current Colab CU balance: {cu_before:.2f} CU (min required: {args.min_cu:.2f} CU)", flush=True)
        if cu_before < args.min_cu:
            raise SystemExit(
                f"[budget] Aborting GPU run: remaining balance ({cu_before:.2f} CU) is below --min-cu ({args.min_cu:.2f} CU)."
            )
    else:
        print("[budget] Could not parse numeric CU balance from `colab usage`; continuing.", flush=True)

    short_repo = re.sub(r"[^a-z0-9]+", "", args.repo.split("/")[-1].lower())[:10] or "repo"
    session_name = f"prb-{short_repo}-{args.pr_number}-{secrets.token_hex(3)}"
    worker_script = pathlib.Path(__file__).resolve().parent / "colab_remote_worker.py"
    if not worker_script.is_file():
        raise SystemExit(f"Missing companion worker script: {worker_script}")

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="colab_pr_bench_"))
    allocated_tier = "NONE"
    bench_out: Dict[str, Any] = {}
    cu_after: Optional[float] = None

    repo_manifest: Dict[str, Any] = {}
    manifest_p = repo_dir / ".colab_bench.json"
    if manifest_p.is_file():
        try:
            repo_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            repo_manifest = {}
    use_remote_git = bool(repo_manifest.get("remote_git_clone", False)) and commit_sha != "unknown"
    exclude_paths = list(repo_manifest.get("exclude_paths") or [])
    manifest_cascade = repo_manifest.get("gpu_cascade")
    if manifest_cascade and args.gpu_cascade == "L4,T4":
        if isinstance(manifest_cascade, list):
            gpu_cascade = parse_gpu_cascade(",".join(str(x) for x in manifest_cascade))
        else:
            gpu_cascade = parse_gpu_cascade(str(manifest_cascade))
        print(f"[config] Overriding GPU cascade from .colab_bench.json -> {gpu_cascade}", flush=True)
    manifest_timeout = repo_manifest.get("timeout_sec")
    if isinstance(manifest_timeout, (int, float)) and args.timeout == 1800:
        args.timeout = int(manifest_timeout)

    try:
        tar_path = tmp_dir / "repo_pr.tar.gz"
        if use_remote_git:
            print(f"[pack] remote_git_clone=true -> Colab VM will clone {args.repo}@{commit_sha[:12]} directly over 10Gbps.", flush=True)
        else:
            file_count = build_repo_tarball(repo_dir, tar_path, exclude_globs=exclude_paths)
            print(f"[pack] Packed {file_count} repository files into {tar_path.stat().st_size} bytes.", flush=True)

        job_spec = {
            "repo": args.repo,
            "pr_number": args.pr_number,
            "head_branch": head_branch,
            "commit_sha": commit_sha,
            "remote_git_clone": use_remote_git,
            "bench_cmd": args.bench_cmd,
            "requirements_file": args.requirements_file,
            "pip_packages": args.pip_package,
            "artifact_paths": args.artifact_glob,
            "require_gpu": bool(args.require_gpu or any(g != "CPU" for g in gpu_cascade)),
            "timeout_sec": args.timeout,
        }
        spec_path = tmp_dir / "bench_job_spec.json"
        spec_path.write_text(json.dumps(job_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        allocated_tier = allocate_colab_session(
            colab_bin=colab_bin,
            auth_mode=args.colab_auth,
            session_name=session_name,
            gpu_cascade=gpu_cascade,
            high_mem=args.high_mem,
        )

        base_c = colab_base_cmd(colab_bin, args.colab_auth)
        if not use_remote_git:
            upload_file_resilient(base_c, session_name, tar_path, "/content/repo_pr.tar.gz")
        upload_file_resilient(base_c, session_name, spec_path, "/content/bench_job_spec.json")

        exec_proc = run_proc(
            [
                *base_c,
                "exec",
                "-s",
                session_name,
                "--timeout",
                str(max(args.timeout + 120, 300)),
                "-f",
                str(worker_script),
            ],
            check=False,
        )
        sys.stdout.write(exec_proc.stdout.decode("utf-8", errors="replace"))

        local_bench_json = tmp_dir / "bench_output.json"
        dl_proc = run_proc(
            [*base_c, "download", "-s", session_name, "/content/bench_output.json", str(local_bench_json)],
            check=False,
        )
        if dl_proc.returncode == 0 and local_bench_json.is_file():
            bench_out = json.loads(local_bench_json.read_text(encoding="utf-8"))
        else:
            err_tail = (exec_proc.stderr + b"\n" + exec_proc.stdout).decode("utf-8", errors="replace")[-4000:]
            bench_out = {
                "ok": False,
                "error": f"Remote worker did not produce /content/bench_output.json (rc={exec_proc.returncode}): {err_tail}",
                "hardware": {"gpu_name": allocated_tier, "gpu_available": allocated_tier != "CPU"},
                "execution": {"exit_code": exec_proc.returncode, "timed_out": False, "duration_sec": 0},
                "metrics": {},
                "has_artifacts_tar": False,
            }

        if bench_out.get("has_artifacts_tar"):
            local_art_tar = tmp_dir / "bench_artifacts.tar.gz"
            n_parts = int(bench_out.get("artifacts_tar_parts") or 0)
            if download_artifacts_resilient(base_c, session_name, "/content/bench_artifacts.tar.gz", local_art_tar, n_parts):
                art_dest = pathlib.Path(args.out_artifacts_dir).resolve()
                art_dest.mkdir(parents=True, exist_ok=True)
                with tarfile.open(local_art_tar, "r:gz") as tf:
                    tf.extractall(path=art_dest)
                print(f"[artifacts] Extracted GPU artifacts to {art_dest}", flush=True)
    except Exception as infra_exc:
        print(f"[error] Infrastructure/transport failure: {infra_exc}", file=sys.stderr, flush=True)
        bench_out = {
            "ok": False,
            "error": f"Colab orchestration failure: {infra_exc}",
            "hardware": {"gpu_name": allocated_tier, "gpu_available": allocated_tier not in ("NONE", "CPU")},
            "execution": {"exit_code": 1, "timed_out": False, "duration_sec": 0},
            "metrics": {},
            "has_artifacts_tar": False,
        }
    finally:
        if allocated_tier != "NONE":
            print(f"[teardown] Stopping Colab runtime session '{session_name}' ...", flush=True)
            stop_p = run_proc([*colab_base_cmd(colab_bin, args.colab_auth), "stop", "-s", session_name], check=False)
            if stop_p.returncode != 0:
                time.sleep(2.0)
                run_proc([*colab_base_cmd(colab_bin, args.colab_auth), "stop", "-s", session_name], check=False)
            sess_p = run_proc([*colab_base_cmd(colab_bin, args.colab_auth), "sessions"], check=False)
            sess_txt = sess_p.stdout.decode("utf-8", errors="replace")
            if session_name in sess_txt:
                print(f"[WARN] Session '{session_name}' still appears in `colab sessions`! Check manually!", file=sys.stderr)
            else:
                print(f"[teardown] Verified session '{session_name}' is terminated.", flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.environ.get('GITHUB_ACTIONS') == 'true':
            cfg_d = pathlib.Path.home() / '.config' / 'colab-cli'
            for p_log in [cfg_d / 'colab.log', *(cfg_d / 'history').glob('*.jsonl')]:
                p_log.unlink(missing_ok=True)

    cu_after, _ = query_cu_balance(colab_bin, args.colab_auth)
    cu_spent = round(max(0.0, cu_before - cu_after), 4) if (cu_before is not None and cu_after is not None) else None

    verdict, blocking_issues, next_action = evaluate_verdict(
        bench_out=bench_out,
        iteration=args.iteration,
        max_iterations=args.max_iterations,
    )

    now_utc = dt.datetime.now(dt.timezone.utc)
    ts_slug = now_utc.strftime("%Y%m%d_%H%M%S")
    repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.repo.split("/")[-1])
    report_filename = f"report_{ts_slug}_{repo_slug}_pr{args.pr_number}_iter{args.iteration}.handoff.json"

    handoff_report: Dict[str, Any] = {
        "schema_version": "1.0",
        "report_id": report_filename[:-5],
        "created_at": now_utc.isoformat(),
        "producer": "colab-gpu-bench",
        "repo": args.repo,
        "pr_number": args.pr_number,
        "head_branch": head_branch,
        "commit_sha": commit_sha,
        "iteration": args.iteration,
        "max_iterations": args.max_iterations,
        "verdict": verdict,
        "requested_gpu_cascade": gpu_cascade,
        "requested_tier_allocated": allocated_tier,
        "hardware": bench_out.get("hardware") or {},
        "compute_units": {
            "before": cu_before,
            "after": cu_after,
            "spent_estimate": cu_spent,
        },
        "execution": bench_out.get("execution") or {},
        "metrics": bench_out.get("metrics") or {},
        "blocking_issues": blocking_issues,
        "next_recommended_action": next_action,
    }

    out_report_path = pathlib.Path(args.out_report).resolve()
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = (json.dumps(handoff_report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out_report_path.write_bytes(report_bytes)
    print(f"[report] Wrote {out_report_path} (verdict={verdict})", flush=True)

    drive_view_url = ""
    if not args.no_drive_upload:
        report_token = os.environ.get("COLAB_BENCH_REPORT_TOKEN", "").strip()
        sink_url = args.sink_url.strip()
        gdrive_token = os.environ.get("GDRIVE_ACCESS_TOKEN", "").strip()

        art_tuple = bundle_returned_artifacts(pathlib.Path(args.out_artifacts_dir).resolve())
        if art_tuple is not None:
            print(f"[artifacts] Prepared {art_tuple[0]} ({len(art_tuple[1])} bytes) for Google Drive return.", flush=True)

        if report_token and sink_url:
            print("[drive] Uploading handoff report (+ artifacts) to colab-gpu-bench via standalone GAS sink ...", flush=True)
            sink_res = upload_report_via_colab_sink(
                sink_url=sink_url,
                report_token=report_token,
                report_filename=report_filename,
                report_obj=handoff_report,
                artifact_tuple=art_tuple,
            )
            if not sink_res.get("ok"):
                raise RuntimeError(f"colab-gpu-bench-sink upload failed: {sink_res}")
            drive_view_url = str(sink_res.get("report_url") or "")
            if sink_res.get("artifact"):
                handoff_report["drive_artifact"] = sink_res["artifact"]
                out_report_path.write_bytes((json.dumps(handoff_report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
                print(f"[drive] Uploaded trained artifact to colab-gpu-bench/artifacts: {sink_res['artifact'].get('view_url')}", flush=True)
            print(f"[drive] Uploaded report via standalone sink: {drive_view_url or report_filename}", flush=True)
        elif gdrive_token:
            print("[drive] Uploading handoff report via Google Drive v3 API ...", flush=True)
            if art_tuple is not None:
                art_name, art_bytes, art_mime = art_tuple
                full_sha = hashlib.sha256(art_bytes).hexdigest()
                if len(art_bytes) <= MAX_MCP_DRIVE_PART_BYTES:
                    art_drv = upload_file_via_gdrive_api(
                        access_token=gdrive_token,
                        folder_id=args.artifacts_folder_id,
                        filename=f"artifact_{ts_slug}_{repo_slug}_pr{args.pr_number}_iter{args.iteration}_{art_name}",
                        raw_bytes=art_bytes,
                        mime_type=art_mime,
                    )
                    handoff_report["drive_artifact"] = {
                        "is_chunked": False,
                        "file_id": art_drv.get("id", ""),
                        "file_name": art_drv.get("name", art_name),
                        "view_url": art_drv.get("webViewLink", ""),
                        "size_bytes": len(art_bytes),
                        "sha256": full_sha,
                    }
                else:
                    n_parts = (len(art_bytes) + MAX_MCP_DRIVE_PART_BYTES - 1) // MAX_MCP_DRIVE_PART_BYTES
                    parts_meta = []
                    for idx in range(n_parts):
                        chunk = art_bytes[idx * MAX_MCP_DRIVE_PART_BYTES : (idx + 1) * MAX_MCP_DRIVE_PART_BYTES]
                        c_sha = hashlib.sha256(chunk).hexdigest()
                        p_drv = upload_file_via_gdrive_api(
                            access_token=gdrive_token,
                            folder_id=args.artifacts_folder_id,
                            filename=f"artifact_{ts_slug}_{repo_slug}_pr{args.pr_number}_iter{args.iteration}_{art_name}.part{idx:04d}",
                            raw_bytes=chunk,
                            mime_type="application/octet-stream",
                        )
                        parts_meta.append({
                            "part_index": idx,
                            "file_id": p_drv.get("id", ""),
                            "file_name": p_drv.get("name", f"{art_name}.part{idx:04d}"),
                            "view_url": p_drv.get("webViewLink", ""),
                            "size_bytes": len(chunk),
                            "sha256": c_sha,
                        })
                    handoff_report["drive_artifact"] = {
                        "is_chunked": True,
                        "file_id": "",
                        "file_name": art_name,
                        "view_url": parts_meta[0]["view_url"] if parts_meta else "",
                        "size_bytes": len(art_bytes),
                        "total_bytes": len(art_bytes),
                        "sha256": full_sha,
                        "num_parts": n_parts,
                        "max_part_bytes": MAX_MCP_DRIVE_PART_BYTES,
                        "parts": parts_meta,
                    }
                report_bytes = (json.dumps(handoff_report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                out_report_path.write_bytes(report_bytes)
            drv_res = upload_file_via_gdrive_api(
                access_token=gdrive_token,
                folder_id=args.reports_folder_id,
                filename=report_filename,
                raw_bytes=report_bytes,
            )
            drive_view_url = str(drv_res.get("webViewLink") or "")
            print(f"[drive] Uploaded report via Drive API: {drive_view_url}", flush=True)
        else:
            print(
                "[drive] Skipped Drive upload (set COLAB_BENCH_SINK_URL + COLAB_BENCH_REPORT_TOKEN, or GDRIVE_ACCESS_TOKEN).",
                flush=True,
            )

    if args.comment_pr and args.pr_number > 0:
        gh_bin = shutil.which("gh")
        if gh_bin:
            comment_md = format_pr_markdown_comment(handoff_report, drive_view_url)
            run_proc(
                [gh_bin, "pr", "comment", str(args.pr_number), "-R", args.repo, "--body", comment_md],
                check=False,
            )
            print(f"[gh] Posted GPU benchmark summary comment to {args.repo}#{args.pr_number}", flush=True)

    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
