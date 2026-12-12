#!/usr/bin/env python3
"""Remote benchmark harness v1.3 executed inside an ephemeral Google Colab GPU VM via `colab exec -f`.

Zero secrets ever enter this VM:
  - Supports fast 10-Gbps public GitHub checkout (`remote_git_clone: true` at exact `commit_sha`)
    OR reassembling multi-part chunked `/content/repo_pr.tar.gz.part*` archives (zero proxy write timeouts)
  - Captures GPU (`nvidia-smi` / CUDA), CPU, and RAM hardware telemetry
  - Installs declared requirements (`pip` / `uv`)
  - Runs the benchmark command while emitting a periodic stdout heartbeat
  - Collects user-emitted structured JSON metrics from `$COLAB_BENCH_METRICS_JSON` (default `/content/metrics.json`)
  - Splits `/content/bench_artifacts.tar.gz` into 4 MB chunks (`bench_artifacts.tar.gz.part*`) for timeout-proof download

License: MIT
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Dict, List

CONTENT_ROOT = pathlib.Path(os.environ.get("COLAB_BENCH_CONTENT_ROOT", "/content"))
JOB_SPEC_PATH = CONTENT_ROOT / "bench_job_spec.json"
REPO_TAR_PATH = CONTENT_ROOT / "repo_pr.tar.gz"
WORKSPACE_DIR = CONTENT_ROOT / "pr_workspace"
METRICS_JSON_PATH = CONTENT_ROOT / "metrics.json"
ARTIFACTS_TAR_PATH = CONTENT_ROOT / "bench_artifacts.tar.gz"
OUTPUT_JSON_PATH = CONTENT_ROOT / "bench_output.json"
ARTIFACT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB chunks prevent proxy download timeouts


def probe_hardware() -> Dict[str, Any]:
    hw: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "gpu_available": False,
        "gpu_name": "CPU",
        "gpu_vram_mb": 0,
        "driver_version": "",
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                hw["gpu_available"] = True
                hw["gpu_name"] = parts[0]
                try:
                    hw["gpu_vram_mb"] = int(float(parts[1]))
                except ValueError:
                    hw["gpu_vram_mb"] = 0
                hw["driver_version"] = parts[2]
    return hw


def reassemble_chunks_if_needed(target_path: pathlib.Path) -> bool:
    if target_path.is_file():
        return True
    parts = sorted(target_path.parent.glob(f"{target_path.name}.part*"))
    if not parts:
        return False
    with open(target_path, "wb") as out_f:
        for p in parts:
            out_f.write(p.read_bytes())
            p.unlink(missing_ok=True)
    print(f"[colab-worker] Reassembled {len(parts)} chunks -> {target_path} ({target_path.stat().st_size} bytes)", flush=True)
    return True


def checkout_public_git_commit(repo: str, commit_sha: str, head_branch: str, dest_dir: pathlib.Path) -> None:
    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo):
        raise RuntimeError(f"Invalid repo slug for git clone: {repo!r}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    url = f"https://github.com/{repo}.git"
    print(f"[colab-worker] Cloning public repository {url} (ref={commit_sha or head_branch}) ...", flush=True)
    if head_branch and head_branch != "detached":
        r = subprocess.run(["git", "clone", "--depth=1", "-b", head_branch, url, str(dest_dir)], capture_output=True, text=True)
        if r.returncode != 0:
            subprocess.run(["git", "clone", "--depth=1", url, str(dest_dir)], check=True)
    else:
        subprocess.run(["git", "clone", "--depth=1", url, str(dest_dir)], check=True)

    if commit_sha and re.match(r"^[0-9a-fA-F]{7,40}$", commit_sha):
        cur = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(dest_dir), capture_output=True, text=True).stdout.strip()
        if not cur.lower().startswith(commit_sha.lower()):
            subprocess.run(["git", "fetch", "--depth=1", "origin", commit_sha], cwd=str(dest_dir), check=True)
        subprocess.run(["git", "checkout", "--detach", commit_sha], cwd=str(dest_dir), check=True)
    verified = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(dest_dir), capture_output=True, text=True, check=True).stdout.strip()
    print(f"[colab-worker] Checked out HEAD={verified}", flush=True)


def safe_extract_tar(tar_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                continue
            target = (dest_dir / member.name).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise RuntimeError(f"Unsafe tar path blocked: {member.name!r}")
            tf.extract(member, path=dest_dir)


def split_file_into_chunks(src_path: pathlib.Path, chunk_bytes: int = ARTIFACT_CHUNK_BYTES) -> int:
    raw = src_path.read_bytes()
    n_parts = max(1, (len(raw) + chunk_bytes - 1) // chunk_bytes)
    for idx in range(n_parts):
        part_p = src_path.parent / f"{src_path.name}.part{idx:04d}"
        part_p.write_bytes(raw[idx * chunk_bytes : (idx + 1) * chunk_bytes])
    return n_parts


def run_with_heartbeat(cmd: str, cwd: pathlib.Path, env: Dict[str, str], timeout_sec: int) -> Dict[str, Any]:
    stop_evt = threading.Event()
    t0 = time.monotonic()

    def _heartbeat() -> None:
        while not stop_evt.wait(15.0):
            elapsed = int(time.monotonic() - t0)
            print(f"[colab-worker] heartbeat: benchmark running ({elapsed}s elapsed) ...", flush=True)

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        duration = round(time.monotonic() - t0, 3)
        return {
            "exit_code": proc.returncode,
            "timed_out": False,
            "duration_sec": duration,
            "stdout_tail": proc.stdout[-12000:],
            "stderr_tail": proc.stderr[-12000:],
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - t0, 3)
        out_s = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "exit_code": 124,
            "timed_out": True,
            "duration_sec": duration,
            "stdout_tail": out_s[-12000:],
            "stderr_tail": err_s[-12000:],
        }
    finally:
        stop_evt.set()
        hb_thread.join(timeout=1.0)


def main() -> int:
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    hw = probe_hardware()
    print(f"[colab-worker] Hardware: {hw['gpu_name']} (VRAM={hw['gpu_vram_mb']} MB, CPUs={hw['cpu_count']})", flush=True)

    if not JOB_SPEC_PATH.is_file():
        raise SystemExit(f"Missing job spec at {JOB_SPEC_PATH}")

    spec = json.loads(JOB_SPEC_PATH.read_text(encoding="utf-8"))
    if spec.get("remote_git_clone"):
        checkout_public_git_commit(
            repo=str(spec.get("repo") or ""),
            commit_sha=str(spec.get("commit_sha") or ""),
            head_branch=str(spec.get("head_branch") or ""),
            dest_dir=WORKSPACE_DIR,
        )
    else:
        if not reassemble_chunks_if_needed(REPO_TAR_PATH):
            raise SystemExit(f"Missing repository archive at {REPO_TAR_PATH}")
        safe_extract_tar(REPO_TAR_PATH, WORKSPACE_DIR)

    repo_manifest_path = WORKSPACE_DIR / ".colab_bench.json"
    repo_manifest: Dict[str, Any] = {}
    if repo_manifest_path.is_file():
        repo_manifest = json.loads(repo_manifest_path.read_text(encoding="utf-8"))

    pip_packages: List[str] = list(spec.get("pip_packages") or repo_manifest.get("pip_packages") or [])
    requirements_file: str = str(spec.get("requirements_file") or repo_manifest.get("requirements_file") or "").strip()
    bench_cmd: str = str(spec.get("bench_cmd") or repo_manifest.get("bench_cmd") or "").strip()
    timeout_sec: int = int(spec.get("timeout_sec") or repo_manifest.get("timeout_sec") or 1800)
    artifact_globs: List[str] = list(spec.get("artifact_paths") or repo_manifest.get("artifact_paths") or [])
    require_gpu: bool = bool(spec.get("require_gpu", repo_manifest.get("require_gpu", False)))

    if not bench_cmd:
        raise SystemExit("No benchmark command specified (pass --bench-cmd or add .colab_bench.json in repo root).")

    if require_gpu and not hw["gpu_available"]:
        result = {
            "ok": False,
            "error": "GPU was required by job spec, but no NVIDIA GPU is attached to this runtime.",
            "started_at": started_at,
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "hardware": hw,
            "execution": None,
            "metrics": {},
            "has_artifacts_tar": False,
            "artifacts_tar_parts": 0,
        }
        OUTPUT_JSON_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 1

    def _install_pip_args(pip_args: List[str]) -> None:
        uv_bin = shutil.which("uv")
        if uv_bin:
            r = subprocess.run([uv_bin, "pip", "install", "--python", sys.executable, *pip_args])
            if r.returncode == 0:
                return
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pip_args], check=True)

    if requirements_file:
        req_target = (WORKSPACE_DIR / requirements_file).resolve()
        if WORKSPACE_DIR.resolve() not in req_target.parents:
            raise SystemExit(f"Unsafe requirements_file path: {requirements_file!r}")
        print(f"[colab-worker] Installing requirements from {requirements_file} ...", flush=True)
        _install_pip_args(["-r", str(req_target)])

    if pip_packages:
        print(f"[colab-worker] Installing packages: {pip_packages} ...", flush=True)
        _install_pip_args(list(pip_packages))

    if METRICS_JSON_PATH.exists():
        METRICS_JSON_PATH.unlink()

    env = dict(os.environ)
    env["COLAB_BENCH_METRICS_JSON"] = str(METRICS_JSON_PATH)
    env["COLAB_BENCH_WORKSPACE"] = str(WORKSPACE_DIR)
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[colab-worker] Running benchmark: {bench_cmd}", flush=True)
    exec_res = run_with_heartbeat(bench_cmd, cwd=WORKSPACE_DIR, env=env, timeout_sec=timeout_sec)

    metrics: Dict[str, Any] = {}
    if METRICS_JSON_PATH.is_file():
        try:
            metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            metrics = {"_metrics_parse_error": str(exc)}

    has_artifacts = False
    art_parts = 0
    if artifact_globs:
        collected: List[pathlib.Path] = []
        ws_resolved = WORKSPACE_DIR.resolve()
        for pat in artifact_globs:
            for matched in WORKSPACE_DIR.glob(pat):
                m_res = matched.resolve()
                if m_res.is_file() and ws_resolved in m_res.parents:
                    collected.append(m_res)
        if collected:
            with tarfile.open(ARTIFACTS_TAR_PATH, "w:gz") as tf:
                for fpath in collected:
                    tf.add(fpath, arcname=fpath.relative_to(ws_resolved).as_posix())
            has_artifacts = True
            art_parts = split_file_into_chunks(ARTIFACTS_TAR_PATH, ARTIFACT_CHUNK_BYTES)
            print(
                f"[colab-worker] Packaged {len(collected)} artifact(s) ({ARTIFACTS_TAR_PATH.stat().st_size} bytes, {art_parts} chunks)",
                flush=True,
            )

    ok = exec_res["exit_code"] == 0 and not exec_res["timed_out"]
    output = {
        "ok": ok,
        "started_at": started_at,
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bench_cmd": bench_cmd,
        "hardware": hw,
        "execution": exec_res,
        "metrics": metrics,
        "has_artifacts_tar": has_artifacts,
        "artifacts_tar_parts": art_parts,
    }
    OUTPUT_JSON_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[colab-worker] Finished (ok={ok}, duration={exec_res['duration_sec']}s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
