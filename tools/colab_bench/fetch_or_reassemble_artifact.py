#!/usr/bin/env python3
"""Reassemble MCP-downloaded <=7.5MB artifact parts OR stream >10MB artifacts via GAS Sink v2.1 `fetch_chunk`.

Solves the 10 MB MCP Drive download limit end-to-end:
  Mode 1 (`reassemble`):
    Given `handoff_report.json` (with `drive_artifact.is_chunked == true` from `colab_pr_bench.py` v1.4+)
    and a directory containing the downloaded part files (`part_0000.bin`, `part_0001.bin`, ...),
    verifies every part's SHA-256 + byte length, concatenates them, and verifies the full archive SHA-256.

  Mode 2 (`stream`):
    Given `--file-id <DRIVE_ARTIFACT_ID>` and `--config downloads/colab_sink_config.json` (GAS Sink v2.1+),
    fetches the file in <=7.0MB base64 chunks over HTTPS (`curl -4 --data-binary @-` via stdin so
    `report_token` never appears in CLI args or logs), verifies per-chunk & full SHA-256, and writes `--out`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Dict, List

DEFAULT_SINK_URL = (
    "https://script.google.com/macros/s/"
    "AKfycby9jkBu1mlUprJ838TujOVPuWM3zNAXvOLJccwMvcQBFHmhNxIyqTFXZbd0Pr6Ik_ao/exec"
)
GOOGLE_AGENT_UA = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
DEFAULT_STREAM_CHUNK_BYTES = 7 * 1024 * 1024  # 7.0 MB raw (~9.33 MB base64 JSON, fast & safe)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cmd_reassemble(args: argparse.Namespace) -> int:
    rep = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
    da = rep.get("drive_artifact") or {}
    parts: List[Dict[str, object]] = sorted(
        list(da.get("parts") or []),
        key=lambda x: int(x.get("part_index", 0)),
    )
    if not parts:
        raise SystemExit("[error] report.drive_artifact.parts is empty or missing.")

    dl_dir = pathlib.Path(args.parts_dir)
    out_chunks: List[bytes] = []
    for idx, pm in enumerate(parts):
        candidates = [
            dl_dir / f"part_{idx:04d}.bin",
            dl_dir / str(pm.get("local_filename") or ""),
            dl_dir / str(pm.get("file_name") or ""),
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise SystemExit(
                f"[error] Missing downloaded file for part {idx} (expected {dl_dir / f'part_{idx:04d}.bin'} "
                f"from file_id={pm.get('file_id')})"
            )
        raw = found.read_bytes()
        exp_sz = int(pm.get("size_bytes") or 0)
        if exp_sz and len(raw) != exp_sz:
            raise SystemExit(f"[error] Size mismatch on part {idx}: expected {exp_sz}, got {len(raw)}")
        exp_sha = str(pm.get("sha256") or "").strip().lower()
        got_sha = sha256_bytes(raw)
        if exp_sha and got_sha != exp_sha:
            raise SystemExit(f"[error] SHA-256 mismatch on part {idx}: expected {exp_sha}, got {got_sha}")
        out_chunks.append(raw)
        print(f"[reassemble] Part {idx + 1}/{len(parts)} OK ({len(raw):,} bytes, sha256={got_sha[:12]}...)")

    full = b"".join(out_chunks)
    exp_total = int(da.get("total_bytes") or da.get("size_bytes") or 0)
    if exp_total and len(full) != exp_total:
        raise SystemExit(f"[error] Total size mismatch: expected {exp_total}, got {len(full)}")
    exp_full_sha = (args.expected_sha256 or str(da.get("sha256") or "")).strip().lower()
    got_full_sha = sha256_bytes(full)
    if exp_full_sha and got_full_sha != exp_full_sha:
        raise SystemExit(f"[error] Full SHA-256 mismatch: expected {exp_full_sha}, got {got_full_sha}")

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(full)
    print(f"[reassemble] Wrote verified {out_p} ({len(full):,} bytes, sha256={got_full_sha})")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    cfg_p = pathlib.Path(args.config)
    if not cfg_p.is_file():
        raise SystemExit(f"[error] Sink config not found at {cfg_p}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    token = str(cfg.get("report_token") or "").strip()
    if not token:
        raise SystemExit("[error] report_token is missing or empty in sink config")
    sink_url = args.sink_url.strip() or str(cfg.get("sink_webapp_url") or "").strip() or DEFAULT_SINK_URL

    out_chunks: List[bytes] = []
    offset = 0
    chunk_sz = int(args.chunk_bytes)
    part_no = 0

    while True:
        part_no += 1
        req_bytes = json.dumps(
            {
                "report_token": token,
                "action": "fetch_chunk",
                "file_id": args.file_id.strip(),
                "offset": offset,
                "length": chunk_sz,
            }
        ).encode("utf-8")
        proc = subprocess.run(
            [
                "curl",
                "-4",
                "-sS",
                "-L",
                "--max-time",
                "120",
                "-H",
                f"User-Agent: {GOOGLE_AGENT_UA}",
                "-H",
                "Content-Type: application/json; charset=utf-8",
                "-H",
                "Accept: application/json",
                "--data-binary",
                "@-",
                sink_url,
            ],
            input=req_bytes,
            capture_output=True,
            check=True,
        )
        res = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        if not res.get("ok"):
            raise SystemExit(f"[error] GAS Sink fetch_chunk failed at offset={offset}: {res.get('error') or res}")

        raw = base64.b64decode(str(res.get("chunk_b64") or ""))
        exp_csha = str(res.get("chunk_sha256") or "").strip().lower()
        got_csha = sha256_bytes(raw)
        if exp_csha and got_csha != exp_csha:
            raise SystemExit(f"[error] Chunk SHA-256 mismatch at offset={offset}: expected {exp_csha}, got {got_csha}")

        out_chunks.append(raw)
        offset += len(raw)
        total_b = int(res.get("total_bytes") or offset)
        print(f"[stream] Chunk {part_no}: +{len(raw):,} bytes ({offset:,}/{total_b:,} bytes)", flush=True)
        if res.get("eof") or offset >= total_b or len(raw) == 0:
            break

    full = b"".join(out_chunks)
    got_full_sha = sha256_bytes(full)
    exp_full = args.expected_sha256.strip().lower()
    if exp_full and got_full_sha != exp_full:
        raise SystemExit(f"[error] Full SHA-256 mismatch: expected {exp_full}, got {got_full_sha}")

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(full)
    print(f"[stream] Wrote verified {out_p} ({len(full):,} bytes, sha256={got_full_sha})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reassemble or stream >10MB Colab GPU trained artifacts.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_re = sub.add_parser("reassemble", help="Reassemble <=7.5MB part files downloaded via MCP Drive")
    p_re.add_argument("--report", required=True, help="Path to handoff_report.json")
    p_re.add_argument("--parts-dir", default="downloads", help="Directory containing part_0000.bin, part_0001.bin, ...")
    p_re.add_argument("--expected-sha256", default="", help="Optional override full SHA-256")
    p_re.add_argument("--out", required=True, help="Output reassembled file path")
    p_re.set_defaults(func=cmd_reassemble)

    p_st = sub.add_parser("stream", help="Stream >10MB file from colab-gpu-bench/artifacts via GAS Sink v2.1+")
    p_st.add_argument("--file-id", required=True, help="Google Drive file_id inside colab-gpu-bench/artifacts")
    p_st.add_argument("--config", default="downloads/colab_sink_config.json", help="Path to colab_sink_config.json")
    p_st.add_argument("--sink-url", default="", help="Optional override GAS Web App URL")
    p_st.add_argument("--chunk-bytes", type=int, default=DEFAULT_STREAM_CHUNK_BYTES)
    p_st.add_argument("--expected-sha256", default="", help="Expected full SHA-256")
    p_st.add_argument("--out", required=True, help="Output file path")
    p_st.set_defaults(func=cmd_stream)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
