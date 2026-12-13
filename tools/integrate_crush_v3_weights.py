#!/usr/bin/env python3
"""Verify SHA-256 and integrate trained Phase 2 (Crush-v3) weights across all 3 OCR profiles.

Default expected SHA-256 corresponds to PR #30 Iteration 2/3 (`0be746a`, NVIDIA L4):
  artifact_20261213_135721_audit-evidence-light-models_pr30_iter1_clean_crush_v3_models.tar.gz
  sha256: fe41431bddbca3d9a1103095c4d6b29a976547a690d1cb068ca787a6e9d5b326

Usage:
  python3 tools/integrate_crush_v3_weights.py /path/to/artifact_..._clean_crush_v3_models.tar.gz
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
import tempfile

ITER2_SHA256 = "fe41431bddbca3d9a1103095c4d6b29a976547a690d1cb068ca787a6e9d5b326"
MODEL_SUBDIRS = ("g4_clean_qat_int8", "g3f_clean_lite_p70", "g3f_clean_lite_p70_int8")
REQUIRED_FILES = ("line_body.onnx", "line_head.npz", "chars.txt")
SIZE_CAPS_MB = {
    "g4_clean_qat_int8": 3.50,
    "g3f_clean_lite_p70": 2.30,
    "g3f_clean_lite_p70_int8": 0.90,
}

ROOT = pathlib.Path(__file__).resolve().parent.parent
OCR_DIR = ROOT / "ocr"
MODELS_DIR = OCR_DIR / "models"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_tar(tar_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink entry in archive: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if dest_resolved not in (target, *target.parents):
                raise ValueError(f"Unsafe path traversal in archive: {member.name}")
        tf.extractall(path=dest_resolved)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify and install Crush-v3 trained OCR model weights.")
    ap.add_argument("tar_path", help="Path to downloaded *clean_crush_v3_models.tar.gz")
    ap.add_argument(
        "--expected-sha256",
        default=ITER2_SHA256,
        help=f"Expected SHA-256 hex digest (default: Iteration 2/3 {ITER2_SHA256[:12]}...; pass 'skip' to disable)",
    )
    ap.add_argument("--skip-norule-check", action="store_true", help="Skip running ocr/chk_norule.py after install")
    args = ap.parse_args()

    tar_p = pathlib.Path(args.tar_path).expanduser().resolve()
    if not tar_p.is_file():
        print(f"[ERROR] Archive not found: {tar_p}", file=sys.stderr)
        return 1

    actual_sha = sha256_file(tar_p)
    exp_sha = args.expected_sha256.strip().lower()
    print(f"[1/4] Archive: {tar_p.name} ({tar_p.stat().st_size:,} bytes)")
    print(f"      SHA-256: {actual_sha}")
    if exp_sha and exp_sha != "skip":
        if actual_sha != exp_sha:
            print(f"[ERROR] SHA-256 mismatch! Expected {exp_sha}, got {actual_sha}", file=sys.stderr)
            return 2
        print("      SHA-256 verified OK against Iteration 2/3 L4 artifact.")

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="crush_v3_unpack_"))
    try:
        print("[2/4] Extracting and validating 3 model directories & 3,459-char clean_v3 vocabulary ...")
        safe_extract_tar(tar_p, tmp_dir)

        ref_chars = None
        for sub in MODEL_SUBDIRS:
            sdir = tmp_dir / sub
            for req in REQUIRED_FILES:
                fp = sdir / req
                if not fp.is_file():
                    raise RuntimeError(f"Missing required file in archive: {sub}/{req}")
            chars_txt = (sdir / "chars.txt").read_text(encoding="utf-8").rstrip("\n")
            if len(chars_txt) != 3459:
                raise RuntimeError(f"{sub}/chars.txt has {len(chars_txt)} chars (expected 3459 clean_v3)")
            if ref_chars is None:
                ref_chars = chars_txt
            elif chars_txt != ref_chars:
                raise RuntimeError(f"Vocabulary mismatch between {MODEL_SUBDIRS[0]} and {sub}")

            body_mb = (sdir / "line_body.onnx").stat().st_size / (1024 * 1024)
            cap_mb = SIZE_CAPS_MB[sub]
            if body_mb > cap_mb:
                raise RuntimeError(f"{sub}/line_body.onnx ({body_mb:.3f} MB) exceeds {cap_mb:.2f} MB cap")
            print(f"      - {sub:24s}: line_body.onnx = {body_mb:.3f} MB (cap {cap_mb:.2f} MB), vocab = 3459 OK")

        summary_p = tmp_dir / "crush_v3_train_summary.json"
        if summary_p.is_file():
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            print(f"      Train summary: {json.dumps(summary, ensure_ascii=False)}")

        print(f"[3/4] Installing verified weights into {MODELS_DIR} ...")
        for sub in MODEL_SUBDIRS:
            dst_sub = MODELS_DIR / sub
            dst_sub.mkdir(parents=True, exist_ok=True)
            for req in REQUIRED_FILES:
                shutil.copy2(tmp_dir / sub / req, dst_sub / req)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not args.skip_norule_check:
        print("[4/4] Running Rule-Zero governance verification (ocr/chk_norule.py) ...")
        env = dict(os.environ)
        env.setdefault("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc")
        subprocess.run([sys.executable, "chk_norule.py"], cwd=str(OCR_DIR), env=env, check=True)

    print("\n[DONE] All 3 Crush-v3 OCR profiles updated and verified.")
    print("Next: `git status` -> `git add ocr/models/g4_clean_qat_int8 ocr/models/g3f_clean_lite_p70 ocr/models/g3f_clean_lite_p70_int8`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
