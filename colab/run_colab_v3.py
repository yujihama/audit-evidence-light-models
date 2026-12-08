"""Turnkey Colab GPU + Local Smoke Training Orchestrator v3 (100% Commercial-Clean).

Trains & exports the next-generation accuracy improvements:
  [0/6] Ensure 38 SIL OFL-1.1 / Apache-2.0 fonts
  [1/6] Reuse or build permissive prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc)
  [2/6] Train Strategy ② main model: g4_clean (LineNetCleanV2 + clean_v2 charset + confusion synth)
  [3/6] Distill g4_clean -> g4_clean_lite_p70 (channel-pruned p70 student)
  [4/6] Train Strategy ③ specialist: code_clean (ASCII/number/symbol/code reader)
  [5/6] Train Strategy C contextual rescorer: rescore_clean (INT8 quantized 4-layer char Transformer ONNX)
  [6/6] End-to-end CPU inference check & package clean_models_v3.tar.gz

Usage:
  python colab/run_colab_v3.py /content/clean_work [--out-tar /content/clean_models_v3.tar.gz] [--smoke]
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OCR = os.path.join(ROOT, "ocr")


def _run(cmd, cwd=OCR, env=None):
    print(">>>", " ".join(cmd), flush=True)
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.run(cmd, cwd=cwd, env=e, check=True)


def _gpu_profile(smoke=False):
    if smoke:
        return dict(
            tier="smoke",
            g4_steps=40, distill_steps=40, code_steps=40, rescore_steps=40,
            workers=0, replay=1, bs_line=32, bs_distill=32, bs_code=32, bs_rescore=32,
        )
    import torch
    ncpu = os.cpu_count() or 2
    workers = min(8, max(2, ncpu - 1))
    replay = 3 if ncpu <= 2 else 2
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    low = name.lower()
    if "a100" in low or "l4" in low or "v100" in low or "rtx" in low or vram_gb >= 20.0:
        return dict(
            tier=f"fast ({name}, {vram_gb:.1f}GB, {ncpu}CPU)",
            g4_steps=60000, distill_steps=24000, code_steps=28000, rescore_steps=30000,
            workers=workers, replay=replay, bs_line=192, bs_distill=192, bs_code=192, bs_rescore=256,
        )
    return dict(
        tier=f"t4 ({name}, {vram_gb:.1f}GB, {ncpu}CPU)",
        g4_steps=48000, distill_steps=20000, code_steps=22000, rescore_steps=24000,
        workers=workers, replay=replay, bs_line=160, bs_distill=160, bs_code=160, bs_rescore=192,
    )


def _write_status(work, stage, extra=None):
    st = {"stage": stage, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        st.update(extra)
    with open(os.path.join(work, "status_v3.json"), "w", encoding="utf-8") as fp:
        json.dump(st, fp, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--teach-dir", default=None)
    ap.add_argument("--out-tar", default="/content/clean_models_v3.tar.gz")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--qat", action="store_true", help="Also train g4_clean_qat_int8 via commercial_qat.py")
    ap.add_argument("--det-lite", action="store_true", help="Also distill d4_clean_lite via commercial_det_lite.py")
    args = ap.parse_args()

    py = sys.executable
    work = os.path.abspath(args.work_dir)
    data_root = os.path.abspath(args.data_root or (r"C:\Users\nyham\evidence_gpu\data" if (args.smoke and os.path.isdir(r"C:\Users\nyham\evidence_gpu\data")) else os.path.join(work, "pools")))
    teach_dir = os.path.abspath(args.teach_dir or (r"C:\Users\nyham\evidence_gpu\ocr\teach" if (args.smoke and os.path.isdir(r"C:\Users\nyham\evidence_gpu\ocr\teach")) else os.path.join(work, "teach")))
    out_models = os.path.join(work, "models_clean_v3")
    font_dir = os.environ.get("FONT_DIR", os.path.join(ROOT, "data", "fonts_free"))
    os.makedirs(work, exist_ok=True)
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(teach_dir, exist_ok=True)
    os.makedirs(out_models, exist_ok=True)

    env = {
        "FONT_DIR": font_dir,
        "EXCLUDE_POOLS": "u_ir,u_rvl,u_jdoc",
        "AFFINITY": "0",
    }

    cfg = _gpu_profile(smoke=args.smoke)
    print(f"=== run_colab_v3 config: {json.dumps(cfg)} ===", flush=True)
    t_all = time.time()

    _write_status(work, "0_fonts", {"cfg": cfg})
    if not (os.path.isdir(font_dir) and len([f for f in os.listdir(font_dir) if f.lower().endswith((".ttf", ".otf"))]) >= 30):
        _run([py, os.path.join(OCR, "free_fonts.py"), "get", font_dir], cwd=ROOT, env=env)
    _run([py, os.path.join(OCR, "free_fonts.py"), "check", font_dir], cwd=ROOT, env=env)

    _write_status(work, "1_prep")
    prep_pkl = os.path.join(work, "prep_clean.pkl")
    if not os.path.exists(prep_pkl):
        if args.smoke and not os.path.isdir(os.path.join(data_root, "u_cord")):
            import pickle
            with open(prep_pkl, "wb") as fp:
                pickle.dump({}, fp)
        else:
            if not args.smoke:
                _run([py, os.path.join(HERE, "fetch_permissive_pools.py"), data_root, teach_dir, "--label"], cwd=ROOT, env=env)
            _run([py, "commercial_prep.py", teach_dir, data_root, prep_pkl], env=env)
    else:
        print(f"Reusing existing prep_clean.pkl at {prep_pkl}", flush=True)

    have = lambda rel: os.path.exists(os.path.join(out_models, rel))

    _write_status(work, "2_g4_clean")
    print("=== [Stage 2/6] Train g4_clean (LineNetCleanV2 + clean_v2) ===", flush=True)
    if not have("g4_clean/line_body.onnx"):
        _run([
            py, "commercial_line.py", "train-g4", data_root, prep_pkl, os.path.join(out_models, "g4_clean"),
            "--steps", str(cfg["g4_steps"]), "--batch", str(cfg["bs_line"]),
            "--workers", str(cfg["workers"]), "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "3_distill_g4")
    print("=== [Stage 3/6] Distill g4_clean -> g4_clean_lite_p70 ===", flush=True)
    if not have("g4_clean_lite_p70/line_body.onnx"):
        _run([
            py, "commercial_distill.py", data_root, prep_pkl, out_models,
            "--g3f-teacher", os.path.join(out_models, "g4_clean"),
            "--g1-teacher", "none",
            "--out-prefix", "g4",
            "--ratios", "p70",
            "--steps", str(cfg["distill_steps"]),
            "--batch", str(cfg["bs_distill"]),
            "--workers", str(min(4, cfg["workers"])),
            "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "4_code_clean")
    print("=== [Stage 4/6] Train code_clean (ASCII/Number/Code Specialist) ===", flush=True)
    if not have("code_clean/line_body.onnx"):
        _run([
            py, "commercial_code.py", data_root, prep_pkl, os.path.join(out_models, "code_clean"),
            "--steps", str(cfg["code_steps"]), "--batch", str(cfg["bs_code"]),
            "--workers", str(min(6, cfg["workers"])), "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "5_rescore_clean")
    print("=== [Stage 5/6] Train & Quantize rescore_clean (INT8 Char Transformer) ===", flush=True)
    if not have("rescore_clean/rescore.onnx"):
        _run([
            py, "commercial_rescore.py", os.path.join(out_models, "rescore_clean"),
            "--chars-from", os.path.join(out_models, "g4_clean", "chars.txt"),
            "--steps", str(cfg["rescore_steps"]), "--batch", str(cfg["bs_rescore"]),
        ], env=env)

    if args.qat and not have("g4_clean_qat_int8/line_body.onnx"):
        print("=== [Optional Stage] Train g4_clean_qat_int8 (QAT-INT8) ===", flush=True)
        qat_steps = 40 if args.smoke else 5000
        _run([
            py, "commercial_qat.py", data_root, prep_pkl, os.path.join(out_models, "g4_clean_qat_int8"),
            "--teacher", os.path.join(out_models, "g4_clean"),
            "--steps", str(qat_steps), "--batch", "64", "--workers", str(min(4, cfg["workers"])),
        ], env=env)

    if args.det_lite and os.path.exists(os.path.join(OCR, "models", "d4_clean", "det.onnx")) and not have("d4_clean_lite/det.onnx"):
        print("=== [Optional Stage] Distill d4_clean_lite ===", flush=True)
        d_steps = 40 if args.smoke else 10000
        a_steps = 20 if args.smoke else 2500
        _run([
            py, "commercial_det_lite.py", data_root, prep_pkl, os.path.join(out_models, "d4_clean_lite"),
            "--teacher", os.path.join(OCR, "models", "d4_clean", "det.onnx"),
            "--steps", str(d_steps), "--anchor-steps", str(a_steps), "--batch", "16", "--workers", str(min(4, cfg["workers"])),
        ], env=env)

    _write_status(work, "6_verify_pack")
    print("=== [Stage 6/6] Verify E2E Inference & Package ===", flush=True)
    _run([py, "-c", (
        "import sys; sys.path.insert(0, '.'); import numpy as np, cv2; "
        "import commercial_synth as CS; CS.verify_clean_lineage(); "
        "from ocr_pipe import LineReader; from checks import CodeSpecialist, CTCRescorer; "
        f"r = LineReader(r'{out_models}/g4_clean/line_body.onnx', 2); "
        f"rl = LineReader(r'{out_models}/g4_clean_lite_p70/line_body.onnx', 2); "
        f"cs = CodeSpecialist(r'{out_models}/code_clean/line_body.onnx', 2); "
        f"rs = CTCRescorer(r'{out_models}/rescore_clean/rescore.onnx', r'{out_models}/rescore_clean/chars.txt', r.chars, 2); "
        "im = np.full((32, 160), 255, np.uint8); cv2.putText(im, 'TEST-01', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2); "
        "t, cf, raw, tk = r.run([im], return_topk=4); rl.run([im]); cs([im]); rs.rescore_lines(t, tk); "
        "print('SMOKE_E2E_OK:', t, cf)"
    )], env=env)

    with tarfile.open(args.out_tar, "w:gz") as tf:
        for fn in ("g4_clean", "g4_clean_lite_p70", "code_clean", "rescore_clean"):
            p = os.path.join(out_models, fn)
            if os.path.isdir(p):
                for root_d, _, files in os.walk(p):
                    for f in sorted(files):
                        if f.endswith((".onnx", ".npz", ".txt")):
                            full = os.path.join(root_d, f)
                            arc = os.path.relpath(full, out_models)
                            tf.add(full, arcname=arc)

    sz = os.path.getsize(args.out_tar) / (1024 * 1024)
    _write_status(work, "DONE", {"tar": args.out_tar, "mb": round(sz, 2), "sec": round(time.time() - t_all, 1)})
    print(f"ALL_V3_DONE tar={args.out_tar} ({sz:.2f} MB) elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
