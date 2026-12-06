"""Cross-platform (Windows & Linux) turnkey pipeline & smoke-test runner for colab/.

Mirrors colab/run_all.sh stage-by-stage so it can be run on Windows (RTX 5060 Ti 16GB)
or Linux/Colab without requiring bash.

Usage:
  python colab/smoke_test.py WORK_DIR [--data-root ...] [--teach-dir ...] [--smoke]
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OCR = os.path.join(ROOT, "ocr")


def run(cmd, cwd=OCR, env=None):
    print(">>>", " ".join(cmd), flush=True)
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.run(cmd, cwd=cwd, env=e, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--data-root", default=r"C:\Users\nyham\evidence_gpu\data")
    ap.add_argument("--teach-dir", default=r"C:\Users\nyham\evidence_gpu\ocr\teach")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    work = os.path.abspath(args.work_dir)
    out_models = os.path.join(work, "models_clean")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out_models, exist_ok=True)

    env = {
        "FONT_DIR": os.environ.get("FONT_DIR", os.path.join(ROOT, "data", "fonts_free")),
        "OTHER_FONT_DIR": os.environ.get("OTHER_FONT_DIR", os.path.join(ROOT, "data", "fonts_other")),
        "EXCLUDE_POOLS": "u_ir,u_rvl,u_jdoc",
    }

    prep_pkl = os.path.join(work, "prep_clean.pkl")
    if not os.path.exists(prep_pkl):
        run([py, "commercial_prep.py", args.teach_dir, args.data_root, prep_pkl], env=env)

    if args.smoke:
        det_steps, main_steps, sec_steps, hard_steps, chk_steps = 40, 40, 40, 40, 40
        ver_n, ver_ep, workers, bs_line, bs_det, bs_chk = 300, 2, 2, 32, 8, 32
        seal_args = ["--smoke"]
    else:
        det_steps, main_steps, sec_steps, hard_steps, chk_steps = 35000, 60000, 40000, 12000, 24000
        ver_n, ver_ep, workers, bs_line, bs_det, bs_chk = 120000, 8, 8, 160, 16, 192
        seal_args = []

    def need(rel):
        return not (args.resume and os.path.exists(os.path.join(out_models, rel)))

    if need("d4_clean/det.onnx"):
        run([py, "commercial_det.py", args.data_root, prep_pkl, os.path.join(out_models, "d4_clean"), "--steps", str(det_steps), "--batch", str(bs_det), "--workers", str(workers)], env=env)
    if need("g3f_clean/line_body.onnx"):
        run([py, "commercial_line.py", "train-main", args.data_root, prep_pkl, os.path.join(out_models, "g3f_clean"), "--steps", str(main_steps), "--batch", str(bs_line), "--workers", str(workers)], env=env)
    if need("g1_clean/line_body.onnx"):
        run([py, "commercial_line.py", "train-second", args.data_root, prep_pkl, os.path.join(out_models, "g1_clean"), "--steps", str(sec_steps), "--batch", str(bs_line), "--workers", str(workers)], env=env)
    if need("h1_clean/line_body.onnx"):
        run([py, "commercial_line.py", "train-hard", os.path.join(out_models, "g3f_clean", "line.pt"), args.data_root, prep_pkl, os.path.join(out_models, "h1_clean"), "--steps", str(hard_steps), "--batch", str(bs_line), "--workers", str(workers)], env=env)
    if need("c2_clean/check.onnx"):
        run([py, "commercial_check.py", args.data_root, prep_pkl, os.path.join(out_models, "c2_clean"), "--steps", str(chk_steps), "--batch", str(bs_chk), "--workers", str(workers)], env=env)
    if need("s3_clean/s3.onnx"):
        run([py, "commercial_seal.py", "pipeline", args.data_root, os.path.join(work, "seal_work"), os.path.join(out_models, "s3_clean"), *seal_args], env=env)
    if not (args.resume and os.path.exists(os.path.join(work, "ver_clean.0.pkl"))):
        run([py, "commercial_ver.py", "build", os.path.join(out_models, "g3f_clean", "line_body.onnx"), os.path.join(out_models, "g1_clean", "line_body.onnx"), prep_pkl, args.data_root, os.path.join(work, "ver_clean"), str(ver_n), "--workers", str(workers)], env=env)
    if need("v4_clean/ver.onnx"):
        run([py, "commercial_ver.py", "train", os.path.join(work, "ver_clean"), os.path.join(out_models, "g3f_clean", "line_body.onnx"), os.path.join(out_models, "g1_clean", "line_body.onnx"), os.path.join(out_models, "v4_clean"), "--epochs", str(ver_ep)], env=env)
    run([py, "chk_norule.py"], env=env)

    # Smoke end-to-end inference check
    code = (
        "import cv2; from checks import OcrPlus, SealPlus; "
        f"ocr = OcrPlus(r'{out_models}/g3f_clean/line_body.onnx', r'{out_models}/d4_clean/det.onnx', r'{out_models}/c2_clean/check.onnx', "
        f"threads=2, second=r'{out_models}/g1_clean/line_body.onnx', route=(r'{out_models}/v4_clean/ver.onnx', r'{out_models}/h1_clean/line_body.onnx'), profile='audit'); "
        f"seal = SealPlus('models/s1v4/s1.onnx', 'models/s1v4/s2.onnx', r'{out_models}/s3_clean/s3.onnx', threads=2, profile='audit'); "
        "im = cv2.imread('demo_samples/01_print.jpg'); info = {}; lines = ocr(im, info, seal=seal); "
        "print('SMOKE_INFER_OK lines=', len(lines), 'seals=', len(info.get('seals', [])))"
    )
    run([py, "-c", code], env=env)


if __name__ == "__main__":
    main()
