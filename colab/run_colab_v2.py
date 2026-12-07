"""Turnkey Colab GPU + Local Smoke Retraining & Distillation Orchestrator (100% Commercial-Clean).

Stages:
  [0/8] Fetch 38 SIL OFL-1.1 / Apache-2.0 fonts + 4 OFL-1.1 non-JP script fonts
  [1/8] Fetch ONLY permissive real pools (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc), label with PP-OCRv5 server, build prep_clean.pkl
  [2/8] Train d4_clean (Stage-1 from-scratch + Stage-2 Paired Clean-Teacher Noise-Anchor Consistency)
  [3/8] Train g3f_clean (from-scratch EMA contextual O/0 main reader)
  [4/8] Train g1_clean (from-scratch EMA 4px-stride second reader)
  [5/8] Train h1_clean (hard-degraded specialist from g3f_clean) + c2_clean (line checker)
  [6/8] Train v4_clean (rule-free calibrated verifier on g3f_clean + g1_clean)
  [7/8] Distill p70 & p60 channel-pruned commercial-clean students (commercial_distill.py)
  [8/8] Build & train student-calibrated verifiers v4_clean_p70 & v4_clean_p60 + verify & package tarball

Usage:
  python colab/run_colab_v2.py /content/clean_work [--out-tar /content/clean_models_v2.tar.gz] [--smoke]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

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
            det_steps=40, det_anchor=20, main_steps=40, sec_steps=40,
            hard_steps=30, chk_steps=40, ver_n=300, ver_ep=2,
            distill_steps=40, ver_lite_n=250, workers=2, replay=1,
            bs_line=32, bs_det=8, bs_chk=32, bs_distill=48,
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
            det_steps=35000, det_anchor=8000, main_steps=60000, sec_steps=40000,
            hard_steps=15000, chk_steps=24000, ver_n=120000, ver_ep=8,
            distill_steps=24000, ver_lite_n=80000, workers=workers, replay=replay,
            bs_line=192 if vram_gb >= 20 else 160, bs_det=16, bs_chk=192, bs_distill=192,
        )
    return dict(
        tier=f"t4 ({name}, {vram_gb:.1f}GB, {ncpu}CPU)",
        det_steps=28000, det_anchor=6000, main_steps=48000, sec_steps=32000,
        hard_steps=12000, chk_steps=20000, ver_n=90000, ver_ep=8,
        distill_steps=20000, ver_lite_n=60000, workers=workers, replay=replay,
        bs_line=160, bs_det=16, bs_chk=192, bs_distill=192,
    )


def _fetch_fonts(py, font_dir, other_font_dir, env):
    if not (os.path.isdir(font_dir) and len([f for f in os.listdir(font_dir) if f.lower().endswith((".ttf", ".otf"))]) >= 30):
        _run([py, os.path.join(OCR, "free_fonts.py"), "get", font_dir], cwd=ROOT, env=env)
    _run([py, os.path.join(OCR, "free_fonts.py"), "check", font_dir], cwd=ROOT, env=env)
    os.makedirs(other_font_dir, exist_ok=True)
    urls = [
        ("ofl/notosanskr/NotoSansKR[wght].ttf", "NotoSansKR_wght.ttf"),
        ("ofl/notosanssc/NotoSansSC[wght].ttf", "NotoSansSC_wght.ttf"),
        ("ofl/notosansthai/NotoSansThai[wdth,wght].ttf", "NotoSansThai.ttf"),
        ("ofl/notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf", "NotoSansDevanagari.ttf"),
    ]
    for u, fn in urls:
        dst = os.path.join(other_font_dir, fn)
        if not os.path.exists(dst):
            raw_url = "https://raw.githubusercontent.com/google/fonts/main/" + u.replace("[", "%5B").replace("]", "%5D").replace(",", "%2C")
            urllib.request.urlretrieve(raw_url, dst)


def _write_status(work, stage, extra=None):
    st = {"stage": stage, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        st.update(extra)
    with open(os.path.join(work, "status.json"), "w", encoding="utf-8") as fp:
        json.dump(st, fp, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--teach-dir", default=None)
    ap.add_argument("--out-tar", default="/content/clean_models_v2.tar.gz")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-seal", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    work = os.path.abspath(args.work_dir)
    data_root = os.path.abspath(args.data_root or (r"C:\Users\nyham\evidence_gpu\data" if (args.smoke and os.path.isdir(r"C:\Users\nyham\evidence_gpu\data")) else os.path.join(work, "pools")))
    teach_dir = os.path.abspath(args.teach_dir or (r"C:\Users\nyham\evidence_gpu\ocr\teach" if (args.smoke and os.path.isdir(r"C:\Users\nyham\evidence_gpu\ocr\teach")) else os.path.join(work, "teach")))
    out_models = os.path.join(work, "models_clean")
    font_dir = os.environ.get("FONT_DIR", os.path.join(ROOT, "data", "fonts_free"))
    other_font_dir = os.environ.get("OTHER_FONT_DIR", os.path.join(ROOT, "data", "fonts_other"))
    os.makedirs(work, exist_ok=True)
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(teach_dir, exist_ok=True)
    os.makedirs(out_models, exist_ok=True)

    env = {
        "FONT_DIR": font_dir,
        "OTHER_FONT_DIR": other_font_dir,
        "EXCLUDE_POOLS": "u_ir,u_rvl,u_jdoc",
        "AFFINITY": "0",
    }

    cfg = _gpu_profile(smoke=args.smoke)
    print(f"=== run_colab_v2 config: {json.dumps(cfg)} ===", flush=True)
    t_all = time.time()

    _write_status(work, "0_fonts", {"cfg": cfg})
    print("=== [Stage 0/8] Fonts ===", flush=True)
    _fetch_fonts(py, font_dir, other_font_dir, env)

    _write_status(work, "1_prep")
    print("=== [Stage 1/8] Permissive Pools & Prep ===", flush=True)
    prep_pkl = os.path.join(work, "prep_clean.pkl")
    if not os.path.exists(prep_pkl):
        if args.smoke and not os.path.isdir(os.path.join(data_root, "u_cord")):
            import pickle
            with open(prep_pkl, "wb") as fp:
                pickle.dump({}, fp)
        else:
            if not args.smoke:
                fetch_cmd = [py, os.path.join(HERE, "fetch_permissive_pools.py"), data_root, teach_dir, "--label"]
                if args.train_seal:
                    fetch_cmd.append("--with-dln")
                _run(fetch_cmd, cwd=ROOT, env=env)
            _run([py, "commercial_prep.py", teach_dir, data_root, prep_pkl], env=env)

    def have(rel):
        return os.path.exists(os.path.join(out_models, rel))

    _write_status(work, "2_det")
    print("=== [Stage 2/8] Train d4_clean (Stage-1 + Noise-Anchor) ===", flush=True)
    if not have("d4_clean/det.onnx"):
        _run([
            py, "commercial_det.py", data_root, prep_pkl, os.path.join(out_models, "d4_clean"),
            "--steps", str(cfg["det_steps"]), "--anchor-steps", str(cfg["det_anchor"]),
            "--batch", str(cfg["bs_det"]), "--workers", str(cfg["workers"]),
        ], env=env)
        s1_onnx = os.path.join(out_models, "d4_clean", "det_stage1.onnx")
        if os.path.exists(s1_onnx):
            os.makedirs(os.path.join(out_models, "d4_clean_s1"), exist_ok=True)
            shutil.copy2(s1_onnx, os.path.join(out_models, "d4_clean_s1", "det.onnx"))

    _write_status(work, "3_main")
    print("=== [Stage 3/8] Train g3f_clean ===", flush=True)
    if not have("g3f_clean/line_body.onnx"):
        _run([
            py, "commercial_line.py", "train-main", data_root, prep_pkl, os.path.join(out_models, "g3f_clean"),
            "--steps", str(cfg["main_steps"]), "--batch", str(cfg["bs_line"]),
            "--workers", str(cfg["workers"]), "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "4_second")
    print("=== [Stage 4/8] Train g1_clean ===", flush=True)
    if not have("g1_clean/line_body.onnx"):
        _run([
            py, "commercial_line.py", "train-second", data_root, prep_pkl, os.path.join(out_models, "g1_clean"),
            "--steps", str(cfg["sec_steps"]), "--batch", str(cfg["bs_line"]),
            "--workers", str(cfg["workers"]), "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "5_hard_check")
    print("=== [Stage 5/8] Train h1_clean & c2_clean ===", flush=True)
    if not have("h1_clean/line_body.onnx"):
        _run([
            py, "commercial_line.py", "train-hard", os.path.join(out_models, "g3f_clean", "line.pt"),
            data_root, prep_pkl, os.path.join(out_models, "h1_clean"),
            "--steps", str(cfg["hard_steps"]), "--batch", str(cfg["bs_line"]),
            "--workers", str(cfg["workers"]), "--replay", str(cfg["replay"]),
        ], env=env)
    if not have("c2_clean/check.onnx"):
        _run([
            py, "commercial_check.py", data_root, prep_pkl, os.path.join(out_models, "c2_clean"),
            "--steps", str(cfg["chk_steps"]), "--batch", str(cfg["bs_chk"]), "--workers", str(cfg["workers"]),
        ], env=env)

    for sdir in ("s3_clean", "s3_clean_s1"):
        src_s = os.path.join(OCR, "models", sdir, "s3.onnx")
        dst_s = os.path.join(out_models, sdir, "s3.onnx")
        if not args.train_seal and os.path.exists(src_s) and not os.path.exists(dst_s):
            os.makedirs(os.path.dirname(dst_s), exist_ok=True)
            shutil.copy2(src_s, dst_s)
    if args.train_seal and not have("s3_clean/s3.onnx"):
        _run([py, "commercial_seal.py", "pipeline", data_root, os.path.join(work, "seal_work"), os.path.join(out_models, "s3_clean")] + (["--smoke"] if args.smoke else []), env=env)

    _write_status(work, "6_ver")
    print("=== [Stage 6/8] Train v4_clean ===", flush=True)
    if not have("v4_clean/ver.onnx"):
        ver_pref = os.path.join(work, "ver_clean")
        if not os.path.exists(ver_pref + ".0.pkl"):
            _run([
                py, "commercial_ver.py", "build",
                os.path.join(out_models, "g3f_clean", "line_body.onnx"),
                os.path.join(out_models, "g1_clean", "line_body.onnx"),
                prep_pkl, data_root, ver_pref, str(cfg["ver_n"]), "--workers", str(cfg["workers"]),
            ], env=env)
        _run([
            py, "commercial_ver.py", "train", ver_pref,
            os.path.join(out_models, "g3f_clean", "line_body.onnx"),
            os.path.join(out_models, "g1_clean", "line_body.onnx"),
            os.path.join(out_models, "v4_clean"), "--epochs", str(cfg["ver_ep"]),
        ], env=env)

    _write_status(work, "7_distill")
    print("=== [Stage 7/8] Commercial-Clean Distillation (p70 & p60) ===", flush=True)
    if not (have("g3f_clean_lite_p70/line_body.onnx") and have("g1_clean_lite_p70/line_body.onnx") and have("g3f_clean_lite_p60/line_body.onnx") and have("g1_clean_lite_p60/line_body.onnx")):
        _run([
            py, "commercial_distill.py", data_root, prep_pkl, out_models,
            "--g3f-teacher", os.path.join(out_models, "g3f_clean"),
            "--g1-teacher", os.path.join(out_models, "g1_clean"),
            "--ratios", "p70,p60",
            "--steps", str(cfg["distill_steps"]),
            "--batch", str(cfg["bs_distill"]),
            "--workers", str(cfg["workers"]),
            "--replay", str(cfg["replay"]),
        ], env=env)

    _write_status(work, "8_student_ver_and_pack")
    print("=== [Stage 8/8] Student Verifiers (v4_clean_p70 & v4_clean_p60) & Packaging ===", flush=True)
    for rtag in ("p70", "p60"):
        vdir = os.path.join(out_models, f"v4_clean_{rtag}")
        if not os.path.exists(os.path.join(vdir, "ver.onnx")):
            vpref = os.path.join(work, f"ver_clean_{rtag}")
            m_onnx = os.path.join(out_models, f"g3f_clean_lite_{rtag}", "line_body.onnx")
            s_onnx = os.path.join(out_models, f"g1_clean_lite_{rtag}", "line_body.onnx")
            if not os.path.exists(vpref + ".0.pkl"):
                _run([py, "commercial_ver.py", "build", m_onnx, s_onnx, prep_pkl, data_root, vpref, str(cfg["ver_lite_n"]), "--workers", str(cfg["workers"])], env=env)
            _run([py, "commercial_ver.py", "train", vpref, m_onnx, s_onnx, vdir, "--epochs", str(cfg["ver_ep"])], env=env)

    if os.path.exists(os.path.join(OCR, "models", "g3f_sp", "line_body.onnx")):
        _run([py, "chk_norule.py"], env=env)
    else:
        norule_clean = (
            "import importlib.util, domain; from ocr_pipe import LineReader; "
            "P = domain.use_match('audit'); assert P['read']['fixes'] == [] and P['match']['eras'] == [] and not P['match']['gannen']; "
            "has_rel = importlib.util.find_spec('relcore') is not None and importlib.util.find_spec('qsplit') is not None; "
            "(lambda R, Q: (assert_eq := lambda a, b: (_ for _ in ()).throw(AssertionError((a, b))) if a != b else None)(R._avar(10000), {'10,000', '10000'}) or assert_eq(Q.variants('date', '令和7年6月23日')[1], '令和7年6月23日'))(__import__('relcore'), __import__('qsplit')) if has_rel else None; "
            f"r = LineReader(r'{out_models}/g3f_clean/line_body.onnx', 1); assert len(r.fixes) == 0 and r._fix('デー夕 1O PO') == 'デー夕 1O PO'; "
            "print('CLEAN_NORULE_OK', 'with_rel=' + str(has_rel))"
        )
        _run([py, "-c", norule_clean], env=env)
    smoke_code = (
        "import os, cv2; from checks import OcrPlus; "
        f"m = r'{out_models}'; im = cv2.imread('demo_samples/01_print.jpg'); "
        "p_full = OcrPlus(f'{m}/g3f_clean/line_body.onnx', f'{m}/d4_clean/det.onnx', f'{m}/c2_clean/check.onnx', threads=2, second=f'{m}/g1_clean/line_body.onnx', route=(f'{m}/v4_clean/ver.onnx', f'{m}/h1_clean/line_body.onnx'), profile='audit'); "
        "p_lite = OcrPlus(f'{m}/g3f_clean_lite_p70/line_body.onnx', f'{m}/d4_clean/det.onnx', f'{m}/c2_clean/check.onnx', threads=2, second=f'{m}/g1_clean_lite_p70/line_body.onnx', route=(f'{m}/v4_clean_p70/ver.onnx', f'{m}/h1_clean/line_body.onnx'), profile='audit'); "
        "print('SMOKE_FULL_LINES', len(p_full(im)), 'SMOKE_LITE_LINES', len(p_lite(im)))"
    )
    _run([py, "-c", smoke_code], env=env)

    summary = {"cfg": cfg, "elapsed_sec": round(time.time() - t_all, 1), "models": sorted(os.listdir(out_models))}
    with open(os.path.join(out_models, "training_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.out_tar:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_tar)), exist_ok=True)
        keep_exts = (".onnx", ".npz", ".txt", ".json")
        with tarfile.open(args.out_tar, "w:gz") as tf:
            for rdir, _, fns in os.walk(out_models):
                for fn in sorted(fns):
                    if fn in ("line_fast.onnx", "det_stage1.onnx") or not fn.endswith(keep_exts):
                        continue
                    fp_abs = os.path.join(rdir, fn)
                    arc = os.path.relpath(fp_abs, out_models).replace("\\", "/")
                    tf.add(fp_abs, arcname=arc)
        sz_mb = os.path.getsize(args.out_tar) / (1024 * 1024)
        print(f"Packaged runtime models -> {args.out_tar} ({sz_mb:.2f} MB)", flush=True)
    _write_status(work, "done", summary)
    print(f"=== ALL_COLAB_STAGES_COMPLETE ({round(time.time() - t_all, 1)}s) ===", flush=True)


if __name__ == "__main__":
    main()
