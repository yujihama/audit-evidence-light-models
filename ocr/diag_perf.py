"""他環境での単発OCR速度ボトルネックを最小出力(4行・ファイル指定時5行)で特定する診断スクリプト。

使い方:
  python ocr/diag_perf.py                  # 標準サンプルで環境・カーネル・モード・ステージを一括計測
  python ocr/diag_perf.py path/to/file.pdf # 指定画像/PDF(1ページ目)も追加計測
"""
import argparse
import json
import os
import platform
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _win_affinity(set_mask=None):
    if os.name != "nt":
        return None
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        proc = ctypes.c_void_p(k32.GetCurrentProcess())
        if set_mask is not None:
            k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            k32.SetProcessAffinityMask(proc, int(set_mask))
            return int(set_mask)
        pm = ctypes.c_size_t(0)
        sm = ctypes.c_size_t(0)
        if k32.GetProcessAffinityMask(proc, ctypes.byref(pm), ctypes.byref(sm)):
            return int(pm.value)
    except Exception:
        pass
    return None


def _short_cpu_and_isa(np_mod):
    cpu_name = ""
    flags_txt = ""
    if os.name == "nt":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu_name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        except Exception:
            cpu_name = platform.processor()
    elif os.path.exists("/proc/cpuinfo"):
        try:
            for ln in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
                if not cpu_name and ("model name" in ln or "Model" in ln or "Hardware" in ln):
                    cpu_name = ln.split(":", 1)[-1].strip()
                if not flags_txt and ln.startswith(("flags", "Features")):
                    flags_txt = ln.split(":", 1)[-1].lower()
        except Exception:
            pass
    if not cpu_name:
        cpu_name = platform.processor() or platform.machine()
    for junk in (
        "11th Gen ", "12th Gen ", "13th Gen ", "14th Gen ",
        "Intel(R) ", "Core(TM) ", "AMD ", "(R)", "(TM)",
        "CPU", "Processor", "with Radeon Graphics", "@",
    ):
        cpu_name = cpu_name.replace(junk, " ")
    toks = [t for t in cpu_name.split() if not t.endswith("GHz")]
    cpu_short = " ".join(toks)[:20] or platform.machine()

    m_core = getattr(np_mod, "_core", getattr(np_mod, "core", None))
    cf = getattr(getattr(m_core, "_multiarray_umath", None), "__cpu_features__", {}) or {}
    fset = {k.lower() for k, v in cf.items() if v} | set(flags_txt.split())
    if "avx512_vnni" in fset or "avx512vnni" in fset:
        isa = "avx512vnni"
    elif "avx_vnni" in fset or "avxvnni" in fset:
        isa = "avxvnni"
    elif "avx512f" in fset:
        isa = "avx512"
    elif "avx2" in fset:
        isa = "avx2"
    elif "asimddp" in fset or "dotprod" in fset:
        isa = "neon_dp"
    elif "asimd" in fset or "neon" in fset:
        isa = "neon"
    else:
        isa = "base"
    return cpu_short, isa


def _load_input_bgr(path, cv2_mod, np_mod):
    if path.lower().endswith(".pdf"):
        import pymupdf
        from page_pool import effective_pdf_dpi
        with pymupdf.open(path) as doc:
            pg = doc[0]
            dpi = effective_pdf_dpi(pg.rect.width, pg.rect.height, 216)
            pm = pg.get_pixmap(dpi=dpi, alpha=False)
            arr = np_mod.frombuffer(pm.samples, np_mod.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3][:, :, ::-1]
            return np_mod.ascontiguousarray(arr)
    return cv2_mod.imdecode(np_mod.fromfile(path, np_mod.uint8), cv2_mod.IMREAD_COLOR)


def _measure_serial_stages(ocr, seal, img, ocr_pipe_mod):
    t_v0 = time.perf_counter()
    view = ocr_pipe_mod.prepare_active_view(img, ocr.pol, ocr.det.limit, 1024)
    ms_view = (time.perf_counter() - t_v0) * 1000.0

    saved_par, saved_pool = ocr.par, ocr.read.pool
    saved_sec_pool = ocr.second.pool if ocr.second is not None else None
    ocr.par = False
    ocr.read.pool = None
    if ocr.second is not None:
        ocr.second.pool = None
    try:
        ocr.t = [0.0] * 7
        ocr.t2 = 0.0
        ocr.nsec = [0, 0]
        info = {}
        use_p = bool(view["is_active"] and view.get("h_inv") is not None)
        t_r0 = time.perf_counter()
        lines = ocr(
            view["work_bgr"],
            info=info,
            seal=seal,
            auto_view=False,
            det_limit_override=view["det_limit"],
            seal_bgr=view["persp_bgr"] if use_p else img,
            work_g_ready=view["work_g"],
        )
        ms_body = (time.perf_counter() - t_r0) * 1000.0
    finally:
        ocr.par = saved_par
        ocr.read.pool = saved_pool
        if ocr.second is not None:
            ocr.second.pool = saved_sec_pool

    st = [x * 1000.0 for x in ocr.t]
    return {
        "tot": ms_view + ms_body,
        "v": ms_view,
        "det": st[0],
        "crp": st[1],
        "chk": st[2],
        "main": st[3],
        "rec": st[4],
        "sec": st[5],
        "rg": st[6],
        "seal": info.get("t_seal", 0.0) * 1000.0,
        "lines": len(lines),
        "seals": len(info.get("seals") or []),
        "lim": view["det_limit"],
    }


def main():
    ap = argparse.ArgumentParser(description="Ultra-compact OCR performance diagnostic script.")
    ap.add_argument("target", nargs="?", default=None, help="Optional image or PDF path to diagnose.")
    ap.add_argument("--rust-url", default=os.environ.get("OCR_RUST_URL"), help="Optional ocr-rs server URL.")
    args = ap.parse_args()
    target_abs = os.path.abspath(args.target) if args.target else None

    aff_before = _win_affinity()
    import cv2 as _cv_pre
    cv_th_before = _cv_pre.getNumThreads()

    os.chdir(HERE)
    import pin  # noqa: F401
    import cv2
    import numpy as np
    import onnxruntime as ort
    import domain
    import ocr_pipe
    from checks import OcrPlus, SealPlus
    from page_pool import _detect_cgroup_cpu_quota, detect_cpu_topology, run_ocr_and_tables

    aff_after = _win_affinity()
    phys, logical = detect_cpu_topology()
    raw_cpus = os.cpu_count() or 1
    cg_q = _detect_cgroup_cpu_quota()
    cpu_short, isa = _short_cpu_and_isa(np)

    det_th = min(4, max(1, phys))
    env_par = os.environ.get("OCR_PAR", "1")
    sub_par = (env_par == "force") or ((env_par != "0") and ((phys >= 6) or (phys >= 4 and logical >= 8)))
    read_th = min(4, max(2, phys)) if (phys < 6) else (max(2, min(4, phys - 2)) if sub_par else det_th)
    seal_th = max(2, min(4, phys // 3)) if sub_par else det_th
    batch_par = sub_par and (phys >= 8)

    t_init0 = time.perf_counter()
    prof = domain.load("commercial")
    ocr_def = OcrPlus(
        "models/g4_clean/line_body.onnx",
        "models/d4_clean/det.onnx",
        "models/c2_clean/check.onnx",
        threads=det_th,
        recover=True,
        second="models/g1_clean/line_body.onnx",
        second_skip=0.72,
        route=None,
        read_threads=read_th,
        par=sub_par,
        batch_par=batch_par,
        profile=prof,
    )
    seal_def = SealPlus(
        "models/s1v4/s1.onnx",
        "models/s1v4/s2.onnx",
        ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"],
        threads=seal_th,
        profile=prof,
    )
    warm = np.full((640, 480, 3), 255, np.uint8)
    cv2.putText(warm, "warmup 123", (32, 96), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    ocr_def(warm, seal=seal_def)
    ms_init = int(round((time.perf_counter() - t_init0) * 1000.0))

    # [KERN] Isolated kernel micro-benchmarks (INT8 vs FP32 vs Lite, Det, Seal S1)
    rng = np.random.default_rng(0)
    syn_crops = [rng.integers(40, 250, size=(32, 320), dtype=np.uint8) for _ in range(16)]
    _ = ocr_def.read.run(syn_crops[:2])
    t0 = time.perf_counter()
    _ = ocr_def.read.run(syn_crops)
    ms_i8 = int(round((time.perf_counter() - t0) * 1000.0))

    ms_f32 = -1
    if os.path.isfile("models/g4_clean/line_body.onnx"):
        rd_f32 = ocr_pipe.LineReader("models/g4_clean/line_body.onnx", det_th)
        _ = rd_f32.run(syn_crops[:2])
        t0 = time.perf_counter()
        _ = rd_f32.run(syn_crops)
        ms_f32 = int(round((time.perf_counter() - t0) * 1000.0))
        del rd_f32

    ms_lt_k = -1
    if os.path.isfile("models/g3f_clean_lite_p70/line_body.onnx"):
        rd_lt = ocr_pipe.LineReader("models/g3f_clean_lite_p70/line_body.onnx", det_th)
        _ = rd_lt.run(syn_crops[:2])
        t0 = time.perf_counter()
        _ = rd_lt.run(syn_crops)
        ms_lt_k = int(round((time.perf_counter() - t0) * 1000.0))
        del rd_lt

    # 全段 INT8 版の主認識(OCR_FULL_INT8=1 で使う任意モデル)。i8 と比べて、この CPU での短縮幅を見る
    ms_fi8_k = -1
    if os.path.isfile("models/g4_clean_qat_int8_full/line_body.onnx"):
        rd_fi8 = ocr_pipe.LineReader("models/g4_clean_qat_int8_full/line_body.onnx", det_th)
        _ = rd_fi8.run(syn_crops[:2])
        t0 = time.perf_counter()
        _ = rd_fi8.run(syn_crops)
        ms_fi8_k = int(round((time.perf_counter() - t0) * 1000.0))
        del rd_fi8

    syn_page = np.full((1280, 896), 245, np.uint8)
    _ = ocr_def.det._one(syn_page[:256, :256])
    t0 = time.perf_counter()
    _ = ocr_def.det._one(syn_page)
    ms_det_k = int(round((time.perf_counter() - t0) * 1000.0))

    x_s1 = np.ones((1, 3, 1344, 960), np.float32)
    t0 = time.perf_counter()
    _ = seal_def.pipe.s1.run(None, {"image": x_s1})
    ms_s1_k = int(round((time.perf_counter() - t0) * 1000.0))
    del x_s1

    # [MODE] End-to-end 1-page matrix on 01_print.jpg
    ref_path = os.path.join(HERE, "demo_samples", "01_print.jpg")
    im_ref = cv2.imread(ref_path)
    if im_ref is None:
        im_ref = warm

    cpu_ms = {}

    def _run_e2e(ocr_obj, seal_obj, im, do_seal=True, reps=2, tag=None):
        best = 1e9
        best_cpu = 1e9
        for _ in range(reps):
            c_s = time.process_time()
            t_s = time.perf_counter()
            run_ocr_and_tables(im, ocr_obj, tf=None, sealp=seal_obj, do_seal=do_seal, do_table=False)
            best = min(best, (time.perf_counter() - t_s) * 1000.0)
            best_cpu = min(best_cpu, (time.process_time() - c_s) * 1000.0)
        if tag:
            cpu_ms[tag] = int(round(best_cpu))
        return int(round(best))

    # cpu = 全スレッド合計の CPU 時間(ms)、avg = 平均使用コア数。def(経過時間)だけでは並列化で隠れる計算量を見る
    ms_def = _run_e2e(ocr_def, seal_def, im_ref, do_seal=True, reps=3, tag="def")
    ms_noseal = _run_e2e(ocr_def, seal_def, im_ref, do_seal=False)

    im_216 = cv2.resize(
        im_ref,
        (int(round(im_ref.shape[1] * 216.0 / 150.0)), int(round(im_ref.shape[0] * 216.0 / 150.0))),
        interpolation=cv2.INTER_CUBIC,
    )
    ms_216 = _run_e2e(ocr_def, seal_def, im_216, do_seal=True)
    del im_216

    stg = _measure_serial_stages(ocr_def, seal_def, im_ref, ocr_pipe)
    ms_ser = int(round(stg["tot"]))

    ocr_th1 = OcrPlus(
        "models/g4_clean/line_body.onnx",
        "models/d4_clean/det.onnx",
        "models/c2_clean/check.onnx",
        threads=1,
        recover=True,
        second="models/g1_clean/line_body.onnx",
        second_skip=0.72,
        route=None,
        read_threads=1,
        par=False,
        batch_par=False,
        profile=prof,
    )
    seal_th1 = SealPlus(
        "models/s1v4/s1.onnx",
        "models/s1v4/s2.onnx",
        ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"],
        threads=1,
        profile=prof,
    )
    ocr_th1(warm, seal=seal_th1)
    ms_th1 = _run_e2e(ocr_th1, seal_th1, im_ref, do_seal=True, reps=1)
    del ocr_th1, seal_th1

    ocr_lite = OcrPlus(
        "models/g4_clean/line_body.onnx",
        "models/d4_clean/det.onnx",
        "models/c2_clean/check.onnx",
        threads=det_th,
        recover=True,
        second=None,
        second_skip=0.72,
        route=None,
        read_threads=read_th,
        par=sub_par,
        batch_par=batch_par,
        profile=domain.load("commercial_lite"),
    )
    ocr_lite(warm, seal=seal_def)
    ms_lite = _run_e2e(ocr_lite, seal_def, im_ref, do_seal=True)
    del ocr_lite

    # Hidden checks: OpenCV raw threads (when caller omits pin.py) & Windows full affinity
    flags = []
    if cv_th_before and cv_th_before > 1:
        cv2.setNumThreads(cv_th_before)
        ms_rawcv = _run_e2e(ocr_def, seal_def, im_ref, do_seal=True, reps=1)
        cv2.setNumThreads(1)
        if ms_rawcv > int(1.20 * max(ms_def, 1)):
            flags.append(f"NOPIN_CV_SLOW({ms_rawcv})")
    if aff_before is not None and aff_after is not None and aff_before != aff_after:
        _win_affinity(aff_before)
        ms_fullaff = _run_e2e(ocr_def, seal_def, im_ref, do_seal=True, reps=1)
        _win_affinity(aff_after)
        if ms_fullaff < int(0.88 * max(ms_def, 1)):
            flags.append(f"PIN_AFF_SLOW({ms_fullaff}<{ms_def})")

    if ms_f32 > 0 and ms_i8 > int(1.15 * ms_f32):
        flags.append(f"INT8_SLOW({ms_i8}>{ms_f32})")
    if ms_ser < int(0.88 * max(ms_def, 1)):
        flags.append(f"PAR_CONTEND({ms_ser}<{ms_def})")
    if ms_th1 < int(0.92 * max(ms_ser, 1)):
        flags.append(f"TH_OVERHEAD({ms_th1}<{ms_ser})")
    if (ms_def - ms_noseal) > int(0.35 * max(ms_def, 1)):
        flags.append(f"SEAL_HEAVY(+{ms_def - ms_noseal})")
    if ms_init >= 1500:
        flags.append(f"INIT_SLOW({ms_init})")
    if not flags:
        flags.append("OK")

    os_short = {"Windows": "Win", "Linux": "Linux", "Darwin": "Mac"}.get(platform.system(), platform.system())
    q_part = f",q={cg_q}" if cg_q is not None else ""
    print(f"ENV : {os_short} {cpu_short} | {phys}p/{logical}l(raw={raw_cpus}{q_part}) {isa} | ort={ort.__version__} cv={cv2.__version__}")
    print(f"KERN: i8={ms_i8} fi8={ms_fi8_k} f32={ms_f32} lite={ms_lt_k} det={ms_det_k} s1={ms_s1_k} (ms,th={det_th},par={int(sub_par)})")
    cpu_def = cpu_ms.get("def", 0)
    print(f"MODE: def={ms_def} cpu={cpu_def} avg={cpu_def / max(ms_def, 1):.1f}c ser={ms_ser} th1={ms_th1} noseal={ms_noseal} lite={ms_lite} p216={ms_216}")
    print(
        f"STG : v={int(round(stg['v']))} det={int(round(stg['det']))} crp={int(round(stg['crp']))} "
        f"chk={int(round(stg['chk']))} main={int(round(stg['main']))} rec={int(round(stg['rec']))} "
        f"sec={int(round(stg['sec']))} rg={int(round(stg['rg']))} seal={int(round(stg['seal']))} | {','.join(flags)}"
    )

    if args.rust_url:
        try:
            u = args.rust_url.rstrip("/")
            raw_b = open(target_abs if (target_abs and not target_abs.lower().endswith(".pdf")) else ref_path, "rb").read()
            best_r = 1e9
            rm = {}
            for _ in range(2):
                t_r = time.perf_counter()
                req = urllib.request.Request(f"{u}/run?profile=commercial&seal=1&table=0", data=raw_b, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    rj = json.loads(resp.read().decode("utf-8"))
                best_r = min(best_r, (time.perf_counter() - t_r) * 1000.0)
                rm = rj.get("ms") or {}
            print(
                f"RUST: tot={int(round(best_r))} det={rm.get('行の検出',0)} crp={rm.get('切り抜き',0)} "
                f"read={rm.get('読み取り',0)} rec={rm.get('抽出漏れ補完',0)} seal={rm.get('押印 合計',0)}"
            )
        except Exception as e:
            print(f"RUST: ERR {type(e).__name__}")

    if target_abs:
        im_u = _load_input_bgr(target_abs, cv2, np)
        if im_u is None:
            print(f"FILE: ERR {os.path.basename(target_abs)}")
        else:
            ms_u = _run_e2e(ocr_def, seal_def, im_u, do_seal=True)
            su = _measure_serial_stages(ocr_def, seal_def, im_u, ocr_pipe)
            print(
                f"FILE: {im_u.shape[1]}x{im_u.shape[0]}(lim={su['lim']},{su['lines']}L) def={ms_u} "
                f"v={int(round(su['v']))} det={int(round(su['det']))} main={int(round(su['main']))} "
                f"rec={int(round(su['rec']))} sec={int(round(su['sec']))} seal={int(round(su['seal']))}"
            )


if __name__ == "__main__":
    main()
