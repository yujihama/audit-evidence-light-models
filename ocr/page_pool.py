"""ページを並べて読む: 読み取り(と押印)を N 個のプロセスに持たせ、ページを同時に N 枚読む。"""
import collections, itertools, json, os, sys, threading, time
import multiprocessing as mp
from concurrent.futures import Future
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _parse_cpu_list(spec):
    out = set()
    for part in (spec or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            if a.strip().isdigit() and b.strip().isdigit():
                out.update(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.add(int(part))
    return sorted(out)


def _detect_cgroup_cpu_quota():
    # cgroup v2 (/sys/fs/cgroup/cpu.max) and cgroup v1 (cpu.cfs_quota_us / cpu.cfs_period_us)
    try:
        if os.path.exists("/sys/fs/cgroup/cpu.max"):
            parts = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    return max(1, (q + p - 1) // p)
    except Exception:
        pass
    try:
        qf, pf = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
        if os.path.exists(qf) and os.path.exists(pf):
            q = int(Path(qf).read_text(encoding="utf-8").strip())
            p = int(Path(pf).read_text(encoding="utf-8").strip())
            if q > 0 and p > 0:
                return max(1, (q + p - 1) // p)
    except Exception:
        pass
    return None


def detect_cpu_topology(sysfs_root="/sys/devices/system/cpu", allowed_cpus=None, cgroup_quota=None):
    """利用可能な (物理コア数, 論理vCPU数) を返す。SMT(Hyper-Threading)やコンテナCPUクォータを考慮してスレッド競合を防ぐ。"""
    if allowed_cpus is not None:
        cpus = sorted(set(int(c) for c in allowed_cpus))
    elif hasattr(os, "sched_getaffinity"):
        try:
            cpus = sorted(os.sched_getaffinity(0))
        except Exception:
            cpus = list(range(os.cpu_count() or 1))
    else:
        cpus = list(range(os.cpu_count() or 1))
    raw_logical = max(1, len(cpus))
    quota = _detect_cgroup_cpu_quota() if cgroup_quota is None else cgroup_quota
    logical = max(1, min(raw_logical, int(quota))) if quota else raw_logical

    phys = None
    if os.name == "nt" and allowed_cpus is None:
        try:
            import ctypes

            class _SLPI(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("Reserved", ctypes.c_uint64 * 2),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            pmask = ctypes.c_size_t(0)
            smask = ctypes.c_size_t(0)
            aff = 0
            # 擬似ハンドル(-1)は 64bit 値のため c_void_p で明示的に渡す(素の int だと OverflowError で検出全体が無効化される)
            if k32.GetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(pmask), ctypes.byref(smask)):
                aff = int(pmask.value)
                if aff > 0:
                    cnt_aff = bin(aff).count("1")
                    logical = max(1, min(logical, cnt_aff))
            ln = ctypes.c_uint32(0)
            k32.GetLogicalProcessorInformation(None, ctypes.byref(ln))
            sz = ctypes.sizeof(_SLPI)
            if ln.value >= sz:
                cnt = ln.value // sz
                buf = (_SLPI * cnt)()
                if k32.GetLogicalProcessorInformation(ctypes.byref(buf), ctypes.byref(ln)):
                    cores = sum(
                        1 for item in buf
                        if item.Relationship == 0 and item.ProcessorMask != 0 and (aff == 0 or (int(item.ProcessorMask) & aff) != 0)
                    )
                    if cores > 0:
                        phys = cores
        except Exception:
            pass

    if phys is None and sysfs_root and os.path.isdir(sysfs_root):
        pairs = set()
        sib_deg = None
        for cid in cpus:
            tdir = os.path.join(sysfs_root, f"cpu{cid}", "topology")
            cf = os.path.join(tdir, "core_id")
            pf = os.path.join(tdir, "physical_package_id")
            try:
                if os.path.exists(cf):
                    core_id = int(Path(cf).read_text(encoding="utf-8").strip())
                    pkg_id = int(Path(pf).read_text(encoding="utf-8").strip()) if os.path.exists(pf) else 0
                    pairs.add((pkg_id, core_id))
            except Exception:
                pass
            if sib_deg is None:
                sf = os.path.join(tdir, "thread_siblings_list")
                try:
                    if os.path.exists(sf):
                        sibs = _parse_cpu_list(Path(sf).read_text(encoding="utf-8"))
                        if len(sibs) >= 2:
                            sib_deg = len(sibs)
                except Exception:
                    pass
        if pairs:
            phys = len(pairs)
        elif sib_deg and sib_deg >= 2:
            phys = max(1, raw_logical // sib_deg)

    if phys is None or phys <= 0:
        phys = logical
    phys = max(1, min(int(phys), logical))
    return phys, logical


def default_workers():
    phys, _ = detect_cpu_topology()
    return max(1, min(phys, 8))


def build(profile=None, lite="", seal=False, threads=1, reroute=True):
    from checks import OcrPlus, SealPlus
    import domain, auto_profile
    if auto_profile.is_auto(profile):
        return auto_profile.AutoPlus(lambda p: build(p, lite, False, threads, reroute=reroute)[0], threads=threads), (build("audit", lite, True, threads, reroute=reroute)[1] if seal else None)
    pr = domain.without_models(profile) if lite else profile
    many = threads > 1
    if not reroute:
        L = f"models/g3f_clean_lite_{lite}/line_body.onnx" if lite and os.path.exists(f"models/g3f_clean_lite_{lite}") else "models/g4_clean/line_body.onnx"
        pn = domain.load(profile).get("name", "")
        ocr = OcrPlus(L, "models/d4_clean/det.onnx", "models/c2_clean/check.onnx", threads=threads, recover=True, second=("models/comp_clean/line_body.onnx" if (not lite and pn in ("commercial", "commercial_int8")) else None), second_skip=0.72, route=None, read_threads=max(1, threads // 2), par=many, batch_par=many, profile=pr)
        return ocr, (SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"], threads=threads, profile=profile) if seal else None)
    L = f"models/g3f_lite_{lite}/line_body.onnx" if lite and os.path.exists(f"models/g3f_lite_{lite}") else "models/g3f_sp/line_body.onnx"; L2 = f"models/g1_lite_{lite}/line_body.onnx" if lite else "models/g1_sp/line_body.onnx"
    ocr = OcrPlus(L, "models/d4/det.onnx", "models/c2/check.onnx", threads=threads, second=L2, route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), read_threads=max(1, threads // 2), par=many, batch_par=many, route_skip=0.99, profile=pr)
    return ocr, (SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=threads, profile=profile) if seal else None)


_PDF = [None, None, None]


def effective_pdf_dpi(width_pt, height_pt, target_dpi=180, max_pixels=15_000_000, max_long=6000):
    """横長・大判 PDF でも短辺の文字解像度を潰さず、総画素数(既定1500万画素)と長辺上限の範囲で最適 DPI を算出する。"""
    import math
    w_pt = max(float(width_pt), 1.0)
    h_pt = max(float(height_pt), 1.0)
    mx = max(w_pt, h_pt)
    area_in2 = max((w_pt / 72.0) * (h_pt / 72.0), 1e-3)
    dpi_area = math.sqrt(float(max_pixels) / area_in2)
    dpi_long = float(max_long) * 72.0 / mx
    dpi_hard = 8192.0 * 72.0 / mx
    eff = min(dpi_hard, max(72.0, min(float(target_dpi), dpi_area, dpi_long)))
    return max(36, int(round(eff)))


def load(item):
    import cv2, numpy as np
    if isinstance(item, np.ndarray): return item
    if isinstance(item, (bytes, bytearray)): img = cv2.imdecode(np.frombuffer(item, np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(item, str): img = cv2.imdecode(np.fromfile(item, np.uint8), cv2.IMREAD_COLOR)
    else:
        import pymupdf
        f, k, dpi = item; mt = os.path.getmtime(f)
        if _PDF[0] != f or _PDF[1] != mt:
            if _PDF[2] is not None: _PDF[2].close()
            _PDF[0], _PDF[1], _PDF[2] = f, mt, pymupdf.open(f)
        pg = _PDF[2][k]; eff_dpi = effective_pdf_dpi(pg.rect.width, pg.rect.height, dpi)
        pm = pg.get_pixmap(dpi=eff_dpi, alpha=False); img = np.ascontiguousarray(np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3][:, :, ::-1])
    if img is None: raise ValueError("画像として読めませんでした")
    return img


def _worker(cfg, qi, qo):
    try:
        os.chdir(HERE); sys.path.insert(0, HERE)
        import pin, cv2, numpy as np
        ocr, seal = build(**cfg); w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        if hasattr(ocr, "pipes"):
            for nm in ocr.names: ocr(w, {}, force=nm)
            if seal: seal(w)
        else:
            ocr(w, {}, seal=seal) if seal else ocr(w)
        qo.put(("ready", os.getpid(), None))
    except Exception as e: qo.put(("ready", os.getpid(), repr(e))); return
    while True:
        job = qi.get()
        if job is None: break
        k, item, kw = job
        try:
            img = load(item); ocr.t = [0.0] * 7; info = {}; t = time.time(); lines = ocr(img, info, seal=seal, **kw) if seal else ocr(img, info, **kw)
            qo.put((k, {"lines": lines, "info": info, "w": img.shape[1], "h": img.shape[0], "sec": time.time() - t, "t": list(ocr.t)}, None))
        except Exception as e: qo.put((k, None, repr(e)))


class PagePool:
    def __init__(self, workers=None, profile=None, lite="", seal=False, threads=1, reroute=True):
        self.n = workers or default_workers(); ctx = mp.get_context("spawn"); self.qi, self.qo = ctx.Queue(), ctx.Queue(); self.fut = {}; self.k = itertools.count(); self.lock = threading.Lock()
        self.ps = [ctx.Process(target=_worker, args=(dict(profile=profile, lite=lite, seal=seal, threads=threads, reroute=reroute), self.qi, self.qo), daemon=True) for _ in range(self.n)]
        main = sys.modules.get("__main__"); hide = _worker.__module__ != "__main__" and getattr(main, "__spec__", None) is None and hasattr(main, "__file__")
        if hide: mf = main.__file__; del main.__file__
        try:
            for p in self.ps: p.start()
        finally:
            if hide: main.__file__ = mf
        for _ in self.ps:
            m = self.qo.get()
            if m[2]: self.close(); raise RuntimeError("読み取りのプロセスを始められませんでした: " + m[2])
        self.th = threading.Thread(target=self._collect, daemon=True); self.th.start()

    def _collect(self):
        while True:
            m = self.qo.get()
            if m is None: break
            k, r, err = m
            with self.lock: f = self.fut.pop(k, None)
            if f is not None: f.set_exception(RuntimeError(err)) if err else f.set_result(r)

    def submit(self, item, **kw):
        f = Future(); k = next(self.k)
        with self.lock: self.fut[k] = f
        self.qi.put((k, item, kw)); return f

    def map(self, items):
        it = iter(items); win = max(self.n * 2, self.n + 2); q = collections.deque()
        for _ in range(win):
            try: q.append(self.submit(next(it)))
            except StopIteration: break
        while q:
            f = q.popleft()
            try: nxt = next(it)
            except StopIteration: nxt = None
            else: q.append(self.submit(nxt))
            try: yield f.result()
            except Exception as e: yield {"error": str(e)}

    def close(self):
        if getattr(self, "_closed", False): return
        self._closed = True
        for _ in self.ps: self.qi.put(None)
        for p in self.ps:
            p.join(timeout=10)
            if p.is_alive(): p.terminate()
        self.qo.put(None)
        if getattr(self, "th", None): self.th.join(timeout=5)

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def expand(paths, dpi=150):
    out = []
    for p in paths:
        fs = sorted(os.path.join(p, f) for f in os.listdir(p)) if os.path.isdir(p) else [p]
        for f in fs:
            stem = os.path.splitext(os.path.basename(f))[0]
            if f.lower().endswith(IMG_EXT): out.append((stem, f))
            elif f.lower().endswith(".pdf"):
                import pymupdf
                out += [(f"{stem}_p{k + 1:04d}", (f, k, dpi)) for k in range(len(pymupdf.open(f)))]
    return out


import numpy as _np


def _plain(o):
    if isinstance(o, dict): return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_plain(v) for v in o]
    if isinstance(o, _np.ndarray): return o.tolist()
    if isinstance(o, _np.generic): return o.item()
    return o


def png64(a):
    import base64, cv2
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def rot_pts(pts, k, W, H):
    pts = _np.array(pts, _np.float32).reshape(-1, 2)
    for _ in range(k % 4):
        pts = _np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1)
        W, H = H, W
    return pts


def finish_tables(tables, g_tab, shape, lines, side, up, reader=None, pol="median", code=None, ys_scale=1.0, g_read=None, color_or=None, second=None, rescore=None):
    import table_pipe as TP
    return TP.finish_tables_oriented(tables, g_tab, shape, lines, side, up, reader=reader, extra_lines=lines, pol=pol, code=code, ys_scale=ys_scale, g_read=g_read, color_or=color_or, second=second, rescore=rescore)


def run_ocr_and_tables(img, ocrp, tf=None, sealp=None, do_seal=True, do_table=True):
    """ActiveView(台形射影補正・低DPI拡大・極端縦横比適応を含む)と混在ページ局所縦補正(M2-local)を含む Python 共通 OCR・押印・表抽出パス。"""
    import math, cv2, numpy as np
    from ocr_pipe import prepare_active_view, map_quad_view, map_box_view
    import table_pipe as TP

    ocrp.t = [0.0] * 7
    if sealp is not None:
        sealp.pipe.t = [0.0, 0.0]
    info = {}
    base_tf_long = tf.long if tf is not None else 1024
    view = prepare_active_view(img, getattr(ocrp, "pol", "median"), ocrp.det.limit, base_tf_long)
    work = view["work_bgr"]
    use_persp_seal = bool(view["is_active"] and view.get("h_inv") is not None)

    t0 = time.time()
    lines = ocrp(work, info, seal=sealp if do_seal else None, auto_view=False,
                 det_limit_override=view["det_limit"], seal_bgr=view["persp_bgr"] if use_persp_seal else img,
                 work_g_ready=view["work_g"])
    t_ocr = time.time() - t0
    g_or_cached = info.pop("_g_or", None)
    side, up = bool(info.get("side", False)), bool(info.get("up", False))
    pol = getattr(ocrp, "pol", "median")
    code = getattr(ocrp, "code", None)
    sec_rd = getattr(ocrp, "second", None)
    resc_rd = getattr(ocrp, "rescore", None)

    tables, tinfo, t_tab = [], {}, 0.0
    tab_use_full = bool(view["is_active"] and abs(view["ys_scale"] - 1.0) < 1e-3 and view.get("up_s", 1.0) <= 1.12)
    if do_table and tf is not None:
        t1 = time.time()
        if tab_use_full:
            full_src = view["persp_bgr"]
            rx_view = dict(is_active=True, rx0=view["rx0"], ry0=view["ry0"], sx=view["sx"], sy=view["sy"],
                           orig_w=full_src.shape[1], orig_h=full_src.shape[0], h_inv=None)
            lines_for_tab = [dict(o, box=map_quad_view(o["box"], rx_view)) for o in lines]
            tables_raw, g_tab = tf.oriented(full_src, side, up, long_side=max(base_tf_long, 1024))
            tinfo = dict(getattr(tf, "info", {}))
            k_c = (1 if side else 0) + (2 if up else 0)
            c_or_w = (np.ascontiguousarray(np.rot90(full_src, k_c)) if k_c else full_src) if full_src.ndim == 3 else None
            tables = finish_tables(tables_raw, g_tab, full_src.shape[:2], lines_for_tab, side, up,
                                   reader=ocrp.read, pol=pol, code=code, ys_scale=1.0, g_read=None, color_or=c_or_w, second=sec_rd, rescore=resc_rd)
            lines = lines_for_tab
        else:
            tables_raw, g_tab = tf.oriented(work, side, up, long_side=view["tf_long"])
            tinfo = dict(getattr(tf, "info", {}))
            k_c = (1 if side else 0) + (2 if up else 0)
            c_or_w = (np.ascontiguousarray(np.rot90(work, k_c)) if k_c else work) if work.ndim == 3 else None
            tables = finish_tables(tables_raw, g_tab, work.shape[:2], lines, side, up,
                                   reader=ocrp.read, pol=pol, code=code, ys_scale=view["ys_scale"], g_read=g_or_cached, color_or=c_or_w, second=sec_rd, rescore=resc_rd)

        if not tab_use_full and abs(view["ys_scale"] - 1.0) < 1e-3 and tables_raw:
            k_rot = (1 if side else 0) + (2 if up else 0)
            g_or_tab = g_tab if g_tab.ndim == 2 else cv2.cvtColor(g_tab, cv2.COLOR_BGR2GRAY)
            work_or = np.ascontiguousarray(np.rot90(work, k_rot)) if k_rot else work
            H_or, W_or = g_or_tab.shape[:2]
            for ti, rt in enumerate(tables_raw):
                if ti >= len(tables):
                    break
                bx0, by0, bx1, by1 = rt["box"]
                tw, th = float(bx1 - bx0), float(by1 - by0)
                rows_y = rt.get("rows") or []
                row_hs = [rows_y[i + 1] - rows_y[i] for i in range(len(rows_y) - 1)]
                med_rh = float(np.median(row_hs)) if row_hs else 0.0
                if rt["n_rows"] >= 4 and rt["n_cols"] >= 6 and tw / max(th, 1.0) >= 2.35 and 0.0 < med_rh < 26.0:
                    pad = 16
                    sx0 = max(0, int(math.floor(bx0)) - pad)
                    sy0 = max(0, int(math.floor(by0)) - pad)
                    sx1 = min(W_or, int(math.ceil(bx1)) + pad)
                    sy1 = min(H_or, int(math.ceil(by1)) + pad)
                    sw, sh = sx1 - sx0, sy1 - sy0
                    if sw >= 120 and sh >= 32:
                        ys_loc = float(np.clip(34.0 / max(med_rh, 10.0), 1.35, 1.75))
                        sh_up = max(32, int(round(sh * ys_loc)))
                        sub_bgr = cv2.resize(work_or[sy0:sy1, sx0:sx1], (sw, sh_up), interpolation=cv2.INTER_CUBIC)
                        sub_tab = cv2.resize(g_or_tab[sy0:sy1, sx0:sx1], (sw, sh_up), interpolation=cv2.INTER_CUBIC)
                        max_px_det = float(ocrp.det.limit) * (float(ocrp.det.limit) * 0.72)
                        loc_det_lim = int(min(4480, max(ocrp.det.limit, round(math.sqrt(max_px_det * sw / max(sh_up, 1))), round(min(sh_up, 1568) * sw / max(sh_up, 1)))))
                        max_px_tf = 1024.0 * (1024.0 * 0.72)
                        loc_tf_long = int(min(2880, max(1024, round(math.sqrt(max_px_tf * sw / max(sh_up, 1))))))
                        loc_raw = tf(sub_tab, long_side=loc_tf_long)
                        loc_info = {}
                        old_t = list(ocrp.t)
                        loc_lines = ocrp(sub_bgr, loc_info, seal=None, auto_view=False, det_limit_override=loc_det_lim)
                        loc_info.pop("_g_or", None)
                        ocrp.t = old_t
                        if not loc_info.get("side") and not loc_info.get("up"):
                            loc_tabs = TP.finish_tables_oriented(
                                loc_raw, sub_tab, sub_tab.shape[:2], loc_lines, False, False,
                                reader=ocrp.read, extra_lines=loc_lines, pol=pol, code=code, ys_scale=ys_loc, color_or=sub_bgr, second=sec_rd, rescore=resc_rd,
                            )
                            cands_loc = [lt for lt in loc_tabs if lt["n_cols"] >= rt["n_cols"] and lt["n_rows"] * lt["n_cols"] > rt["n_rows"] * rt["n_cols"]]
                            if cands_loc:
                                best_loc = max(cands_loc, key=lambda lt: lt["n_rows"] * lt["n_cols"])
                                def _unmap_loc(q_loc):
                                    pts = [[sx0 + float(p[0]), sy0 + float(p[1]) / ys_loc] for p in q_loc]
                                    return TP._rot(pts, (4 - k_rot) % 4, W_or, H_or).round(1).tolist()
                                best_loc["box"] = _unmap_loc(best_loc["box"])
                                for c in best_loc["cells"]:
                                    c["poly"] = _unmap_loc(c["poly"])
                                best_loc["csv"] = TP.to_csv(best_loc)
                                tables[ti] = best_loc
                                kept_lines = []
                                for o in lines:
                                    oq = TP._rot(o["box"], k_rot, work.shape[1], work.shape[0])
                                    cx, cy = float(oq[:, 0].mean()), float(oq[:, 1].mean())
                                    if not (bx0 - 4.0 <= cx <= bx1 + 4.0 and by0 - 4.0 <= cy <= by1 + 4.0):
                                        kept_lines.append(o)
                                for lo in loc_lines:
                                    lo["box"] = _unmap_loc(lo["box"])
                                    kept_lines.append(lo)
                                lines = kept_lines
        t_tab = time.time() - t1

    if view["is_active"]:
        p_only = dict(is_active=(view.get("h_inv") is not None), rx0=0, ry0=0, sx=1.0, sy=1.0,
                      orig_w=img.shape[1], orig_h=img.shape[0], h_inv=view.get("h_inv"))
        v_map = p_only if (tab_use_full and do_table and tf is not None) else view
        if v_map["is_active"]:
            for o in lines:
                o["box"] = map_quad_view(o["box"], v_map)
            for tb in tables:
                tb["box"] = map_quad_view(tb["box"], v_map)
                for c in tb["cells"]:
                    c["poly"] = map_quad_view(c["poly"], v_map)
        if info.get("dropped"):
            info["dropped"] = [map_quad_view(q, view) for q in info["dropped"]]
        if info.get("icons"):
            for ic in info["icons"]:
                ic["box"] = map_quad_view(ic["box"], view)
        if use_persp_seal and info.get("seals"):
            for s_item in info["seals"]:
                s_item["box"] = map_box_view(s_item["box"], p_only)
    # Only the field audit can restore a local cell from an archived spanning
    # detection. Keep normal page and demo output independent of this policy.
    if do_table and getattr(ocrp, "capture_evidence", False):
        from field_audit.evidence import reconcile_lines
        lines = reconcile_lines(lines, side)
    if info.get("icons") and lines:
        from checks import _filter_line_overlap_icons
        info["icons"] = _filter_line_overlap_icons(info["icons"], lines)
    return lines, info, tables, tinfo, t_ocr, t_tab


def demo_models_dict(ocrp, sealp, do_seal=True, do_table=False, table_model="models/t2/t2.onnx"):
    rel = lambda v: ", ".join(os.path.relpath(x, HERE).replace("\\", "/") for x in v) if isinstance(v, (list, tuple)) else (v and os.path.relpath(v, HERE).replace("\\", "/"))
    d = {k: rel(v) for k, v in ocrp.models.items() if v}
    if do_seal and sealp is not None:
        d["seal"] = rel(sealp.models)
    if do_table and table_model:
        d["table"] = table_model
    return d


def build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, workers, do_seal=True, do_table=False, table_model="models/t2/t2.onnx"):
    import cv2
    side, up = info.get("side", False), info.get("up", False)
    seals = info.get("seals", []); t_seal = info.get("t_seal", 0.0)
    ms = {"行の検出": ocrp.t[0], "切り抜き": ocrp.t[1], "向き・行確認": ocrp.t[2], "読み取り": ocrp.t[3], "抽出漏れ補完": ocrp.t[4], "補完・コード": ocrp.t[5], "文脈・字形検証": ocrp.t[6]}
    rot_k = (1 if side else 0) + (2 if up else 0)
    if rot_k == 0 or not lines:
        lines = reading_order(lines)
    else:
        H_p, W_p = img.shape[:2]
        tmp = [{"box": rot_pts(o["box"], rot_k, W_p, H_p).tolist(), "vert": o.get("vert", False), "_orig": o} for o in lines]
        lines = [x["_orig"] for x in reading_order(tmp)]
    for tb in tables:
        if "csv" not in tb:
            import table_pipe as TP
            tb["csv"] = TP.to_csv(tb)
    return _plain({
        "tables": tables, "table_info": tinfo, "w": img.shape[1], "h": img.shape[0], "lines": lines,
        "icons": info.get("icons", []),
        "side": side, "up": up, "profile": req, "route": {"picked": req, "mode": mode},
        "models_used": demo_models_dict(ocrp, sealp, do_seal=do_seal, do_table=do_table, table_model=table_model), "workers": workers,
        "seals": [{"box": o["box"], "score": o["score"], "level": o["level"], "p_seal": o.get("p_seal"), "sure": o.get("sure"),
                   "crop": png64(cv2.resize(o["crop"], (128, 128), interpolation=cv2.INTER_AREA)), "clean": png64(o["clean"])} for o in seals],
        "ms": {"OCR 合計": round(t_ocr * 1000), **{k: round(v * 1000) for k, v in ms.items()}, "押印 合計": round(t_seal * 1000), "表の構造": round(t_tab * 1000)},
    })


def _demo_worker(qi, qo, qr):
    try:
        os.chdir(HERE); sys.path.insert(0, HERE)
        import pin, cv2, numpy as np, domain
        from checks import OcrPlus, SealPlus
        pipes = {
            pn: OcrPlus("models/g4_clean/line_body.onnx", "models/d4_clean/det.onnx", "models/c2_clean/check.onnx",
                        threads=1, recover=True, second=("models/comp_clean/line_body.onnx" if pn in ("commercial", "commercial_int8") else None), second_skip=0.72, route=None, read_threads=1, par=False, batch_par=False, profile=domain.load(pn))
            for pn in ("commercial", "commercial_int8", "commercial_lite", "commercial_lite_int8")
        }
        sealp = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"], threads=1, profile=domain.use_match("commercial"))
        tf = None
        table_enabled = os.environ.get("OCR_ENABLE_TABLE", "1") != "0"
        w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        for p in pipes.values(): p(w)
        sealp(w)
        qr.put(("ready", os.getpid(), None))
    except Exception as e:
        qr.put(("ready", os.getpid(), repr(e)))
        return
    while True:
        job = qi.get()
        if job is None:
            break
        k, img_bytes, req, mode, wtag, ocr_only, do_seal, do_table, assist_ref, auto_apply = job
        try:
            img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("画像として読めませんでした")
            ocrp = pipes.get(req, pipes["commercial"])
            if ocr_only:
                t0 = time.time(); lines = reading_order(ocrp(img)); ms = round((time.time() - t0) * 1000)
                f = 1000 / max(img.shape[:2]); small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
                jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                qo.put((k, {"raw": "\n".join(o["text"] for o in lines), "jpg": jpg, "lines": len(lines), "ms": ms}, None))
            else:
                use_tab = bool(do_table and table_enabled)
                if use_tab and tf is None:
                    import table_pipe as TP
                    tf = TP.TableFinder("models/t2/t2.onnx", threads=1, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True)
                    tf(np.full((800, 600, 3), 255, np.uint8))
                lines, info, tables, tinfo, t_ocr, t_tab = run_ocr_and_tables(
                    img, ocrp, tf=tf if use_tab else None, sealp=sealp, do_seal=bool(do_seal), do_table=use_tab
                )
                result = build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, wtag, do_seal=bool(do_seal), do_table=use_tab)
                if assist_ref:
                    from demo_assist import attach
                    attach(result, img, assist_ref, dropped=info.get("dropped", ()), threads=1, auto_apply=auto_apply)
                qo.put((k, result, None))
        except Exception as e:
            qo.put((k, None, repr(e)))


class DemoPool:
    """デモアプリ向けの弾力的なマルチプロセス並列プール。"""

    def __init__(self, initial_workers=0, max_workers=12):
        self.max_workers = max(1, int(max_workers))
        self.ctx = mp.get_context("spawn")
        self.qi, self.qo, self.qr = self.ctx.Queue(), self.ctx.Queue(), self.ctx.Queue()
        self.ps = []; self.fut = {}; self.k = itertools.count()
        self.lock = threading.Lock(); self.spawn_lock = threading.Lock(); self._closed = False
        self.th = threading.Thread(target=self._collect, daemon=True); self.th.start()
        if initial_workers > 0:
            self.ensure(initial_workers)

    def _collect(self):
        while True:
            m = self.qo.get()
            if m is None:
                break
            k, r, err = m
            with self.lock:
                f = self.fut.pop(k, None)
            if f is not None:
                f.set_exception(RuntimeError(err)) if err else f.set_result(r)

    def ensure(self, n):
        n = max(1, min(int(n), self.max_workers))
        with self.spawn_lock:
            self.ps = [p for p in self.ps if p.is_alive()]
            need = n - len(self.ps)
            if need <= 0:
                return len(self.ps)
            new_ps = [self.ctx.Process(target=_demo_worker, args=(self.qi, self.qo, self.qr), daemon=True) for _ in range(need)]
            main = sys.modules.get("__main__"); hide = _demo_worker.__module__ != "__main__" and getattr(main, "__spec__", None) is None and hasattr(main, "__file__")
            if hide:
                mf = main.__file__; del main.__file__
            try:
                for p in new_ps:
                    p.start()
            finally:
                if hide:
                    main.__file__ = mf
            errs = []
            for _ in new_ps:
                m = self.qr.get()
                if m[2]:
                    errs.append(m[2])
            self.ps.extend(p for p in new_ps if p.is_alive())
            if errs:
                raise RuntimeError("読み取りのプロセスを始められませんでした: " + errs[0])
            return len(self.ps)

    def run_bounded(self, items, workers, req="commercial", mode="fixed", ocr_only=False, do_seal=True, do_table=True, assist_refs=None, auto_apply=True):
        import concurrent.futures as cf
        w = max(1, min(int(workers), self.max_workers))
        self.ensure(w)
        it = enumerate(items)
        inflight = {}

        def _push():
            idx, b = next(it)
            f = Future(); k = next(self.k)
            with self.lock:
                self.fut[k] = f
            ref = assist_refs[idx] if assist_refs else None
            self.qi.put((k, b, req, mode, w, ocr_only, bool(do_seal), bool(do_table), ref, auto_apply))
            inflight[f] = idx

        for _ in range(w):
            try:
                _push()
            except StopIteration:
                break
        while inflight:
            done, _ = cf.wait(inflight.keys(), return_when=cf.FIRST_COMPLETED)
            for f in done:
                idx = inflight.pop(f)
                try:
                    _push()
                except StopIteration:
                    pass
                try:
                    yield idx, f.result()
                except Exception as e:
                    yield idx, {"error": str(e)}

    def close(self):
        if self._closed:
            return
        self._closed = True
        for _ in self.ps:
            self.qi.put(None)
        for p in self.ps:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.qo.put(None)
        if getattr(self, "th", None):
            self.th.join(timeout=5)


# ---------- 段組ガター・4-in-1 認識型の再帰的 XY-Cut 読み順整列 ----------
def _leaf_row_order(sub):
    """単一段内の行整列: 移動平均ドリフトを排除し、縦組み列は右→左、横組みは上→下・左→右に整列する。"""
    if not sub:
        return []
    import numpy as np
    verts = [z for z in sub if z[8]]
    horiz = [z for z in sub if not z[8]]
    out = []
    if horiz:
        horiz = sorted(horiz, key=lambda z: z[5])
        tol = max(7.0, 0.38 * float(np.median([z[7] for z in horiz])))
        rows = []
        for z in horiz:
            x0, y0, x1, y1, xc, yc, w, h, _, o = z
            placed = False
            if rows:
                ryc, rh_min, ritems = rows[-1]
                # 同一X帯で上下に並ぶ密接2行を同一行へ誤結合しないガード
                x_ov = any(min(x1, rx1) - max(x0, rx0) > 0.45 * min(w, rx1 - rx0) for rx0, rx1, _ in ritems)
                lim = (0.18 * min(h, rh_min)) if x_ov else min(tol, 0.46 * min(h, rh_min))
                if abs(yc - ryc) <= lim:
                    ritems.append((x0, x1, o))
                    rows[-1][1] = min(rh_min, h)
                    placed = True
            if not placed:
                rows.append([yc, h, [(x0, x1, o)]])
        for _, _, ritems in rows:
            ritems.sort(key=lambda r: r[0])
            out.extend(r[2] for r in ritems)
    if verts:
        # 縦書き列は右から左へ並べる
        verts.sort(key=lambda z: (-z[4], z[1]))
        if not out:
            return [z[9] for z in verts]
        # 右側表題などの縦書きが上段にあれば先頭へ、それ以外は末尾へ配置
        v_right = [z[9] for z in verts if z[0] > max(h_z[2] for h_z in horiz) - 12.0]
        v_other = [z[9] for z in verts if z[9] not in v_right]
        out = v_right + out + v_other
    return out


def _find_col_gutters(sub, page_w, med_h):
    """垂直カラムガターを検出して左段→右段に分割する。単一表内の狭い数値列を縦割りしないよう列幅・散文幅ガードを設ける。"""
    if len(sub) < 4:
        return None
    horiz = [z for z in sub if not z[8]]
    if len(horiz) < 4:
        return None
    min_x = min(z[0] for z in sub)
    max_x = max(z[2] for z in sub)
    bw = max_x - min_x
    min_col_w = max(5.0 * med_h, 0.145 * page_w)
    if bw < 2.0 * min_col_w:
        return None
    min_gutter = max(1.65 * med_h, 0.020 * page_w)
    # pad_x による微小な枠はみ出しを 0.06*h 内側に縮めた投影区間で空きガターを探す
    ivs = sorted((z[0] + 0.06 * z[7], max(z[0] + 0.06 * z[7] + 1.0, z[2] - 0.06 * z[7])) for z in sub)
    merged = [list(ivs[0])]
    for a, b in ivs[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) < 2:
        return None
    cuts = []
    for i in range(len(merged) - 1):
        g0, g1 = merged[i][1], merged[i + 1][0]
        if g1 - g0 >= min_gutter:
            cuts.append(0.5 * (g0 + g1))
    if not cuts:
        return None
    bounds = [-1e9] + cuts + [1e9]
    cols = [[] for _ in range(len(bounds) - 1)]
    for z in sub:
        xc = z[4]
        for ci in range(len(cols)):
            if bounds[ci] <= xc < bounds[ci + 1]:
                cols[ci].append(z)
                break
    cols = [c for c in cols if c]
    if len(cols) < 2:
        return None
    prose_w = max(4.0 * med_h, 0.12 * page_w)
    for c in cols:
        cw = max(z[2] for z in c) - min(z[0] for z in c)
        max_lw = max(z[6] for z in c)
        if cw < min_col_w or max_lw < prose_w or len(c) < 2:
            return None
    return cols


def _split_y_bands(sub, min_gap, allow_spanning, bw, page_w):
    """全幅見出し/フッター行、または大きな水平ガター(4-in-1 上下境界やセクション間)で水平バンドに分割する。"""
    if len(sub) < 3:
        return None
    min_x = min(z[0] for z in sub)
    ordered = sorted(sub, key=lambda z: z[1])
    if allow_spanning and bw >= 0.45 * page_w:
        # 全幅見出し・フッター行の分離
        for idx, z in enumerate(ordered):
            if not z[8] and z[6] >= max(0.54 * bw, 0.42 * page_w):
                rel_l = (z[0] - min_x) / max(bw, 1.0)
                rel_r = (z[2] - min_x) / max(bw, 1.0)
                if rel_l <= 0.34 and rel_r >= 0.66:
                    # 他の行と実質的に Y 重複していない単独全幅行か確認
                    ov_other = any(k != idx and (min(z[3], ordered[k][3]) - max(z[1], ordered[k][1])) > 0.25 * min(z[7], ordered[k][7]) for k in range(len(ordered)))
                    if not ov_other:
                        top_b = [ordered[k] for k in range(len(ordered)) if k != idx and ordered[k][5] < z[1]]
                        bot_b = [ordered[k] for k in range(len(ordered)) if k != idx and ordered[k][5] >= z[1]]
                        res = [b for b in (top_b, [z], bot_b) if b]
                        if len(res) >= 2:
                            return res
    # 水平空きガター分割
    ivs = sorted((z[1] + 0.05 * z[7], max(z[1] + 0.05 * z[7] + 1.0, z[3] - 0.05 * z[7])) for z in ordered)
    merged = [list(ivs[0])]
    for a, b in ivs[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) < 2:
        return None
    cuts = [0.5 * (merged[i][1] + merged[i + 1][0]) for i in range(len(merged) - 1) if (merged[i + 1][0] - merged[i][1]) >= min_gap]
    if not cuts:
        return None
    bounds = [-1e9] + cuts + [1e9]
    bands = [[] for _ in range(len(bounds) - 1)]
    for z in ordered:
        yc = z[5]
        for bi in range(len(bands)):
            if bounds[bi] <= yc < bounds[bi + 1]:
                bands[bi].append(z)
                break
    bands = [b for b in bands if b]
    return bands if len(bands) >= 2 else None


def _xy_order(sub, page_w, depth=0):
    import numpy as np
    if len(sub) <= 1 or depth > 10:
        return _leaf_row_order(sub)
    horiz_h = [z[7] for z in sub if not z[8]]
    med_h = float(np.median(horiz_h if horiz_h else [z[6] for z in sub]))
    bw = max(z[2] for z in sub) - min(z[0] for z in sub)

    bands = _split_y_bands(sub, min_gap=2.25 * med_h, allow_spanning=True, bw=bw, page_w=page_w)
    if bands is not None:
        return [o for b in bands for o in _xy_order(b, page_w, depth + 1)]

    cols = _find_col_gutters(sub, page_w, med_h)
    if cols is not None:
        return [o for c in cols for o in _xy_order(c, page_w, depth + 1)]

    sub_bands = _split_y_bands(sub, min_gap=1.02 * med_h, allow_spanning=False, bw=bw, page_w=page_w)
    if sub_bands is not None:
        if any(_find_col_gutters(b, page_w, float(np.median([z[7] for z in b]))) is not None for b in sub_bands if len(b) >= 4):
            return [o for b in sub_bands for o in _xy_order(b, page_w, depth + 1)]

    return _leaf_row_order(sub)


def reading_order(lines):
    """再帰的 XY-Cut により全幅見出し・2段組/3段組・4-in-1・サイドバー・縦組みを認識して正しい読み順に整列する。"""
    if not lines:
        return []
    items = []
    max_x = 1.0
    for o in lines:
        xs = [float(p[0]) for p in o["box"]]; ys = [float(p[1]) for p in o["box"]]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        max_x = max(max_x, x1)
        is_v = bool(o.get("vert", False))
        items.append((x0, y0, x1, y1, 0.5 * (x0 + x1), 0.5 * (y0 + y1), max(1.0, x1 - x0), max(1.0, y1 - y0), is_v, o))
    page_w = max(max_x, max(z[2] for z in items) - min(z[0] for z in items))
    return _xy_order(items, page_w, depth=0)


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(name, default, conv=str, flag=False):
        if name not in a: return default
        k = a.index(name); a.pop(k); return True if flag else conv(a.pop(k))

    workers = opt("--workers", None, int); profile = opt("--profile", None); dpi = opt("--dpi", 150, int); seal = opt("--seal", False, flag=True); lite = opt("--lite", "")
    if len(a) < 2: sys.exit(__doc__)
    out = a[0]; os.makedirs(out, exist_ok=True); items = expand(a[1:], dpi); t0 = time.time(); pool = PagePool(workers, profile, lite, seal); t1 = time.time(); n_ok = 0; tot = 0.0; picked = {}
    print(f"{len(items)} ページを、同時に {pool.n} ページずつ読みます(準備 {t1 - t0:.1f} 秒)", flush=True)
    for (name, _), r in zip(items, pool.map([i for _, i in items])):
        if "error" in r: print(name, "読めませんでした:", r["error"], flush=True); continue
        lines = reading_order(r["lines"]); info = r["info"]; n_ok += 1; tot += r["sec"]; picked[(info.get("route") or {}).get("picked")] = picked.get((info.get("route") or {}).get("picked"), 0) + 1
        seals = [{k: o[k] for k in ("box", "score", "level", "p_seal", "sure") if k in o} for o in info.get("seals", [])]
        with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as fj:
            json.dump(_plain({"w": r["w"], "h": r["h"], "sec": round(r["sec"], 3), "lines": lines, "icons": info.get("icons", []), "quality": info.get("quality"), "side": info.get("side", False), "up": info.get("up", False), "dropped": info.get("dropped", []), "seals": seals, "route": info.get("route")}), fj, ensure_ascii=False)
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8") as ft:
            ft.write("\n".join(o["text"] for o in lines) + "\n")
    T = time.time() - t1; pool.close()
    print(f"{n_ok} / {len(items)} ページを読みました: {T:.1f} 秒 = {T / max(n_ok, 1):.2f} 秒/ページ({3600 * n_ok / max(T, 1e-9):.0f} ページ/時)。1 ページの待ちの平均 {tot / max(n_ok, 1):.2f} 秒" + ("。振り分け: " + "、".join(f"{k} {v} ページ" for k, v in sorted(picked.items()) if k) if any(picked) else ""), flush=True)
