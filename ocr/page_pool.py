"""ページを並べて読む: 読み取り(と押印)を N 個のプロセスに持たせ、ページを同時に N 枚読む。
  1 ページずつ 4 スレッドで読むより、1 スレッドのプロセスを並べる方が、同じ CPU で多くのページを読める(1 ページの中には並べられない計算があるため)。
  読みは 1 ページずつ読むときと同じ(プロセスごとに同じモデル・同じ決めごとで読むだけ)。メモリはプロセス 1 つあたり general で約 1 GB、audit で約 0.6 GB。
  部品として:
      from page_pool import PagePool
      with PagePool(workers=3, profile="general") as pool:
          for r in pool.map(["a.png", "b.jpg", ("doc.pdf", 0, 150)]): print(r["sec"], len(r["lines"]))   # 入れた順に返る
      入れられるもの: 画像の配列(BGR)、画像ファイルの中身(bytes)、画像ファイルのパス、(PDF のパス, ページ番号(0 始まり), dpi)。
      返るもの: {"lines": 行の一覧(OcrPlus と同じ), "info": 向き・苦手の目安・押印など, "w", "h", "sec": 読むのにかかった秒, "t": 段ごとの秒}。
  まとめ読みの道具として:
      python page_pool.py OUT_DIR 入力… [--workers 3] [--profile general] [--dpi 150] [--seal] [--lite p60]
      --profile auto: ページごとに、小さい字のかたまりの割合と、ノイズ検知モデルの見積もりで audit か general を選んで読む(ノイズが多く小さい字のかたまりも多いページは、両方で読んで、general の方が自信のある字が 1 割以上多いときだけ general。auto_profile.py。管理簿 7-27 節・7-28 節・7-29 節)。どちらで読んだかは、結果の info["route"](.json では "route")に入る。
        プロセスごとに audit 用と general 用の読み取りを両方持つ(読んでいないときのメモリが、プロセス 1 つあたり約 0.17 GB。読むときに増える量は、選ばれた決めごとのもの)。
      入力 = 画像(JPG・PNG など)、PDF、フォルダ(中の画像と PDF)。ページごとに OUT_DIR/<名前>.json(行の枠・文字・自信・要確認)と <名前>.txt(読んだ文)を書く。
  workers を指定しなければ、CPU のコア数と 3 の小さい方(メモリ 8 GB の PC で general が収まる数)。メモリに余裕があれば 4 以上にしてよい。"""
import collections, itertools, json, os, sys, threading, time
import multiprocessing as mp
from concurrent.futures import Future
HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def default_workers(): return max(1, min(os.cpu_count() or 1, 3))


def build(profile=None, lite="", seal=False, threads=1, reroute=True):
    """1 プロセスぶんの読み取り(と押印)。モデルの組み合わせは簡易アプリ(demo_app.py)と同じ(general では、プロファイルが決めた行検出・読み手に置き換わる)。threads=1 では段の並列・束の並列を使わない(プロセスを並べるので要らない)。reroute=False なら 2 人目・振り分け・読み直しを使わない。"""
    from checks import OcrPlus, SealPlus
    import domain, auto_profile
    if auto_profile.is_auto(profile):   # ページごとに audit / general を選ぶ(押印の決めごとは、どちらも同じなので audit のもの)
        return auto_profile.AutoPlus(lambda p: build(p, lite, False, threads, reroute=reroute)[0], threads=threads), (build("audit", lite, True, threads, reroute=reroute)[1] if seal else None)
    pr = domain.without_models(profile) if lite else profile   # 軽い読み手を指定したときは、プロファイルが決めた読み手ではなく、そちらを使う
    many = threads > 1
    if not reroute:
        L = f"models/g3f_clean_lite_{lite}/line_body.onnx" if lite and os.path.exists(f"models/g3f_clean_lite_{lite}") else "models/g4_clean/line_body.onnx"
        ocr = OcrPlus(L, "models/d4_clean/det.onnx", "models/c2_clean/check.onnx", threads=threads, recover=True, second=None, route=None, read_threads=max(1, threads // 2), par=many, batch_par=many, profile=pr)
        return ocr, (SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"], threads=threads, profile=profile) if seal else None)
    L = f"models/g3f_lite_{lite}/line_body.onnx" if lite and os.path.exists(f"models/g3f_lite_{lite}") else "models/g3f_sp/line_body.onnx"; L2 = f"models/g1_lite_{lite}/line_body.onnx" if lite else "models/g1_sp/line_body.onnx"
    ocr = OcrPlus(L, "models/d4/det.onnx", "models/c2/check.onnx", threads=threads, second=L2, route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), read_threads=max(1, threads // 2), par=many, batch_par=many, route_skip=0.99, profile=pr)
    return ocr, (SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=threads, profile=profile) if seal else None)


_PDF = [None, None, None]


def load(item):
    """入れられたもの → 画像の配列(BGR)"""
    import cv2, numpy as np
    if isinstance(item, np.ndarray): return item
    if isinstance(item, (bytes, bytearray)): img = cv2.imdecode(np.frombuffer(item, np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(item, str): img = cv2.imdecode(np.fromfile(item, np.uint8), cv2.IMREAD_COLOR)   # 日本語のパスでも読めるように、ファイルを読んでから画像にする
    else:
        import pymupdf
        f, k, dpi = item; mt = os.path.getmtime(f)
        if _PDF[0] != f or _PDF[1] != mt:
            if _PDF[2] is not None: _PDF[2].close()
            _PDF[0], _PDF[1], _PDF[2] = f, mt, pymupdf.open(f)
        pm = _PDF[2][k].get_pixmap(dpi=dpi, alpha=False); img = np.ascontiguousarray(np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3][:, :, ::-1])
    if img is None: raise ValueError("画像として読めませんでした")
    return img


def _worker(cfg, qi, qo):
    try:
        os.chdir(HERE); sys.path.insert(0, HERE)
        import pin, cv2, numpy as np
        ocr, seal = build(**cfg); w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)   # 初回だけ遅いので先に 1 回動かす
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
        """workers: 同時に読むページの数(プロセスの数)。threads: 1 プロセスのスレッド数(ふつうは 1)。profile・lite・seal・reroute: build() と同じ。"""
        self.n = workers or default_workers(); ctx = mp.get_context("spawn"); self.qi, self.qo = ctx.Queue(), ctx.Queue(); self.fut = {}; self.k = itertools.count(); self.lock = threading.Lock()
        self.ps = [ctx.Process(target=_worker, args=(dict(profile=profile, lite=lite, seal=seal, threads=threads, reroute=reroute), self.qi, self.qo), daemon=True) for _ in range(self.n)]
        main = sys.modules.get("__main__"); hide = _worker.__module__ != "__main__" and getattr(main, "__spec__", None) is None and hasattr(main, "__file__")   # 子プロセスが、呼び出し元のスクリプト(例: demo_app.py)を頭から読み直さないようにする(読み直すと、そこでまたモデルを読み、プロセスを作ってしまう)
        if hide: mf = main.__file__; del main.__file__
        try:
            for p in self.ps: p.start()
        finally:
            if hide: main.__file__ = mf
        for _ in self.ps:   # 全プロセスがモデルを読み終えるまで待つ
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
        """1 ページを頼む → Future(result() で結果。読めなければ例外)。kw は読み取りにそのまま渡す(profile="auto" のときの force="audit" など)"""
        f = Future(); k = next(self.k)
        with self.lock: self.fut[k] = f
        self.qi.put((k, item, kw)); return f

    def map(self, items):
        """ページの一覧を読み、入れた順に結果を返す(読めなかったページは {"error": 理由})"""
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
    """入力(画像・PDF・フォルダ)→ [(名前, PagePool に入れるもの)]"""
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
    """JSON に書ける形にする(numpy の数・配列をふつうの数・リストに)"""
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


def finish_tables(tables, g_tab, shape, lines, side, up, reader=None, pol="median", code=None, ys_scale=1.0, g_read=None):
    import table_pipe as TP
    return TP.finish_tables_oriented(tables, g_tab, shape, lines, side, up, reader=reader, extra_lines=lines, pol=pol, code=code, ys_scale=ys_scale, g_read=g_read)


def run_ocr_and_tables(img, ocrp, tf=None, sealp=None, do_seal=True, do_table=True):
    """ActiveView と混在ページ局所縦補正(M2-local)を含む Python 共通 OCR・押印・表抽出パス。"""
    import math, cv2, numpy as np
    from ocr_pipe import prepare_active_view, map_quad_view
    import table_pipe as TP

    ocrp.t = [0.0] * 7
    if sealp is not None:
        sealp.pipe.t = [0.0, 0.0]
    info = {}
    base_tf_long = tf.long if tf is not None else 1024
    view = prepare_active_view(img, getattr(ocrp, "pol", "median"), ocrp.det.limit, base_tf_long)
    work = view["work_bgr"]

    t0 = time.time()
    lines = ocrp(work, info, seal=sealp if do_seal else None, auto_view=False,
                 det_limit_override=view["det_limit"], seal_bgr=img)
    t_ocr = time.time() - t0
    g_or_cached = info.pop("_g_or", None)
    side, up = bool(info.get("side", False)), bool(info.get("up", False))
    pol = getattr(ocrp, "pol", "median")
    code = getattr(ocrp, "code", None)

    tables, tinfo, t_tab = [], {}, 0.0
    if do_table and tf is not None:
        t1 = time.time()
        tables_raw, g_tab = tf.oriented(work, side, up, long_side=view["tf_long"])
        tinfo = dict(getattr(tf, "info", {}))
        tables = finish_tables(tables_raw, g_tab, work.shape[:2], lines, side, up,
                               reader=ocrp.read, pol=pol, code=code, ys_scale=view["ys_scale"], g_read=g_or_cached)

        # Mixed-page local squashed-table refinement (M2-local)
        if abs(view["ys_scale"] - 1.0) < 1e-3 and tables_raw:
            k_rot = (1 if side else 0) + (2 if up else 0)
            g_or_tab = g_tab if g_tab.ndim == 2 else cv2.cvtColor(g_tab, cv2.COLOR_BGR2GRAY)
            work_or = np.ascontiguousarray(np.rot90(work, k_rot)) if k_rot else work
            H_or, W_or = g_or_tab.shape[:2]
            for ti, rt in enumerate(tables_raw):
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
                        loc_det_lim = int(min(2240, max(ocrp.det.limit, round(math.sqrt(max_px_det * sw / max(sh_up, 1))))))
                        max_px_tf = 1024.0 * (1024.0 * 0.72)
                        loc_tf_long = int(min(1920, max(1024, round(math.sqrt(max_px_tf * sw / max(sh_up, 1))))))
                        loc_raw = tf(sub_tab, long_side=loc_tf_long)
                        loc_info = {}
                        old_t = list(ocrp.t)
                        loc_lines = ocrp(sub_bgr, loc_info, seal=None, auto_view=False, det_limit_override=loc_det_lim)
                        loc_g_or = loc_info.pop("_g_or", None)
                        ocrp.t = old_t
                        # Local region is already upright; only keep if OCR stayed unrotated
                        if not loc_info.get("side") and not loc_info.get("up"):
                            loc_tabs = TP.finish_tables_oriented(
                                loc_raw, sub_tab, sub_tab.shape[:2], loc_lines, False, False,
                                reader=ocrp.read, extra_lines=loc_lines, pol=pol, code=code, ys_scale=ys_loc,
                            )
                            cands_loc = [lt for lt in loc_tabs if lt["n_cols"] >= rt["n_cols"]]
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
        for o in lines:
            o["box"] = map_quad_view(o["box"], view)
        if info.get("dropped"):
            info["dropped"] = [map_quad_view(q, view) for q in info["dropped"]]
        for tb in tables:
            tb["box"] = map_quad_view(tb["box"], view)
            for c in tb["cells"]:
                c["poly"] = map_quad_view(c["poly"], view)
    return lines, info, tables, tinfo, t_ocr, t_tab


def demo_models_dict(ocrp, sealp, do_seal=True, do_table=False, table_model="models/t2/t2.onnx"):
    rel = lambda v: ", ".join(os.path.relpath(x, HERE).replace("\\", "/") for x in v) if isinstance(v, (list, tuple)) else (v and os.path.relpath(v, HERE).replace("\\", "/"))
    d = {k: rel(v) for k, v in ocrp.models.items() if v}
    if do_seal and sealp is not None:
        d["seal"] = rel(sealp.models)
    if do_table and table_model:
        d["table"] = table_model
    return d


def build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, workers, do_seal=True, do_table=False):
    import cv2
    side, up = info.get("side", False), info.get("up", False)
    seals = info.get("seals", []); t_seal = info.get("t_seal", 0.0)
    ms = {"行の検出": ocrp.t[0], "切り抜き": ocrp.t[1], "向き・行確認": ocrp.t[2], "読み取り": ocrp.t[3], "抽出漏れ補完": ocrp.t[4]}
    lines = reading_order(lines)
    for tb in tables:
        if "csv" not in tb:
            import table_pipe as TP
            tb["csv"] = TP.to_csv(tb)
    return _plain({
        "tables": tables, "table_info": tinfo, "w": img.shape[1], "h": img.shape[0], "lines": lines,
        "side": side, "up": up, "profile": req, "route": {"picked": req, "mode": mode},
        "models_used": demo_models_dict(ocrp, sealp, do_seal=do_seal, do_table=do_table), "workers": workers,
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
                        threads=1, recover=True, second=None, route=None, read_threads=1, par=False, batch_par=False, profile=domain.load(pn))
            for pn in ("commercial", "commercial_lite", "commercial_lite_int8")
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
        k, img_bytes, req, mode, wtag, ocr_only, do_seal, do_table = job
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
                qo.put((k, build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, wtag, do_seal=bool(do_seal), do_table=use_tab), None))
        except Exception as e:
            qo.put((k, None, repr(e)))


class DemoPool:
    """デモアプリ向けの弾力的なマルチプロセス並列プール(commercial / lite 両方保持し、必要なワーカー数だけオンデマンド起動)。"""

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

    def run_bounded(self, items, workers, req="commercial", mode="fixed", ocr_only=False, do_seal=True, do_table=True):
        """同時に最大 workers 個まで投入し、完了した順に (index, result_dict) を返す。"""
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
            self.qi.put((k, b, req, mode, w, ocr_only, bool(do_seal), bool(do_table)))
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


def reading_order(lines):
    """行の中心 Y 座標で行まとまりを作り、上から下・同じ行は左から右へ並べる。"""
    if not lines:
        return []
    import numpy as np
    items = []
    for o in lines:
        xs = [p[0] for p in o["box"]]; ys = [p[1] for p in o["box"]]
        y0, y1 = min(ys), max(ys)
        items.append((0.5 * (y0 + y1), max(1.0, y1 - y0), min(xs), o))
    items.sort(key=lambda z: z[0])
    tol = max(8.0, 0.42 * float(np.median([z[1] for z in items])))
    rows = []
    for yc, h, x0, o in items:
        if not rows or abs(yc - rows[-1][0]) > min(tol, 0.50 * min(h, rows[-1][1])):
            rows.append([yc, h, [(x0, o)]])
        else:
            n = len(rows[-1][2])
            rows[-1][0] = (rows[-1][0] * n + yc) / (n + 1)
            rows[-1][1] = min(rows[-1][1], h)
            rows[-1][2].append((x0, o))
    out = []
    for _, _, ritems in rows:
        ritems.sort(key=lambda z: z[0])
        out.extend(o for _, o in ritems)
    return out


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
            json.dump(_plain({"w": r["w"], "h": r["h"], "sec": round(r["sec"], 3), "lines": lines, "quality": info.get("quality"), "side": info.get("side", False), "up": info.get("up", False), "dropped": info.get("dropped", []), "seals": seals, "route": info.get("route")}), fj, ensure_ascii=False)
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8") as ft:
            ft.write("\n".join(o["text"] for o in lines) + "\n")
    T = time.time() - t1; pool.close()
    print(f"{n_ok} / {len(items)} ページを読みました: {T:.1f} 秒 = {T / max(n_ok, 1):.2f} 秒/ページ({3600 * n_ok / max(T, 1e-9):.0f} ページ/時)。1 ページの待ちの平均 {tot / max(n_ok, 1):.2f} 秒" + ("。振り分け: " + "、".join(f"{k} {v} ページ" for k, v in sorted(picked.items()) if k) if any(picked) else ""), flush=True)
