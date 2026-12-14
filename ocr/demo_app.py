"""軽量 OCR(行の検出 + 読み取り)・押印・表を CPU で試す簡易デモ(100% 商用クリーン: commercial / lite 専用、画像・PDF・並列数選択対応)。
  commercial      : 教師モデル一式 (d4_clean / g4_clean / code_clean / rescore_clean / c2_clean / s3_clean / t2)
  commercial_lite : 軽量モデル一式 (g3f_clean_lite_p70 / code_clean / d4_clean / c2_clean / s3_clean / t2)
usage: python demo_app.py [PORT=8765] [PROFILE=commercial] [WORKERS=0] → http://localhost:8765"""
import base64, collections, glob, json, os, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import pin
import numpy as np, cv2, pymupdf
from checks import OcrPlus, SealPlus
import urllib.parse, urllib.request
import domain
import rel_demo as RD
from page_pool import DemoPool, detect_cpu_topology, finish_tables, demo_models_dict, build_demo_result, reading_order


PROFILES = ("commercial", "commercial_lite", "commercial_lite_int8")


def _norm_prof(name):
    if name in ("int8", "lite_int8", "lite-int8", "commercial_lite_int8"):
        return "commercial_lite_int8"
    if name in ("lite", "p70", "commercial_lite"):
        return "commercial_lite"
    return name if name in PROFILES else "commercial"


def _parse_cli(argv):
    pos = []; opts = {}
    flags = {"enable_table": None, "rust_server": None}
    i = 0
    while i < len(argv):
        if argv[i] in ("--port", "--profile", "--workers", "--rust-server") and i + 1 < len(argv):
            opts[argv[i][2:].replace("-", "_")] = argv[i + 1]; i += 2
        elif argv[i] == "--no-table":
            flags["enable_table"] = False; i += 1
        elif argv[i] == "--enable-table":
            flags["enable_table"] = True; i += 1
        else:
            pos.append(argv[i]); i += 1
    port = int(opts.get("port") or (pos[0] if len(pos) > 0 else 8765))
    prof = opts.get("profile") or (pos[1] if len(pos) > 1 else os.environ.get("OCR_PROFILE"))
    workers = int(opts.get("workers") or (pos[2] if len(pos) > 2 else os.environ.get("OCR_WORKERS", 0)))
    rust_url = opts.get("rust_server") or os.environ.get("OCR_RUST_URL") or None
    return port, prof, workers, flags["enable_table"], rust_url


_PORT, _arg, WORKERS, _CLI_TABLE, RUST_URL = _parse_cli(sys.argv[1:])
AUTO = False
PNAME = _norm_prof(_arg)
PROF = domain.use_match(PNAME)
TABLE_AVAILABLE = (os.environ.get("OCR_ENABLE_TABLE", "1") != "0") if _CLI_TABLE is None else bool(_CLI_TABLE)
if not TABLE_AVAILABLE:
    os.environ["OCR_ENABLE_TABLE"] = "0"
TABLE_DEFAULT = bool(TABLE_AVAILABLE and (PROF.get("table") or {}).get("enabled", False))
LITE = os.environ.get("LITE", "")
L, D = (f"models/g3f_clean_lite_{LITE}/line_body.onnx" if LITE else "models/g4_clean/line_body.onnx"), "models/d4_clean/det.onnx"
S1, S2 = "models/s1v4/s1.onnx", "models/s1v4/s2.onnx"
LOCK = threading.Lock()
_prof = lambda p: domain.without_models(p) if LITE else p
_relm = lambda v: ", ".join(os.path.relpath(x, HERE).replace("\\", "/") for x in v) if isinstance(v, (list, tuple)) else (v and os.path.relpath(v, HERE).replace("\\", "/"))
PHYS_CORES, LOGICAL_CPUS = detect_cpu_topology()
MAX_WORKERS = min(max(LOGICAL_CPUS, WORKERS, 4), 12)
DEFAULT_WORKERS = min(MAX_WORKERS, WORKERS if WORKERS > 0 else min(8, max(1, PHYS_CORES)))
PDF_DPI = 216
MAX_UPLOAD = 120 * 2 ** 20
_models = demo_models_dict
PP = DemoPool(initial_workers=WORKERS if WORKERS >= 2 else 0, max_workers=MAX_WORKERS) if not RUST_URL else None
_DOCS = collections.OrderedDict()
_DOC_LOCK = threading.Lock()
_DOC_BYTES = [0]
# 単発(in-process)推論時のスレッド配分:
# 物理6コア以上または物理4コア/8vCPU(SMT)環境では、バケット並列の main と単一スレッド画像処理中心の rec・軽量 seal をステージ間オーバーラップ(_SUB_PAR)させる。
_DET_TH = min(4, max(1, PHYS_CORES))
_ENV_PAR = os.environ.get("OCR_PAR", "1")
_SUB_PAR = (_ENV_PAR == "force") or ((_ENV_PAR != "0") and ((PHYS_CORES >= 6) or (PHYS_CORES >= 4 and LOGICAL_CPUS >= 8)))
_READ_TH = min(4, max(2, PHYS_CORES)) if (PHYS_CORES < 6) else (max(2, min(4, PHYS_CORES - 2)) if _SUB_PAR else _DET_TH)
_SEAL_TH = max(2, min(4, PHYS_CORES // 3)) if _SUB_PAR else _DET_TH
_TAB_TH = _DET_TH
_BATCH_PAR = _SUB_PAR and (PHYS_CORES >= 8)
_mk = lambda p: OcrPlus(L, D, "models/c2_clean/check.onnx", threads=_DET_TH, recover=True, second=("models/g1_clean/line_body.onnx" if p.get("name") == "commercial" else None), second_skip=0.72, route=None, read_threads=_READ_TH, par=_SUB_PAR, batch_par=_BATCH_PAR, profile=_prof(p))
SEALP = SealPlus(S1, S2, ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"], threads=_SEAL_TH, profile=PROF)
_TF = [None]; TF_LOCK = threading.Lock()


def _get_tf():
    if _TF[0] is not None:
        return _TF[0]
    with TF_LOCK:
        if _TF[0] is None:
            import table_pipe as TP
            m = (PROF.get("table") or {}).get("model") or "models/t2/t2.onnx"
            m = m if os.path.isabs(m) else os.path.join(HERE, m)
            tf = TP.TableFinder(m, threads=_TAB_TH, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True)
            tf(np.full((800, 600, 3), 255, np.uint8))
            _TF[0] = tf
    return _TF[0]


SAMPLES = sorted(glob.glob("try_final/*.jpg")) + sorted(glob.glob("demo_samples/*.jpg")) + sorted(glob.glob("demo_samples/*.png"))
_w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(_w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
SEALP(_w)
_PIPES = {}
if not RUST_URL:
    for _pn in PROFILES:
        _p = _mk(domain.load(_pn))
        _p(_w)
        _PIPES[_pn] = _p
OCRP = _PIPES.get(PNAME)
_SEALS = {"commercial": SEALP}


def _get_seal(name):
    return _SEALS["commercial"]


def _get_plus(name):
    rn = _norm_prof(name)
    return _PIPES[rn], _get_seal(rn)


POOL = ThreadPoolExecutor(4)


def timed(f, *a): t = time.time(); r = f(*a); return r, time.time() - t


def png64(a): return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _is_pdf(b):
    return bytes(b[:5]) == b"%PDF-"


def _render_pdf_bgr(pdf_bytes, page_idx, dpi=PDF_DPI):
    from page_pool import effective_pdf_dpi
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if page_idx < 0 or page_idx >= len(doc):
            raise ValueError(f"ページ範囲外: {page_idx + 1}/{len(doc)}")
        pg = doc[page_idx]; r = pg.rect
        eff_dpi = effective_pdf_dpi(r.width, r.height, dpi)
        pm = pg.get_pixmap(dpi=eff_dpi, alpha=False)
        arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3][:, :, ::-1]
        return np.ascontiguousarray(arr)


def _render_pdf_jpeg(pdf_bytes, page_idx, dpi=PDF_DPI):
    return cv2.imencode(".jpg", _render_pdf_bgr(pdf_bytes, page_idx, dpi=dpi), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def _evict_docs():
    while len(_DOCS) > 20 or _DOC_BYTES[0] > 250 * 2 ** 20:
        _, old = _DOCS.popitem(last=False)
        _DOC_BYTES[0] = max(0, _DOC_BYTES[0] - old["total_bytes"])


def _open_doc(body, name):
    name = (name or "upload").strip()[:120]
    if _is_pdf(body):
        with pymupdf.open(stream=body, filetype="pdf") as doc:
            if doc.needs_pass:
                return {"error": "パスワード保護された PDF には対応していません"}
            npages = len(doc)
            if npages <= 0:
                return {"error": "ページのない PDF です"}
        kind, cache = "pdf", {}
    else:
        if cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) is None:
            return {"error": "画像または PDF として読めませんでした(JPG・PNG・PDF に対応)"}
        npages, kind, cache = 1, "img", {0: body}
    did = uuid.uuid4().hex[:12]
    entry = {"kind": kind, "name": name, "pages": npages, "raw": body, "cache": cache, "total_bytes": len(body)}
    with _DOC_LOCK:
        _DOCS[did] = entry
        _DOC_BYTES[0] += len(body)
        _evict_docs()
    return {"doc_id": did, "pages": npages, "name": name, "kind": kind}


def _get_page_bytes(doc_id, page_idx):
    with _DOC_LOCK:
        entry = _DOCS.get(doc_id)
        if entry is None:
            raise KeyError("アップロード済みの文書が見つかりません(再度お試しください)")
        _DOCS.move_to_end(doc_id)
        if page_idx in entry["cache"]:
            return entry["cache"][page_idx]
        raw = entry["raw"]; kind = entry["kind"]
    if kind != "pdf":
        raise ValueError("無効なページ指定です")
    jpg = _render_pdf_jpeg(raw, page_idx)
    with _DOC_LOCK:
        if doc_id in _DOCS and page_idx not in _DOCS[doc_id]["cache"]:
            _DOCS[doc_id]["cache"][page_idx] = jpg
            _DOCS[doc_id]["total_bytes"] += len(jpg)
            _DOC_BYTES[0] += len(jpg)
            _evict_docs()
    return jpg


def _rust_run(data, req, do_seal, do_table, workers_tag=None):
    params = {"profile": req, "seal": int(do_seal), "table": int(do_table)}
    if workers_tag is not None:
        params["workers"] = int(workers_tag)
    qs = urllib.parse.urlencode(params)
    req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/run?{qs}", data=data, method="POST")
    with urllib.request.urlopen(req_obj, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run(data, pool=False, force=None, workers_tag=1, do_seal=True, do_table=False):
    """force: "commercial" / "commercial_lite" / "commercial_lite_int8"."""
    do_table = bool(do_table and TABLE_AVAILABLE)
    req = _norm_prof(force) if force else PNAME
    if RUST_URL:
        if _is_pdf(data):
            try:
                data = _render_pdf_jpeg(data, 0)
            except Exception as e:
                return {"error": f"PDF を開けませんでした: {e}"}
        try:
            return _rust_run(data, req, do_seal, do_table)
        except Exception as e:
            return {"error": f"Rust 推論サーバ呼び出しエラー: {e}"}
    if _is_pdf(data):
        try:
            img = _render_pdf_bgr(data, 0)
        except Exception as e:
            return {"error": f"PDF を開けませんでした: {e}"}
    else:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return {"error": "画像または PDF として読めませんでした(JPG・PNG・PDF に対応)"}
    from page_pool import run_ocr_and_tables
    tf_obj = _get_tf() if do_table else None
    mode = "forced" if (force and req != PNAME) else "fixed"
    with LOCK:
        ocrp, sealp = _get_plus(req)
        if tf_obj is not None:
            with TF_LOCK:
                lines, info, tables, tinfo, t_ocr, t_tab = run_ocr_and_tables(img, ocrp, tf=tf_obj, sealp=sealp, do_seal=do_seal, do_table=do_table)
        else:
            lines, info, tables, tinfo, t_ocr, t_tab = run_ocr_and_tables(img, ocrp, tf=None, sealp=sealp, do_seal=do_seal, do_table=False)
        return build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, workers_tag, do_seal=bool(do_seal), do_table=do_table)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/": self.send(open(os.path.join(HERE, "demo_app.html"), "rb").read(), "text/html; charset=utf-8")
        elif path == "/rel": self.send(open(os.path.join(HERE, "demo_rel.html"), "rb").read(), "text/html; charset=utf-8")
        elif path == "/rel/added": self.send(json.dumps(RD.added(), ensure_ascii=False).encode(), "application/json")
        elif path.startswith("/rel/img/"):
            b = RD.image(int(path.rsplit("/", 1)[1])); self.send(b, "image/jpeg") if b else self.send(b"", "text/plain", 404)
        elif path.startswith("/page/"):
            f = RD.F._resolve(os.path.join("cpages", "%04d.jpg" % int(path.rsplit("/", 1)[1]))); self.send(open(f, "rb").read(), "image/jpeg") if os.path.exists(f) else self.send(b"", "text/plain", 404)
        elif path.startswith("/doc/page/"):
            try:
                did, pidx = path[10:].split("/", 1)
                b = _get_page_bytes(did, int(pidx))
                self.send(b, "image/png" if b[:4] == b"\x89PNG" else "image/jpeg")
            except Exception:
                self.send(b"", "text/plain", 404)
        elif path == "/info":
            mods = {}
            if OCRP is not None:
                mods = _models(OCRP, SEALP, do_seal=True, do_table=TABLE_DEFAULT)
            elif RUST_URL:
                try:
                    with urllib.request.urlopen(f"{RUST_URL.rstrip('/')}/info", timeout=5) as resp:
                        ri = json.loads(resp.read().decode("utf-8"))
                        mods = ri.get("models") or {}
                except Exception:
                    mods = {}
            self.send(json.dumps({
                "profile": PNAME, "profiles": list(PROFILES), "workers": DEFAULT_WORKERS, "max_workers": MAX_WORKERS, "physical_cores": PHYS_CORES, "logical_cpus": LOGICAL_CPUS,
                "lite": LITE, "table_available": TABLE_AVAILABLE, "table_default": TABLE_DEFAULT,
                "engine": "rust" if RUST_URL else "python", "models": mods,
            }, ensure_ascii=False).encode(), "application/json")
        elif path == "/samples": self.send(json.dumps([os.path.basename(f) for f in SAMPLES]).encode(), "application/json")
        elif path.startswith("/sample/"):
            k = int(path.rsplit("/", 1)[1]); self.send(open(SAMPLES[k], "rb").read(), "image/jpeg") if 0 <= k < len(SAMPLES) else self.send(b"", "text/plain", 404)
        else: self.send(b"", "text/plain", 404)

    def do_POST(self):
        sp = urllib.parse.urlsplit(self.path); path = sp.path; qs = urllib.parse.parse_qs(sp.query)
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_UPLOAD:
            return self.send(json.dumps({"error": "120 MB を超えるファイルは扱えません"}).encode(), "application/json")
        body = self.rfile.read(n) if n > 0 else b""
        if path.startswith("/rel/"):
            try:
                if path == "/rel/query": q = json.loads(body.decode("utf-8")); out = RD.query(q.get("q", ""), q.get("scope", "all"))
                elif path == "/rel/clear": out = RD.clear()
                elif path == "/rel/add":
                    prof_q = (qs.get("profile") or [""])[0]; rn = _norm_prof(prof_q); doc_name = (qs.get("doc", [""])[0] or "追加した文書").strip()[:80]
                    w_req = max(1, min(int((qs.get("workers") or [DEFAULT_WORKERS])[0]), MAX_WORKERS))
                    if _is_pdf(body):
                        with pymupdf.open(stream=body, filetype="pdf") as doc:
                            if doc.needs_pass:
                                out = {"error": "パスワード保護された PDF には対応していません"}
                            elif len(doc) <= 0:
                                out = {"error": "ページのない PDF です"}
                            else:
                                npages = len(doc)
                                pg_jpgs = [_render_pdf_jpeg(body, k, dpi=150) for k in range(npages)]
                                res_by_k = {}
                                if RUST_URL:
                                    payload = json.dumps({
                                        "images_b64": [base64.b64encode(jb).decode("ascii") for jb in pg_jpgs],
                                        "profile": rn, "workers": w_req, "seal": False, "table": False,
                                    }).encode("utf-8")
                                    req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/batch_b64", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                                    with urllib.request.urlopen(req_obj, timeout=300) as resp:
                                        for raw_line in resp:
                                            s_ln = raw_line.decode("utf-8").strip()
                                            if not s_ln:
                                                continue
                                            item = json.loads(s_ln)
                                            k = int(item["k"]); r = item.get("r") or {}
                                            if "error" in r:
                                                res_by_k[k] = {"error": r["error"]}; continue
                                            jb = pg_jpgs[k]
                                            im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
                                            f = 1000 / max(im.shape[:2]); small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
                                            lines = r.get("lines") or []
                                            res_by_k[k] = {"raw": "\n".join(o["text"] for o in lines), "jpg": cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "lines": len(lines), "ms": (r.get("ms") or {}).get("OCR 合計", 0)}
                                elif w_req >= 2 and npages >= 2:
                                    for idx, res in PP.run_bounded(pg_jpgs, workers=w_req, req=rn, ocr_only=True):
                                        res_by_k[idx] = res
                                else:
                                    for k, jb in enumerate(pg_jpgs):
                                        im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
                                        t0 = time.time()
                                        with LOCK:
                                            lines = _get_plus(prof_q)[0](im)
                                        ms = round((time.time() - t0) * 1000)
                                        f = 1000 / max(im.shape[:2]); small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
                                        lines = reading_order(lines)
                                        res_by_k[k] = {"raw": "\n".join(o["text"] for o in lines), "jpg": cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "lines": len(lines), "ms": ms}
                                tot_l, tot_ms = 0, 0
                                for k in range(npages):
                                    rk = res_by_k[k]
                                    if "error" in rk:
                                        raise RuntimeError(rk["error"])
                                    out = RD.add(doc_name, rk["raw"], rk["jpg"], rk["lines"], rk["ms"])
                                    tot_l += rk["lines"]; tot_ms += rk["ms"]
                                out = {"ok": True, "doc": doc_name, "pages": npages, "pages_added": npages, "lines": tot_l, "ms": tot_ms}
                    else:
                        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                        if img is None: out = {"error": "画像または PDF として読めませんでした(JPG・PNG・PDF に対応)"}
                        else:
                            if RUST_URL:
                                r = _rust_run(body, _norm_prof(prof_q), do_seal=False, do_table=False)
                                ms = (r.get("ms") or {}).get("OCR 合計", 0)
                                lines = r.get("lines") or []
                            else:
                                t = time.time()
                                with LOCK:
                                    ocrp = _get_plus(prof_q)[0]
                                    lines = ocrp(img)
                                ms = round((time.time() - t) * 1000)
                                lines = reading_order(lines)
                            f = 1000 / max(img.shape[:2]); small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
                            out = RD.add(doc_name, "\n".join(o["text"] for o in lines), cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), len(lines), ms)
                            out["pages_added"] = 1
                else: return self.send(b"", "text/plain", 404)
            except Exception as e: out = {"error": f"処理中にエラーが起きました: {e}"}
            return self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")
        if path == "/doc/open":
            try: out = _open_doc(body, (qs.get("name") or ["upload"])[0])
            except Exception as e: out = {"error": f"ファイルを開けませんでした: {e}"}
            return self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")
        if path == "/batch":
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson; charset=utf-8"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            def _emit(obj):
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")); self.wfile.flush()
            try:
                q = json.loads(body.decode("utf-8")); jobs = q.get("jobs") or []
                req = _norm_prof(q.get("profile")); mode = "forced" if (q.get("profile") and req != PNAME) else "fixed"
                w_req = max(1, min(int(q.get("workers") or DEFAULT_WORKERS), MAX_WORKERS))
                do_seal = bool(q.get("seal", True)); do_table = bool(q.get("table", TABLE_DEFAULT) and TABLE_AVAILABLE)
                page_bytes = [_get_page_bytes(j["doc"], int(j["page"])) for j in jobs]
                if RUST_URL:
                    _emit({"status": "ready", "workers": w_req})
                    payload = json.dumps({
                        "images_b64": [base64.b64encode(pb).decode("ascii") for pb in page_bytes],
                        "profile": req, "workers": w_req, "seal": do_seal, "table": do_table,
                    }).encode("utf-8")
                    req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/batch_b64", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req_obj, timeout=300) as resp:
                        for raw_line in resp:
                            s = raw_line.decode("utf-8").strip()
                            if s:
                                self.wfile.write((s + "\n").encode("utf-8")); self.wfile.flush()
                elif w_req >= 2 and len(jobs) > 1:
                    PP.ensure(w_req); _emit({"status": "ready", "workers": w_req})
                    for idx, res in PP.run_bounded(page_bytes, workers=w_req, req=req, mode=mode, do_seal=do_seal, do_table=do_table):
                        _emit({"k": idx, "r": res})
                else:
                    _emit({"status": "ready", "workers": 1})
                    for k, pb in enumerate(page_bytes):
                        _emit({"k": k, "r": run(pb, force=req, workers_tag=1, do_seal=do_seal, do_table=do_table)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try: _emit({"error": f"一括処理中にエラーが起きました: {e}"})
                except Exception: pass
            return
        if path == "/run":
            try:
                prof_q = (qs.get("profile") or [None])[0]
                do_seal = (qs.get("seal") or ["1"])[0] not in ("0", "false", "False")
                do_table = (qs.get("table") or ["1" if TABLE_DEFAULT else "0"])[0] not in ("0", "false", "False")
                if "doc" in qs:
                    pidx = int((qs.get("page") or [0])[0])
                    body = _get_page_bytes(qs["doc"][0], pidx)
                out = run(body, "pool=1" in self.path, prof_q, workers_tag=1, do_seal=do_seal, do_table=do_table)
            except Exception as e:
                out = {"error": f"処理中にエラーが起きました: {e}"}
            return self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")
        return self.send(b"", "text/plain", 404)


if __name__ == "__main__":
    print(f"http://localhost:{_PORT} で待機中", flush=True); ThreadingHTTPServer(("127.0.0.1", _PORT), H).serve_forever()
