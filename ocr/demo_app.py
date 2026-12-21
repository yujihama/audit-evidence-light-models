"""軽量 OCR(行の検出 + 読み取り)・押印・表を CPU で試す簡易デモ(100% 商用クリーン: commercial / lite 専用、画像・PDF・並列数選択対応)。
  commercial      : 高精度モデル一式 (d4_clean / g4_clean_qat_int8 / comp_clean v2 3,497字 / code_clean / rescore_clean v2 / c2_clean / s3_clean / t2)
  commercial_int8 : 全段INT8 高精度・高速モデル一式 (d4_clean / g4_clean_qat_int8_full / comp_clean_int8 1.37MB / code_clean / rescore_clean v2 / c2_clean / s3_clean / t2)
  commercial_lite : 軽量モデル一式 (g3f_clean_lite_p70 / code_clean / d4_clean_lite / c2_clean / s3_clean / t2)
usage: python demo_app.py [PORT=8765] [PROFILE=commercial] [WORKERS=0] → http://localhost:8765"""
import base64, collections, glob, json, os, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import pin
import numpy as np, cv2
import demo_fields as DF
import demo_assist as DA
from checks import OcrPlus, SealPlus
import urllib.parse, urllib.request
import domain
from page_pool import DemoPool, detect_cpu_topology, finish_tables, demo_models_dict, build_demo_result, reading_order


PROFILES = ("commercial", "commercial_int8", "commercial_lite", "commercial_lite_int8")


def _norm_prof(name):
    if name in ("full_int8", "full-int8", "com_int8", "com-int8", "commercial-int8", "commercial_int8"):
        return "commercial_int8"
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# Optional Rust backend: no environment proxy, URL credentials or forwarding of a document.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
if RUST_URL:
    _target = urllib.parse.urlsplit(RUST_URL)
    if (_target.scheme not in ("http", "https") or _target.hostname not in ("127.0.0.1", "localhost", "::1")
            or _target.username is not None or _target.query or _target.fragment):
        raise ValueError("デモの Rust OCR 接続先はローカルホストに限ります")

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
FIELDS = DF.FieldDemo(threads=min(4, max(1, PHYS_CORES)), allow_comparison=TABLE_AVAILABLE)
_models = demo_models_dict
# Spawned children run page_pool._demo_worker and must not create another pool.
PP = (DemoPool(initial_workers=WORKERS if WORKERS >= 2 else 0, max_workers=MAX_WORKERS)
      if not RUST_URL and __name__ != "__mp_main__" else None)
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
_mk = lambda p: OcrPlus(L, D, "models/c2_clean/check.onnx", threads=_DET_TH, recover=True, second=("models/comp_clean/line_body.onnx" if p.get("name") in ("commercial", "commercial_int8") else None), second_skip=0.72, route=None, read_threads=_READ_TH, par=_SUB_PAR, batch_par=_BATCH_PAR, profile=_prof(p))
SEALP = None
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


SAMPLES = sorted(glob.glob("try_final/*.jpg")) + sorted(glob.glob("demo_samples/*.jpg")) + sorted(glob.glob("demo_samples/*.png")) + [str(p) for p in DA.SAMPLES if p.is_file()]
_w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(_w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
_PIPES = {}


def _get_plus(name):
    """Called under LOCK in the server. Do not open page models for a field-only request."""
    global SEALP
    rn = _norm_prof(name)
    if rn not in _PIPES:
        pipe = _mk(domain.load(rn))
        pipe(_w)
        _PIPES[rn] = pipe
    if SEALP is None:
        SEALP = SealPlus(S1, S2, ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx", "models/s3_clean_border/s3.onnx"], threads=_SEAL_TH, profile=PROF)
        SEALP(_w)
    return _PIPES[rn], SEALP


# The benchmark scripts import the module and select profiles directly from _PIPES.
if not RUST_URL and __name__ not in ("__main__", "__mp_main__"):
    for _pn in PROFILES:
        _get_plus(_pn)
OCRP = _PIPES.get(PNAME)


POOL = ThreadPoolExecutor(4)


def timed(f, *a): t = time.time(); r = f(*a); return r, time.time() - t


def png64(a): return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _is_pdf(b):
    return bytes(b[:5]) == b"%PDF-"


def _render_pdf_bgr(pdf_bytes, page_idx, dpi=PDF_DPI):
    return DF.render(pdf_bytes, page_idx, dpi)


def _render_pdf_jpeg(pdf_bytes, page_idx, dpi=PDF_DPI):
    return cv2.imencode(".jpg", _render_pdf_bgr(pdf_bytes, page_idx, dpi=dpi), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def _evict_docs():
    # Rendered pages can be recreated. Do not discard a large PDF's original while viewing it.
    for doc in _DOCS.values():
        if _DOC_BYTES[0] <= 250 * 2 ** 20:
            break
        if doc["kind"] == "pdf":
            while doc["cache"] and _DOC_BYTES[0] > 250 * 2 ** 20:
                old = doc["cache"].pop(next(iter(doc["cache"])))
                doc["total_bytes"] -= len(old)
                _DOC_BYTES[0] -= len(old)
    while len(_DOCS) > 20 or _DOC_BYTES[0] > 250 * 2 ** 20:
        _, old = _DOCS.popitem(last=False)
        _DOC_BYTES[0] = max(0, _DOC_BYTES[0] - old["total_bytes"])


def _open_doc(body, name, *, example=None):
    name = (name or "upload").strip()[:120]
    if _is_pdf(body):
        npages = DF.pdf_count(body)
        kind, cache = "pdf", {}
    else:
        if cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) is None:
            return {"error": "画像または PDF として読めませんでした(JPG・PNG・PDF に対応)"}
        npages, kind, cache = 1, "img", {0: body}
    did = uuid.uuid4().hex[:12]
    entry = {"kind": kind, "name": name, "pages": npages, "raw": body, "cache": cache, "total_bytes": len(body)}
    entry["example"] = example
    entry["digest"] = DA.reference(body)[0]
    with _DOC_LOCK:
        _DOCS[did] = entry
        _DOC_BYTES[0] += len(body)
        _evict_docs()
    return _doc_info(did, entry)


def _doc_info(did, entry):
    return dict(doc_id=did, pages=entry["pages"], name=entry["name"], kind=entry["kind"],
                example=entry["example"], comparison_available=FIELDS.allow_comparison, max_fields=DF.MAX_FIELDS)


def _document(did):
    with _DOC_LOCK:
        if not isinstance(did, str) or did not in _DOCS:
            raise KeyError("文書の表示期限が切れました。もう一度ファイルを選んでください")
        _DOCS.move_to_end(did)
        return _DOCS[did]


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
    raster = DF.preview(raw, page_idx, PDF_DPI)
    with _DOC_LOCK:
        if doc_id in _DOCS and page_idx not in _DOCS[doc_id]["cache"]:
            _DOCS[doc_id]["cache"][page_idx] = raster
            _DOCS[doc_id]["total_bytes"] += len(raster)
            _DOC_BYTES[0] += len(raster)
            _evict_docs()
    return raster


def _pixels(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _raster(data):
    # Preserve the OpenCV grid even when browser and Rust obey different EXIF orientation rules.
    if data.startswith(b"\x89PNG") and b"eXIf" not in data:
        return data
    return cv2.imencode(".png", _pixels(data), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def _rust_run(data, req, do_seal, do_table, workers_tag=None):
    params = {"profile": req, "seal": int(do_seal), "table": int(do_table)}
    if workers_tag is not None:
        params["workers"] = int(workers_tag)
    qs = urllib.parse.urlencode(params)
    req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/run?{qs}", data=data, method="POST")
    with _LOCAL.open(req_obj, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run(data, pool=False, force=None, workers_tag=1, do_seal=True, do_table=False, *, assist=False, source_ref=None, auto_apply=True):
    """force: "commercial" / "commercial_int8" / "commercial_lite" / "commercial_lite_int8"."""
    do_table = bool(do_table and TABLE_AVAILABLE)
    req = _norm_prof(force) if force else PNAME
    ref = (source_ref or DA.reference(data)) if assist else None
    if RUST_URL:
        if _is_pdf(data):
            try:
                data = DF.preview(data, 0, PDF_DPI)
            except Exception as e:
                return {"error": f"PDF を開けませんでした: {e}"}
        try:
            # Use the displayed pixels for both modes. The Rust decoder alone
            # ignores EXIF orientation and may decode JPEG differently.
            raster = _raster(data)
            result = _rust_run(raster, req, do_seal, do_table)
            return DA.attach(result, _pixels(raster), ref, threads=_DET_TH, auto_apply=auto_apply) if assist else result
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
        result = build_demo_result(img, lines, info, tables, tinfo, t_ocr, t_tab, ocrp, sealp, req, mode, workers_tag, do_seal=bool(do_seal), do_table=do_table)
    return DA.attach(result, img, ref, dropped=info.get("dropped", ()), threads=_DET_TH, auto_apply=auto_apply)


class H(BaseHTTPRequestHandler):
    assets = {
        "/": ("demo_app.html", "text/html"),
        "/demo.css": ("demo_app.css", "text/css"),
        "/demo.js": ("demo_app.js", "text/javascript"),
        "/demo_output.mjs": ("demo_output.mjs", "text/javascript"),
        "/fields": ("demo_fields.html", "text/html"),
        "/fields.css": ("demo_fields.css", "text/css"),
        "/fields.js": ("demo_fields.js", "text/javascript"),
        "/rel": ("demo_rel.html", "text/html"),
    }

    def log_message(self, *a): pass

    def send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def _field_request(self, path, body=None):
        try:
            if body is None and path.startswith("/fields/page/"):
                did, idx = path[len("/fields/page/"):].split("/", 1)
                return self.send(DF.preview(_document(did)["raw"], int(idx), PDF_DPI), "image/png")
            if body is None and path.startswith("/fields/doc/"):
                did = path[len("/fields/doc/"):]
                result = _doc_info(did, _document(did))
            elif body is not None and path.startswith("/fields/example/"):
                key = path[len("/fields/example/"):]
                raw, spec = DF.sample(key)
                result = _open_doc(raw, key + ".png", example=dict(name=key, definition=spec))
            elif body is not None and path == "/fields/read":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON 形式の欄定義が必要です")
                q = json.loads(body.decode("utf-8"))
                if not isinstance(q, dict) or type(q.get("page")) is not int:
                    raise ValueError("文書とページを指定してください")
                result = FIELDS.read(_document(q.get("doc"))["raw"], q, PDF_DPI)
            else:
                return self.send(b"", "text/plain", 404)
            data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        except KeyError as e:
            return self.send(json.dumps({"error": str(e.args[0])}).encode(), "application/json", 404)
        except (ValueError, RecursionError) as e:
            return self.send(json.dumps({"error": str(e)}).encode(), "application/json", 400)
        except Exception as e:
            print("Field OCR failed:", type(e).__name__, str(e), file=sys.stderr, flush=True)
            return self.send(json.dumps({"error": "指定欄を読み取れませんでした。文書とモデルを確認してください"}).encode(), "application/json", 500)
        self.send(data, "application/json")

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path in self.assets:
            name, mime = self.assets[path]
            return self.send((Path(HERE) / name).read_bytes(), mime + "; charset=utf-8")
        if path.startswith("/fields/"):
            return self._field_request(path)
        if path.startswith(("/rel/", "/page/")):
            import rel_demo as RD
        if path == "/rel/added": self.send(json.dumps(RD.added(), ensure_ascii=False).encode(), "application/json")
        elif path.startswith("/rel/img/"):
            b = RD.image(int(path.rsplit("/", 1)[1])); self.send(b, "image/jpeg") if b else self.send(b"", "text/plain", 404)
        elif path.startswith("/page/"):
            f = RD.F._resolve(os.path.join("cpages", "%04d.jpg" % int(path.rsplit("/", 1)[1]))); self.send(open(f, "rb").read(), "image/jpeg") if os.path.exists(f) else self.send(b"", "text/plain", 404)
        elif path.startswith("/doc/page/"):
            try:
                did, pidx = path[10:].split("/", 1)
                b = _get_page_bytes(did, int(pidx))
                self.send(_raster(b), "image/png")
            except Exception:
                self.send(b"", "text/plain", 404)
        elif path == "/info":
            mods = {}
            if not RUST_URL:
                with LOCK:
                    ocrp, sealp = _get_plus(PNAME)
                    mods = _models(ocrp, sealp, do_seal=True, do_table=TABLE_DEFAULT)
            else:
                try:
                    with _LOCAL.open(f"{RUST_URL.rstrip('/')}/info", timeout=5) as resp:
                        ri = json.loads(resp.read().decode("utf-8"))
                        mods = ri.get("models") or {}
                except Exception:
                    mods = {}
            self.send(json.dumps({
                "profile": PNAME, "profiles": list(PROFILES), "workers": DEFAULT_WORKERS, "max_workers": MAX_WORKERS, "physical_cores": PHYS_CORES, "logical_cpus": LOGICAL_CPUS,
                "lite": LITE, "table_available": TABLE_AVAILABLE, "table_default": TABLE_DEFAULT, "assist_default": True, "auto_apply_default": True,
                "engine": "rust" if RUST_URL else "python", "models": mods,
            }, ensure_ascii=False).encode(), "application/json")
        elif path == "/samples": self.send(json.dumps([os.path.basename(f) for f in SAMPLES]).encode(), "application/json")
        elif path.startswith("/sample/"):
            key = path.rsplit("/", 1)[1]
            if key.isdecimal() and len(key) <= 6 and int(key) < len(SAMPLES):
                sample = Path(SAMPLES[int(key)])
                return self.send(sample.read_bytes(), "image/png" if sample.suffix == ".png" else "image/jpeg")
            self.send(b"", "text/plain", 404)
        else: self.send(b"", "text/plain", 404)

    def do_POST(self):
        sp = urllib.parse.urlsplit(self.path); path = sp.path; qs = urllib.parse.parse_qs(sp.query)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n < 0:
                raise ValueError
        except ValueError:
            return self.send(json.dumps({"error": "データの長さが不正です"}).encode(), "application/json", 400)
        if n > MAX_UPLOAD:
            return self.send(json.dumps({"error": "120 MB を超えるファイルは扱えません"}).encode(), "application/json")
        if path.startswith("/fields/") and n > DF.MAX_JSON:
            # Closing a socket with an unread body can discard the error response on Windows.
            while n:
                chunk = self.rfile.read(min(n, 65536))
                if not chunk:
                    break
                n -= len(chunk)
            return self.send(json.dumps({"error": "欄定義が大きすぎます"}).encode(), "application/json", 413)
        body = self.rfile.read(n) if n > 0 else b""
        if path.startswith("/fields/"):
            return self._field_request(path, body)
        if path.startswith("/rel/"):
            import rel_demo as RD
            try:
                if path == "/rel/query": q = json.loads(body.decode("utf-8")); out = RD.query(q.get("q", ""), q.get("scope", "all"))
                elif path == "/rel/clear": out = RD.clear()
                elif path == "/rel/add":
                    prof_q = (qs.get("profile") or [""])[0]; rn = _norm_prof(prof_q); doc_name = (qs.get("doc", [""])[0] or "追加した文書").strip()[:80]
                    w_req = max(1, min(int((qs.get("workers") or [DEFAULT_WORKERS])[0]), MAX_WORKERS))
                    if _is_pdf(body):
                        npages = DF.pdf_count(body)
                        pg_jpgs = [_render_pdf_jpeg(body, k, dpi=150) for k in range(npages)]
                        res_by_k = {}
                        if RUST_URL:
                            payload = json.dumps({
                                "images_b64": [base64.b64encode(jb).decode("ascii") for jb in pg_jpgs],
                                "profile": rn, "workers": w_req, "seal": False, "table": False,
                            }).encode("utf-8")
                            req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/batch_b64", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                            with _LOCAL.open(req_obj, timeout=300) as resp:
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
                assist = q.get("assist", True) not in (0, "0", "false", "False")
                auto_apply = q.get("auto_apply", True) in (True, 1, "1", "true", "True")
                refs = [(_document(j["doc"])["digest"], int(j["page"])) if assist else None for j in jobs]
                page_bytes = (_get_page_bytes(j["doc"], int(j["page"])) for j in jobs)
                if RUST_URL:
                    _emit({"status": "ready", "workers": w_req})
                    page_bytes = [_raster(pb) for pb in page_bytes]
                    payload = json.dumps({
                        "images_b64": [base64.b64encode(pb).decode("ascii") for pb in page_bytes],
                        "profile": req, "workers": w_req, "seal": do_seal, "table": do_table,
                    }).encode("utf-8")
                    req_obj = urllib.request.Request(f"{RUST_URL.rstrip('/')}/batch_b64", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                    with _LOCAL.open(req_obj, timeout=300) as resp:
                        for raw_line in resp:
                            s = raw_line.decode("utf-8").strip()
                            if s:
                                msg = json.loads(s)
                                if assist and "r" in msg:
                                    idx = msg["k"]
                                    DA.attach(msg["r"], _pixels(page_bytes[idx]), refs[idx], threads=1, auto_apply=auto_apply)
                                _emit(msg)
                elif w_req >= 2 and len(jobs) > 1:
                    w_req = min(w_req, len(jobs))
                    PP.ensure(w_req); _emit({"status": "ready", "workers": w_req})
                    for idx, res in PP.run_bounded(page_bytes, workers=w_req, req=req, mode=mode, do_seal=do_seal, do_table=do_table, assist_refs=refs, auto_apply=auto_apply):
                        _emit({"k": idx, "r": res})
                else:
                    _emit({"status": "ready", "workers": 1})
                    for k, pb in enumerate(page_bytes):
                        _emit({"k": k, "r": run(pb, force=req, workers_tag=1, do_seal=do_seal, do_table=do_table, assist=assist, source_ref=refs[k], auto_apply=auto_apply)})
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
                assist = (qs.get("assist") or ["1"])[0] not in ("0", "false", "False")
                flags = urllib.parse.parse_qs(sp.query, keep_blank_values=True).get("auto_apply", ["1"])
                auto_apply = len(flags) == 1 and flags[0] in ("1", "true", "True")
                ref = None
                if "doc" in qs:
                    pidx = int((qs.get("page") or [0])[0])
                    ref = (_document(qs["doc"][0])["digest"], pidx)
                    body = _get_page_bytes(qs["doc"][0], pidx)
                out = run(body, "pool=1" in self.path, prof_q, workers_tag=1, do_seal=do_seal, do_table=do_table, assist=assist, source_ref=ref, auto_apply=auto_apply)
            except Exception as e:
                out = {"error": f"処理中にエラーが起きました: {e}"}
            return self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")
        return self.send(b"", "text/plain", 404)


if __name__ == "__main__":
    print(f"http://localhost:{_PORT} で待機中", flush=True); ThreadingHTTPServer(("127.0.0.1", _PORT), H).serve_forever()
