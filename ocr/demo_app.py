"""軽量 OCR(行の検出 + 読み取り)・押印・表を CPU で試す簡易デモ(100% 商用クリーン: commercial / lite 専用)。
  commercial      : 教師モデル一式 (d4_clean / g3f_clean / g1_clean / h1_clean / c2_clean / v4_clean / s3_clean)
  commercial_lite : p70 チャネル枝刈り+蒸留モデル一式 (g3f_clean_lite_p70 / g1_clean_lite_p70 / v4_clean_p70 等)
usage: python demo_app.py [PORT=8765] [PROFILE=commercial] [WORKERS=0] → http://localhost:8765"""
import base64, glob, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import pin
import numpy as np, cv2
from ocr_pipe import OcrPipe
from seal_pipe import SealPipe
from checks import OcrPlus, SealPlus
import urllib.parse
import domain
import rel_demo as RD
import table_pipe as TP


PROFILES = ("commercial", "commercial_lite")


def _norm_prof(name):
    if name in ("lite", "p70", "commercial_lite"):
        return "commercial_lite"
    return name if name in PROFILES else "commercial"


def _parse_cli(argv):
    pos = []; opts = {}
    i = 0
    while i < len(argv):
        if argv[i] in ("--port", "--profile", "--workers") and i + 1 < len(argv):
            opts[argv[i][2:]] = argv[i + 1]; i += 2
        else:
            pos.append(argv[i]); i += 1
    port = int(opts.get("port") or (pos[0] if len(pos) > 0 else 8765))
    prof = opts.get("profile") or (pos[1] if len(pos) > 1 else os.environ.get("OCR_PROFILE"))
    workers = int(opts.get("workers") or (pos[2] if len(pos) > 2 else os.environ.get("OCR_WORKERS", 0)))
    return port, prof, workers


_PORT, _arg, WORKERS = _parse_cli(sys.argv[1:])
AUTO = False
PNAME = _norm_prof(_arg)
PROF = domain.use_match(PNAME)
LITE = os.environ.get("LITE", "")
L, D = (f"models/g3f_clean_lite_{LITE}/line_body.onnx" if LITE else "models/g3f_clean/line_body.onnx"), "models/d4_clean/det.onnx"
L2 = f"models/g1_clean_lite_{LITE}/line_body.onnx" if LITE else "models/g1_clean/line_body.onnx"
S1, S2 = "models/s1v4/s1.onnx", "models/s1v4/s2.onnx"
LOCK = threading.Lock()
_prof = lambda p: domain.without_models(p) if LITE else p
_relm = lambda v: ", ".join(os.path.relpath(x, HERE).replace("\\", "/") for x in v) if isinstance(v, (list, tuple)) else (v and os.path.relpath(v, HERE).replace("\\", "/"))
_L0 = (PROF["read"]["models"].get("main") if (not LITE and (PROF["read"].get("models") or {}).get("main")) else L)
_D0 = (PROF["detect"].get("model") or D)
OCR = OcrPipe(_L0, _D0, threads=4); SEAL = SealPipe(S1, S2, threads=4); PP = None
if WORKERS > 0:
    from page_pool import PagePool
    PP = PagePool(WORKERS, PROF, LITE, seal=True)
_mk = lambda p: OcrPlus(L, D, "models/c2_clean/check.onnx", threads=4, second=L2, route=("models/v4_clean/ver.onnx", "models/h1_clean/line_body.onnx"), read_threads=2, batch_par=True, route_skip=0.99, profile=_prof(p))
SEALP = SealPlus(S1, S2, ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx"], threads=4, profile=PROF)
TF = TP.TableFinder("models/t2/t2.onnx", threads=2, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True); TF_LOCK = threading.Lock()
SAMPLES = sorted(glob.glob("try_final/*.jpg")) + sorted(glob.glob("demo_samples/*.jpg")) + sorted(glob.glob("demo_samples/*.png"))
_w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(_w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
OCR(_w); SEAL(_w); SEALP(_w); TF(_w)
_PIPES = {}
for _pn in PROFILES:
    _p = _mk(domain.load(_pn))
    _p(_w)
    _PIPES[_pn] = _p
OCRP = _PIPES[PNAME]
_SEALS = {"commercial": SEALP}
_BASIC = {(_L0, _D0): OCR}


def _get_seal(name):
    return _SEALS["commercial"]


def _get_plus(name):
    rn = _norm_prof(name)
    return _PIPES[rn], _get_seal(rn)


def _get_basic(name):
    rn = _norm_prof(name)
    pr = domain.load(rn)
    l0 = pr["read"]["models"].get("main") if (not LITE and (pr["read"].get("models") or {}).get("main")) else L
    d0 = pr["detect"].get("model") or D
    if (l0, d0) not in _BASIC:
        p = OcrPipe(l0, d0, threads=4)
        p(_w)
        _BASIC[(l0, d0)] = p
    return _BASIC[(l0, d0)], SEAL, l0, d0


POOL = ThreadPoolExecutor(4)


def timed(f, *a): t = time.time(); r = f(*a); return r, time.time() - t


def png64(a): return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _rot_pts(pts, k, W, H):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k % 4): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def _finish_tables(tables, g_tab, shape, lines, side, up):
    k = (1 if side else 0) + (2 if up else 0); H, W = shape; h2, w2 = g_tab.shape[:2]
    back = lambda q: _rot_pts(q, (4 - k) % 4, w2, h2).round(1).tolist()
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    ol = sorted(({"box": _rot_pts(o["box"], k, W, H).tolist(), "text": o["text"]} for o in lines), key=lambda o: (min(p[1] for p in o["box"]), min(p[0] for p in o["box"])))
    grids = TP.assign(tables, ol); out = []
    for t, gr in zip(tables, grids):
        cells = [{"r0": c[0], "c0": c[1], "r1": c[2], "c1": c[3], "poly": back(c[8] if len(c) > 8 else rect(*c[4:8])), "text": gr["grid"][c[0]][c[1]]} for c in t["cells"]]
        out.append({"box": back(t.get("quad") or rect(*t["box"])), "n_rows": t["n_rows"], "n_cols": t["n_cols"], "cells": cells, "grid": gr["grid"], "ruled": bool(t.get("ruled"))})
    return out


def run(data, plus, pool=False, force=None):
    """force: "commercial" または "commercial_lite" ("lite")。"""
    t0 = time.time(); img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return {"error": "画像として読めませんでした(JPG・PNG に対応。PDF は画像にしてから入れてください)"}
    t_dec = time.time() - t0; info = {}
    req = _norm_prof(force) if force else PNAME
    pooled = bool(plus and PP and pool and req == PNAME)
    tab_state = [None, None]; models_used = None
    if pooled:
        t = time.time(); r = PP.submit(data).result(); t_ocr = time.time() - t; lines, info, T = r["lines"], r["info"], r["t"]; seals = info["seals"]; t_seal = info["t_seal"]
        ms = {"行の検出": T[0], "切り抜き": T[1], "行の確認": T[2], "読み取り": T[3], "抽出漏れの確認": T[4], "2 人目の読み": T[5], "振り分けと読み直し": T[6]}
        p_used, s_used = _get_plus(req)
        models_used = {**{k: _relm(v) for k, v in p_used.models.items()}, "seal": _relm(s_used.models)}
    elif plus:
      def _on_orient(side, up):
          def _tf_job():
              t1 = time.time()
              with TF_LOCK: res = TF.oriented(img, side, up); ti = dict(getattr(TF, "info", {}))
              return res[0], res[1], ti, time.time() - t1
          tab_state[1] = (bool(side), bool(up)); tab_state[0] = POOL.submit(_tf_job)
      with LOCK:
        ocrp, sealp = _get_plus(req)
        ocrp.t = [0.0] * 7; sealp.pipe.t = [0.0, 0.0]; t = time.time(); lines = ocrp(img, info, seal=sealp, on_orient=_on_orient); t_ocr = time.time() - t; seals = info["seals"]; t_seal = info["t_seal"]
        ms = {"行の検出": ocrp.t[0], "切り抜き": ocrp.t[1], "行の確認": ocrp.t[2], "読み取り": ocrp.t[3], "抽出漏れの確認": ocrp.t[4], "2 人目の読み": ocrp.t[5], "振り分けと読み直し": ocrp.t[6]}
        models_used = {**{k: _relm(v) for k, v in ocrp.models.items()}, "seal": _relm(sealp.models)}
    else:
      with LOCK:
        ocr0, seal0, l0_p, d0_p = _get_basic(req)
        ocr0.t = [0.0, 0.0, 0.0]; t = time.time(); lines = ocr0(img); t_ocr = time.time() - t; seal0.t = [0.0, 0.0]; t = time.time(); seals = seal0(img); t_seal = time.time() - t; ms = {"行の検出": ocr0.t[0], "切り抜き": ocr0.t[1], "読み取り": ocr0.t[2]}
        models_used = {"main": _relm(l0_p), "det": _relm(d0_p), "seal": _relm([S1, S2])}
    lines = sorted(lines, key=lambda o: (round(min(p[1] for p in o["box"]) / 12), min(p[0] for p in o["box"])))
    route = {"picked": req, "mode": "forced" if (force and req != PNAME) else "fixed"}
    side, up = info.get("side", False), info.get("up", False)
    if tab_state[0] is not None and tab_state[1] == (bool(side), bool(up)):
        tables_raw, g_tab, tinfo, t_tab = tab_state[0].result()
        t_a = time.time(); tables = _finish_tables(tables_raw, g_tab, img.shape[:2], lines, side, up); t_tab += time.time() - t_a
    else:
        if tab_state[0] is not None: tab_state[0].result()
        t = time.time()
        with TF_LOCK: tables = TP.extract(TF, img, lines, side, up); tinfo = dict(getattr(TF, "info", {}))
        t_tab = time.time() - t
    for tb in tables: tb["csv"] = TP.to_csv(tb)
    return {"tables": tables, "table_info": tinfo, "w": img.shape[1], "h": img.shape[0], "plus": plus, "lines": lines, "dropped": info.get("dropped", []), "side": info.get("side", False), "up": info.get("up", False), "quality": info.get("quality"), "profile": req, "route": route, "models_used": models_used, "workers": WORKERS if pooled else 0,
            "seals": [{"box": o["box"], "score": o["score"], "level": o["level"], "p_seal": o.get("p_seal"), "sure": o.get("sure"), "crop": png64(cv2.resize(o["crop"], (128, 128), interpolation=cv2.INTER_AREA)), "clean": png64(o["clean"])} for o in seals],
            "ms": {"OCR 合計": round(t_ocr * 1000), **{k: round(v * 1000) for k, v in ms.items()}, "押印 合計": round(t_seal * 1000), "表の構造": round(t_tab * 1000)}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/": self.send(open(os.path.join(HERE, "demo_app.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path == "/rel": self.send(open(os.path.join(HERE, "demo_rel.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path == "/rel/added": self.send(json.dumps(RD.added(), ensure_ascii=False).encode(), "application/json")
        elif self.path.startswith("/rel/img/"):
            b = RD.image(int(self.path.rsplit("/", 1)[1])); self.send(b, "image/jpeg") if b else self.send(b"", "text/plain", 404)
        elif self.path.startswith("/page/"):
            f = RD.F._resolve(os.path.join("cpages", "%04d.jpg" % int(self.path.rsplit("/", 1)[1]))); self.send(open(f, "rb").read(), "image/jpeg") if os.path.exists(f) else self.send(b"", "text/plain", 404)
        elif self.path == "/info":
            self.send(json.dumps({"profile": PNAME, "profiles": list(PROFILES), "workers": WORKERS, "lite": LITE, "models": {**{k: _relm(v) for k, v in OCRP.models.items()}, "seal": _relm(SEALP.models)}}, ensure_ascii=False).encode(), "application/json")
        elif self.path == "/samples": self.send(json.dumps([os.path.basename(f) for f in SAMPLES]).encode(), "application/json")
        elif self.path.startswith("/sample/"):
            k = int(self.path.rsplit("/", 1)[1]); self.send(open(SAMPLES[k], "rb").read(), "image/jpeg") if 0 <= k < len(SAMPLES) else self.send(b"", "text/plain", 404)
        else: self.send(b"", "text/plain", 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if self.path.startswith("/rel/"):
            body = self.rfile.read(n) if n <= 40 * 2 ** 20 else b""
            try:
                if self.path == "/rel/query": q = json.loads(body.decode("utf-8")); out = RD.query(q.get("q", ""), q.get("scope", "all"))
                elif self.path == "/rel/clear": out = RD.clear()
                elif self.path.startswith("/rel/add"):
                    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR); q = urllib.parse.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
                    if img is None: out = {"error": "画像として読めませんでした(JPG・PNG に対応。PDF は画像にしてから入れてください)"}
                    else:
                        prof_q = (q.get("profile") or [""])[0]; t = time.time()
                        with LOCK:
                            ocrp = _get_plus(prof_q)[0]
                            lines = ocrp(img)
                        ms = round((time.time() - t) * 1000); f = 1000 / max(img.shape[:2]); small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
                        lines = sorted(lines, key=lambda o: (round(min(p[1] for p in o["box"]) / 12), min(p[0] for p in o["box"]))); out = RD.add((q.get("doc", [""])[0] or "追加した文書").strip()[:80], "\n".join(o["text"] for o in lines), cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), len(lines), ms)
                else: return self.send(b"", "text/plain", 404)
            except Exception as e: out = {"error": f"処理中にエラーが起きました: {e}"}
            return self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")
        if not self.path.startswith("/run"): return self.send(b"", "text/plain", 404)
        if n > 40 * 2 ** 20: return self.send(json.dumps({"error": "40 MB を超える画像は扱えません"}).encode(), "application/json")
        try: out = run(self.rfile.read(n), "plus=0" not in self.path, "pool=1" in self.path, (urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("profile") or [None])[0])
        except Exception as e: out = {"error": f"処理中にエラーが起きました: {e}"}
        self.send(json.dumps(out, ensure_ascii=False).encode(), "application/json")


if __name__ == "__main__":
    print(f"http://localhost:{_PORT} で待機中", flush=True); ThreadingHTTPServer(("127.0.0.1", _PORT), H).serve_forever()
