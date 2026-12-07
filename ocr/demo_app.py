"""軽量 OCR(行の検出 + 汎用の読み取り)と押印の切り出しを、手元で試すための簡易アプリ(標準ライブラリだけの小さな Web サーバ。CPU で動く)。
  「専門の確認役」あり(既定): 行の確認 c2(字か・向き・手書きか・文字の種類)、抽出漏れの読み足し、2 人目の読み手 g1(要確認の印)、読めていない行の振り分け v3 → 読みにくい行の専門の読み手 h1、
    押印は ページを正しい向きにしてから 探す s1v4(長辺 1320)→ 印影だけにする s2 → 確かめる s3d と s3f の平均(checks.OcrPlus / SealPlus)。互いを待たない段は並列に動かす。
  なし: 検出 d4 + 読み取り g3f と、押印 s1v4 + s2 だけ(ocr_pipe.OcrPipe / seal_pipe.SealPipe)。
  使っている部品の一覧と成績は model_registry.md(7 章)。
  表の構造: t2(表の領域・行と列の区切りの地図)+ 画像の罫線での確かめ・ページの傾き直し → OCR の行をセルに入れる(table_pipe.py)。
  関連判定の画面(/rel): 自由な文のクエリから、関連する文書とページを推定する(rel_demo.py。クエリを分けるモデル qsplit → 関連判定 r2。対象は検証データ C の 425 ページ)。
  分野ごとの決めごと(domain.py のプロファイル)は 2 つ目の引数か環境変数 OCR_PROFILE で選ぶ(既定 audit = 証跡向け。general = 証跡以外の業務文書向け)。画面には、ページごとの「苦手の目安」も出す。
    auto を渡すと、ページごとに audit か general を選んで読む(auto_profile.py。小さい字のかたまりの割合が 0.2 以上なら general。ノイズの多いページ(ノイズ検知モデル models/n1/noise.onnx の見積もりが 40 本以上)は、割合が 0.2 未満なら audit、0.2 以上なら両方で読んで、general の方が自信をもって読めた字が 1 割以上多いときだけ general。管理簿 7-27 節・7-28 節・7-29 節)。画面に、どちらで読んだかと、測った割合・ノイズの見積もりを出す。
    画面の「決めごと」のボタンで、選ばずに audit か general で読み直して比べられる。audit 用と general 用の読み取りを両方持つ(読んでいないときのメモリが、並べて読むプロセス 1 つあたり約 0.17 GB。読むときに増える量は、選ばれた決めごとのもの)。
    audit・general に固定して起動したときも、測った割合と「自動ならどちらか」は画面に出す(読むのは固定した方)。
  ページを並べて読む(3 つ目の引数か環境変数 OCR_WORKERS=3 など): 読み取りと押印を、その数のプロセスにも持たせる(page_pool.py)。画面の「まとめて読む」で入れた複数のページだけ、そちらで同時に読む。読みは 1 ページずつのときと同じ。メモリはプロセス 1 つあたり general で約 1 GB。0(既定)= 今までどおり 1 ページずつ。
    1 ページだけ読むとき(画像を選ぶ・見本・ドロップ・貼り付け)は、並べて読む設定でも、今までどおりこのプロセスの 4 スレッドで読む(1 スレッドのプロセスに回すと、1 ページの待ちが 3 倍ほどに延びるため)。
usage: python demo_app.py [PORT=8765] [PROFILE=audit] [WORKERS=0]   (または --profile commercial 等) → ブラウザで http://localhost:8765 を開き、ページ画像(JPG / PNG)を入れる。画像は外部に送らない。"""
import base64, glob, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import pin
import numpy as np, cv2
from ocr_pipe import OcrPipe
from seal_pipe import SealPipe
from checks import OcrPlus, SealPlus
import urllib.parse
import domain
import auto_profile as AP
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


_PORT, _arg, WORKERS = _parse_cli(sys.argv[1:]); AUTO = AP.is_auto(_arg)   # auto: ページごとに audit / general を選ぶ
if AUTO: os.environ["OCR_PROFILE"] = "audit"   # 押印・苦手の目安・関連判定の書き方は、audit と general で同じなので、audit のものを使う
PROF = domain.use_match("audit" if AUTO else _arg)   # 分野ごとの決めごと。関連判定の書き方の決めごとも、ここで切り替える(rel_demo を読み込む前に)
PNAME = "auto" if AUTO else PROF["name"]
PROFILES = ("audit", "general", "commercial", "commercial_lite")
import rel_demo as RD
import threading
import table_pipe as TP
LITE = os.environ.get("LITE", "")   # 軽い読み手(生徒)を使うとき: LITE=p70 のように、models/g3f_lite_<名前>・models/g1_lite_<名前> の名前を書く(管理簿 7-16)。空なら今までどおり
L, D = (f"models/g3f_lite_{LITE}/line_body.onnx" if LITE else "models/g3f_sp/line_body.onnx"), "models/d4/det.onnx";   # 読み手は「空白のコマを飛ばす」版(読みは全コマ計算の版と同じ。CPU が少ない)
L2 = f"models/g1_lite_{LITE}/line_body.onnx" if LITE else "models/g1_sp/line_body.onnx"
S1, S2 = "models/s1v4/s1.onnx", "models/s1v4/s2.onnx"
LOCK = threading.Lock()   # WORKERS > 0: 「まとめて読む」のページを、別のプロセス WORKERS 個で同時に読む(page_pool.py)
_prof = lambda p: domain.without_models(p) if LITE else p   # LITE を指定したときは、プロファイルが決めた読み手(read.models)ではなく、指定の軽い読み手を使う
_relm = lambda v: ", ".join(os.path.relpath(x, HERE).replace("\\", "/") for x in v) if isinstance(v, (list, tuple)) else (v and os.path.relpath(v, HERE).replace("\\", "/"))
_L0 = (PROF["read"]["models"].get("main") if (not AUTO and not LITE and (PROF["read"].get("models") or {}).get("main")) else L)
_D0 = (PROF["detect"].get("model") if (not AUTO and PROF["detect"].get("model")) else D)
OCR = OcrPipe(_L0, _D0, threads=4); SEAL = SealPipe(S1, S2, threads=4); PP = None
if WORKERS > 0:
    from page_pool import PagePool
    PP = PagePool(WORKERS, "auto" if AUTO else PROF, LITE, seal=True)
_mk = lambda p: OcrPlus(L, D, "models/c2/check.onnx", threads=4, second=L2, route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), read_threads=2, batch_par=True, route_skip=0.99, profile=_prof(p))
OCRP = AP.AutoPlus(_mk) if AUTO else _mk(PROF); SEALP = SealPlus(S1, S2, ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=4, profile=PROF)   # 2 人の読みが一致し、自信の最小が 0.99 以上の行は振り分けの採点を省く(管理簿 7-15)
TF = TP.TableFinder("models/t2/t2.onnx", threads=2, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True); TF_LOCK = threading.Lock()   # 表の構造 t2 + 罫線のまとまりで表を分ける読み方(管理簿 7-23、7-24)
SAMPLES = sorted(glob.glob("try_final/*.jpg")) + sorted(glob.glob("demo_samples/*.jpg")) + sorted(glob.glob("demo_samples/*.png"))
_w = np.full((800, 600, 3), 255, np.uint8); cv2.putText(_w, "warm up 123", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3); OCR(_w); SEAL(_w); [OCRP(_w, force=n) for n in AP.NAMES] if AUTO else OCRP(_w); SEALP(_w); TF(_w)   # 初回だけ遅いので先に 1 回動かす
_PIPES = {"audit": OCRP.pipes[0], "general": OCRP.pipes[1]} if AUTO else {PNAME: OCRP}
_SEALS = ({"audit": SEALP, "general": SEALP} if (AUTO or PNAME in ("audit", "general")) else {"commercial": SEALP} if PNAME.startswith("commercial") else {PNAME: SEALP})
_BASIC = {(_L0, _D0): OCR}
_AUTO = [OCRP if AUTO else None]


def _get_seal(name):
    key = "audit" if name in ("audit", "general", "auto") else "commercial" if name.startswith("commercial") else name
    if key in _SEALS:
        return _SEALS[key]
    pr = domain.load("audit" if key == "audit" else key)
    sp = SealPlus(S1, S2, ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=4, profile=pr)
    sp(_w)
    _SEALS[key] = sp
    if key == "audit":
        _SEALS["general"] = sp
    return sp


def _get_plus(name):
    if name == "auto":
        if _AUTO[0] is None:
            _AUTO[0] = AP.AutoPlus(lambda n: _get_plus(n)[0])
        return _AUTO[0], _get_seal("audit")
    if name not in _PIPES:
        p = _mk(domain.load(name))
        p(_w)
        _PIPES[name] = p
    return _PIPES[name], _get_seal(name)


def _get_basic(name):
    pr = domain.load("audit" if name == "auto" else name)
    l0 = pr["read"]["models"].get("main") if (not LITE and (pr["read"].get("models") or {}).get("main")) else L
    d0 = pr["detect"].get("model") or D
    if (l0, d0) not in _BASIC:
        p = OcrPipe(l0, d0, threads=4)
        p(_w)
        _BASIC[(l0, d0)] = p
    return _BASIC[(l0, d0)], SEAL, l0, d0


from concurrent.futures import ThreadPoolExecutor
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
    """pool: 「まとめて読む」からの依頼(並べて読むプロセスがあれば、そちらで読む)。1 ページだけの依頼は、このプロセスの 4 スレッドで読む。
    force: 実行時のプロファイル指定 ("auto" / "audit" / "general" / "commercial" / "commercial_lite")。"""
    t0 = time.time(); img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return {"error": "画像として読めませんでした(JPG・PNG に対応。PDF は画像にしてから入れてください)"}
    t_dec = time.time() - t0; info = {}
    req = force if force in ("auto", *PROFILES) else ("auto" if AUTO else PNAME)
    can_pool = (req in ("auto", "audit", "general")) if AUTO else (req == PNAME)
    kw = {"force": req} if (AUTO and req in AP.NAMES) else {}
    pooled = bool(plus and PP and pool and can_pool)
    f_choose = POOL.submit(timed, AP.choose, img) if (plus and req != "auto" and not (pooled and AUTO)) else None
    tab_state = [None, None]; models_used = None
    if pooled:
        t = time.time(); r = PP.submit(data, **kw).result(); t_ocr = time.time() - t; lines, info, T = r["lines"], r["info"], r["t"]; seals = info["seals"]; t_seal = info["t_seal"]
        ms = {"行の検出": T[0], "切り抜き": T[1], "行の確認": T[2], "読み取り": T[3], "抽出漏れの確認": T[4], "2 人目の読み": T[5], "振り分けと読み直し": T[6]}
        p_used, s_used = (_PIPES.get(req) or OCRP), _get_seal(req)
        models_used = {**{k: _relm(v) for k, v in p_used.models.items()}, "seal": _relm(s_used.models)}
    elif plus:
      def _on_orient(side, up):
          def _tf_job():
              t1 = time.time()
              with TF_LOCK: res = TF.oriented(img, side, up); ti = dict(getattr(TF, "info", {}))
              return res[0], res[1], ti, time.time() - t1
          tab_state[1] = (bool(side), bool(up)); tab_state[0] = POOL.submit(_tf_job)
      with LOCK:   # 同時に届いた依頼は 1 ページずつ順に読む(読み取りの部品は 1 つなので)
        ocrp, sealp = _get_plus(req)
        ocrp.t = [0.0] * 7; sealp.pipe.t = [0.0, 0.0]; t = time.time(); lines = ocrp(img, info, seal=sealp, on_orient=_on_orient); t_ocr = time.time() - t; seals = info["seals"]; t_seal = info["t_seal"]   # 押印と表は、OCR の途中でページの向きが決まった時点から並行して探す
        ms = {"行の検出": ocrp.t[0], "切り抜き": ocrp.t[1], "行の確認": ocrp.t[2], "読み取り": ocrp.t[3], "抽出漏れの確認": ocrp.t[4], "2 人目の読み": ocrp.t[5], "振り分けと読み直し": ocrp.t[6]}
        if req == "auto":
            picked_m = ((info.get("route") or {}).get("picked")) or "audit"
            p_m = _PIPES.get(picked_m) or ocrp
            models_used = {**{k: _relm(v) for k, v in p_m.models.items()}, "seal": _relm(sealp.models)}
        else:
            models_used = {**{k: _relm(v) for k, v in ocrp.models.items()}, "seal": _relm(sealp.models)}
    else:
      with LOCK:
        ocr0, seal0, l0_p, d0_p = _get_basic(req)
        ocr0.t = [0.0, 0.0, 0.0]; t = time.time(); lines = ocr0(img); t_ocr = time.time() - t; seal0.t = [0.0, 0.0]; t = time.time(); seals = seal0(img); t_seal = time.time() - t; ms = {"行の検出": ocr0.t[0], "切り抜き": ocr0.t[1], "読み取り": ocr0.t[2]}
        models_used = {"main": _relm(l0_p), "det": _relm(d0_p), "seal": _relm([S1, S2])}
    lines = sorted(lines, key=lambda o: (round(min(p[1] for p in o["box"]) / 12), min(p[0] for p in o["box"])))
    route = info.get("route") if req == "auto" else info.get("route")   # どちらの決めごとで読んだか(auto のとき)
    if f_choose is not None:
        (name, m), dt_c = f_choose.result()
        is_forced = bool(force and req != ("auto" if AUTO else PNAME))
        route = dict(m, mode="forced" if is_forced else "fixed", picked=req, by_size=name, threshold=AP.SHARE, noise_threshold=AP.NOISE, junk_threshold=AP.JUNK, sec=round(dt_c, 4))
    if route and route["mode"] != "fixed": ms = {"振り分けの判定": route["sec"], **ms}
    side, up = info.get("side", False), info.get("up", False)
    if tab_state[0] is not None and tab_state[1] == (bool(side), bool(up)):
        tables_raw, g_tab, tinfo, t_tab = tab_state[0].result()
        t_a = time.time(); tables = _finish_tables(tables_raw, g_tab, img.shape[:2], lines, side, up); t_tab += time.time() - t_a
    else:
        if tab_state[0] is not None: tab_state[0].result()
        t = time.time()
        with TF_LOCK: tables = TP.extract(TF, img, lines, side, up); tinfo = dict(getattr(TF, "info", {}))   # 表: OCR が決めたページの向きで読み、OCR の行をセルに入れる
        t_tab = time.time() - t
    for tb in tables: tb["csv"] = TP.to_csv(tb)
    return {"tables": tables, "table_info": tinfo, "w": img.shape[1], "h": img.shape[0], "plus": plus, "lines": lines, "dropped": info.get("dropped", []), "side": info.get("side", False), "up": info.get("up", False), "quality": info.get("quality"), "profile": route["picked"] if route else ("audit" if req == "auto" else req), "route": route, "models_used": models_used, "workers": WORKERS if pooled else 0,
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
            self.send(json.dumps({"profile": PNAME, "profiles": ["auto", *PROFILES], "auto": AUTO, "threshold": AP.SHARE, "noise_threshold": AP.NOISE, "junk_threshold": AP.JUNK, "noise_model": AP.noise_model() is not None, "workers": WORKERS, "lite": LITE, "models": {**{k: _relm(v) for k, v in OCRP.models.items()}, "seal": _relm(SEALP.models)}}, ensure_ascii=False).encode(), "application/json")   # いま動いている決めごと・同時に読む数・実際に使っているモデル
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
                            ocrp = _get_plus(prof_q)[0] if prof_q in ("auto", *PROFILES) else OCRP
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
