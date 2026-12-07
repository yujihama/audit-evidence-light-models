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
        L = f"models/g3f_clean_lite_{lite}/line_body.onnx" if lite and os.path.exists(f"models/g3f_clean_lite_{lite}") else "models/g3f_clean/line_body.onnx"
        ocr = OcrPlus(L, "models/d4_clean/det.onnx", "models/c2_clean/check.onnx", threads=threads, recover=True, second=None, route=None, read_threads=max(1, threads // 2), par=many, batch_par=many, profile=pr)
        return ocr, (SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3_clean/s3.onnx", "models/s3_clean_s1/s3.onnx"], threads=threads, profile=profile) if seal else None)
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


def _plain(o):
    """JSON に書ける形にする(numpy の数・配列をふつうの数・リストに)"""
    import numpy as np
    if isinstance(o, dict): return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_plain(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    return o


def reading_order(lines): return sorted(lines, key=lambda o: (round(min(p[1] for p in o["box"]) / 12), min(p[0] for p in o["box"])))   # 簡易アプリと同じ並べ方(上から、同じ高さなら左から)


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
