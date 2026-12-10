"""決めごと(audit / general)を、ページごとに機械的に選ぶ(管理簿 7-27 節・7-28 節)。ページの種類(証跡か、A4 か、など)を人が先に決めない。
  選び方は 2 つ:
  - "size"(既定): 読む前に、ページの画像から「小さい字のかたまりの割合」を測り、SHARE(既定 0.2)以上なら general、未満なら audit で読む。
        かたまり = 黒い画素のつながり。audit が行を探すときの大きさ(長辺 1280 画素)に直して、字らしい大きさ(2.5〜60 画素)のものだけを数え、
        そのうち 8 画素未満のものの割合。字が細かいページ(小さい字の報告書、2 面・4 面に並べた証跡)で大きくなり、ふつうの大きさの字の一覧表で小さくなる。
        ノイズの多いページは、小さい字のかたまりの割合が当てにならない(点も小さいかたまりに数えられる)。そこで、
          ノイズが多く、割合が SHARE 未満 → audit で読む。
          ノイズが多く、割合が SHARE 以上 → audit と general の両方で読み、「自信をもって読めた字の数」を比べる。general の方が NOISY_MARGIN(既定 1 割)以上多いときだけ general、そうでなければ audit(時間は audit + general)。
              字がふつうの大きさなら、どちらで読んでも字の数はほぼ同じ(検証データの証跡で 0.99〜1.05 倍)で、general は余計な行が増えるだけ。本当に字が小さいページは general がはっきり多い(4 面に並べた証跡で 1.07〜1.41 倍)。
        general の行検出は、点・紙の地模様・しわ・汚れを行として拾いにくいように学習し直したもの(models/d6i。管理簿 7-29 節)。それでもノイズの多いページでは余計な行が出るので、両方で読んで確かめる。
        ノイズの多さは、ノイズ検知モデル(models/n1/noise.onnx。NoiseModel)が出す「general で読むと、字のない場所に出る行の数」の見積もりで決める。JUNK(既定 40 本)以上ならノイズが多い。
        モデルのファイルが無いときは、ごま塩の点の割合(黒い画素のうち、まわりに仲間のほとんどない点の割合。NOISE(既定 0.08)以上)で代える(点のノイズしか分からない)。
        測る時間は 1 ページ 0.03〜0.1 秒。読むのは片方だけ(ノイズが多く、小さい字のかたまりも多いページだけ両方)。
  - "both": 両方の決めごとで読み、「自信をもって読めた字の数」(読み取りの自信が check.flag_conf 以上の行の字の数)が多い方を取る。
        しきい値を持たないが、時間は audit + general。文書なら document() で、先頭の head ページだけ両方で読んで決められる。
  部品として:
      from auto_profile import AutoPlus, choose
      name, m = choose(img)                          # 測るだけ → ("audit" か "general" か "both"(両方で読んで決める), {"small_share": 小さい字のかたまりの割合, "junk": ノイズの見積もり(本), "noise": ごま塩の点の割合, "why": "small" / "normal" / "noisy" / "noisy_small"})
      ocr = AutoPlus()                               # OcrPlus と同じ呼び方。audit 用と general 用の読み取りを両方持つ
      info = {}; lines = ocr(img, info)              # info["route"] = {"mode": "auto", "picked": "general", "why": "small", "small_share": 0.31, "threshold": 0.2, "junk": 8.2, "junk_threshold": 40, "noise": 0.01, "noise_threshold": 0.08, "sec": 0.04, "by_size": "general"}。両方で読んだページは why = "noisy_small"、by_size = "both" で、sure_each(自信のある字の数 [audit, general])、margin(general を取るのに要る差。0.1)、sec_each が付く
      lines = ocr(img, info, force="audit")          # 選ばずに、指定の決めごとで読む(割合は測って info["route"] に入れる。by_size = 割合で選ぶならどちらか)
  簡易アプリ(demo_app.py)と、ページを並べて読む道具(page_pool.py)は、決めごとの名前に auto を渡すと、これを使う。
usage(確かめ): python auto_profile.py [--mode size|both] IMG [IMG …]"""
import sys, time
import numpy as np, cv2
M = dict(line="models/g3f_sp/line_body.onnx", det="models/d4/det.onnx", chk="models/c2/check.onnx", sec="models/g1_sp/line_body.onnx", ver="models/v3/ver.onnx", hard="models/h1_sp/line_body.onnx")
NAMES = ("audit", "general")
SHARE = 0.2
NOISE = 0.08
JUNK = 40.0
NOISY_MARGIN = 0.1
_K3 = np.ones((3, 3), np.float32)


def measure(g, limit=1280, small=8.0):
    """→ (小さい字のかたまりの割合, ごま塩の点の割合)。どちらも 0〜1。g: ページ画像(白黒でも BGR でも)。
      ページ全体平均に加え、上段通常文字＋下段縮小証憑(2-in-1 貼付等)の混在ページで大域比率が薄まる境界ケースに備え、3×2 局所タイルの有効小文字率(横接触した小文字を含む)も反映する。"""
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    h, w = g.shape; s = min(1.0, limit / max(w, h))
    if s < 1.0:
        g = cv2.resize(g, (max(16, int(round(w * s))), max(16, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    hs, ws = g.shape
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU); on = (b > 0).astype(np.uint8); n_on = int(on.sum())
    noise = float(((on > 0) & (cv2.boxFilter(on, cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) <= 2)).sum() / n_on) if n_on else 0.0
    st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
    if not len(st): return 0.0, noise
    cx = st[:, 0].astype(np.float32) + 0.5 * st[:, 2].astype(np.float32)
    cy = st[:, 1].astype(np.float32) + 0.5 * st[:, 3].astype(np.float32)
    cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]; big = np.maximum(cw, ch); thin = np.minimum(cw, ch)
    ok = (big >= 2.5) & (big <= 60) & (ar >= 4) & (big <= 6 * thin + 4)
    if not ok.any(): return 0.0, noise
    sm_base = big < small
    sm_touch = sm_base | ((ch <= small - 0.5) & (cw <= 24.0) & (cw >= 1.25 * ch))
    g_share = float(sm_base[ok].mean())
    if noise < NOISE and int(ok.sum()) >= 60:
        ny, nx = (3, 2) if hs >= ws else (2, 3)
        best_tile = g_share
        for ty in range(ny):
            y0, y1 = ty * hs / ny, (ty + 1) * hs / ny
            for tx in range(nx):
                x0, x1 = tx * ws / nx, (tx + 1) * ws / nx
                m = ok & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
                if int(m.sum()) >= 35:
                    ts = float(sm_touch[m].mean())
                    if ts >= 0.34:
                        best_tile = max(best_tile, min(ts * 0.85, 0.95))
        g_share = max(g_share, best_tile)
    return g_share, noise


def small_share(g, limit=1280, small=8.0): return measure(g, limit, small)[0]


class NoiseModel:
    """ノイズ検知モデル(models/n1/noise.onnx。管理簿 7-28 節): ページの画像 → 「general で読むと、字のない場所に出る行の数」の見積もり(0 以上の数)。"""
    LIM = 1792; CELL = 32; CAP = 4.0

    def __init__(self, onnx=None, threads=4):
        import os, onnxruntime as ort
        from ocr_pipe import ort_opts
        so = ort_opts(threads, arena=True)
        self.sess = ort.InferenceSession(onnx or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "n1", "noise.onnx"), so, providers=["CPUExecutionProvider"])

    def __call__(self, g, map=False):
        if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        h, w = g.shape; s = min(1.0, self.LIM / max(h, w))
        if s != 1.0: g = cv2.resize(g, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        h, w = g.shape; g = cv2.copyMakeBorder(g, 0, (-h) % self.CELL, 0, (-w) % self.CELL, cv2.BORDER_REPLICATE)
        m = self.sess.run(None, {"image": g.astype(np.float32)[None, None]})[0]; v = float(m.sum()) * self.CAP
        return (v, m) if map else v


_NM = {}


def noise_model(threads=4):
    """ノイズ検知モデル(models/n1/noise.onnx があれば読み込む。無ければ None)"""
    if threads not in _NM:
        import os
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "n1", "noise.onnx"); _NM[threads] = NoiseModel(f, threads) if os.path.exists(f) else None
    return _NM[threads]


def choose(img, share=SHARE, noise=NOISE, junk=JUNK, model="auto", threads=4):
    """読む前に決める → ("audit" か "general" か "both", {"small_share", "junk", "noise", "why"})。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img; v, z = measure(g)
    if v < share:
        why = "noisy" if z >= noise else "normal"
        return "audit", {"small_share": round(v, 4), "junk": None, "noise": round(z, 4), "why": why}
    nm = noise_model(threads) if isinstance(model, str) else model; j = nm(g) if nm is not None else None
    noisy = (j >= junk) if j is not None else (z >= noise); why = "noisy_small" if noisy else "small"
    return ("both" if noisy else "general"), {"small_share": round(v, 4), "junk": None if j is None else round(j, 1), "noise": round(z, 4), "why": why}


def sure_chars(lines, th=0.9):
    """自信をもって読めた字の数"""
    return sum(len(o["text"]) for o in lines if o.get("conf", 1.0) >= th)


def is_auto(profile): return isinstance(profile, str) and profile.lower() == "auto"


class AutoPlus:
    def __init__(self, make=None, threads=4, mode="size", share=SHARE, margin=0.0, noise=NOISE, junk=JUNK, noisy_margin=NOISY_MARGIN, **kw):
        """make(名前) → その決めごとの OcrPlus。渡さなければ、標準のモデルで作る(kw は OcrPlus にそのまま渡す)。"""
        if make is None:
            from checks import OcrPlus
            make = lambda p: OcrPlus(M["line"], M["det"], M["chk"], threads=threads, second=M["sec"], route=(M["ver"], M["hard"]), route_skip=0.99, profile=p, **kw)
        self.names = NAMES; self.mode = mode; self.share = share; self.margin = margin; self.noisy_margin = noisy_margin; self.noise = noise; self.junk = junk; self.threads = threads; self.pipes = [make(p) for p in self.names]; self.last = 0
        self.th = [p.profile["check"]["flag_conf"] for p in self.pipes]
        self.models = {f"{n}: {k}": v for n, p in zip(self.names, self.pipes) for k, v in p.models.items()}

    @property
    def t(self): return self.pipes[self.last].t

    def _one(self, k, bgr, **kw): info = {}; t = time.time(); lines = self.pipes[k](bgr, info, **kw); return lines, info, time.time() - t

    def _pick_both(self, bgr, margin=None, **kw):
        m = self.margin if margin is None else margin; r = [self._one(k, bgr, **kw) for k in (0, 1)]; n = [sure_chars(lines, th) for (lines, _, _), th in zip(r, self.th)]; k = int(n[1] > n[0] * (1 + m)); self.last = k
        return k, r[k][0], r[k][1], {"sure_each": n, "margin": m, "sec_each": [round(x[2], 3) for x in r]}

    def __call__(self, bgr, info=None, force=None, **kw):
        """force: "audit" / "general" を渡すと、選ばずにそちらで読む(割合は測って info["route"] に入れる)。"""
        info = {} if info is None else info
        if force is not None:
            t = time.time(); by, m = choose(bgr, self.share, self.noise, self.junk, threads=self.threads); ts = time.time() - t; k = self.names.index(force); self.last = k; lines = self.pipes[k](bgr, info, **kw)
            info["route"] = {"mode": "forced", "picked": force, "by_size": by, **m, "threshold": self.share, "junk_threshold": self.junk, "noise_threshold": self.noise, "sec": round(ts, 4)}; return lines
        if self.mode == "both":
            k, lines, inf, ex = self._pick_both(bgr, **kw); info.update(inf); info["route"] = {"mode": "both", "picked": self.names[k], **ex}; return lines
        t = time.time(); by, m = choose(bgr, self.share, self.noise, self.junk, threads=self.threads); ts = time.time() - t
        if by == "both":
            k, lines, inf, ex = self._pick_both(bgr, margin=self.noisy_margin, **kw); info.update(inf)
            info["route"] = {"mode": "auto", "picked": self.names[k], "by_size": "both", **m, "threshold": self.share, "junk_threshold": self.junk, "noise_threshold": self.noise, "sec": round(ts, 4), **ex}; return lines
        k = self.names.index(by); self.last = k; lines = self.pipes[k](bgr, info, **kw)
        info["route"] = {"mode": "auto", "picked": self.names[k], "by_size": self.names[k], **m, "threshold": self.share, "junk_threshold": self.junk, "noise_threshold": self.noise, "sec": round(ts, 4)}; return lines

    def document(self, items, load=None, head=2, **kw):
        """文書(ページの並び)を読む。mode == "both" で head > 0 なら、先頭の head ページだけ両方で読んで文書全体の決めごとを 1 つに決め、残りはそちらだけで読む。"""
        load = (lambda x: x) if load is None else load
        if self.mode != "both" or not head or len(items) <= head:
            for it in items: info = {}; yield self(load(it), info, **kw), info
            return
        tot = [0, 0]; buf = []
        for it in items[:head]:
            im = load(it); r = [self._one(k, im, **kw) for k in (0, 1)]; n = [sure_chars(lines, th) for (lines, _, _), th in zip(r, self.th)]; tot = [a + b for a, b in zip(tot, n)]; buf.append((r, n))
        k = int(tot[1] > tot[0] * (1 + self.margin)); self.last = k
        for r, n in buf:
            lines, info, _ = r[k]; info["route"] = {"mode": "both_head", "picked": self.names[k], "head": head, "sure_each": n, "head_total": tot, "margin": self.margin, "sec_each": [round(x[2], 3) for x in r]}; yield lines, info
        for it in items[head:]:
            info = {}; lines = self.pipes[k](load(it), info, **kw); info["route"] = {"mode": "from_head", "picked": self.names[k], "head": head, "head_total": tot}; yield lines, info


if __name__ == "__main__":
    a = sys.argv[1:]; mode = "size"
    if "--mode" in a: i = a.index("--mode"); a.pop(i); mode = a.pop(i)
    if not a: sys.exit(__doc__)
    if mode == "measure":
        for f in a:
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR); t = time.time(); p, m = choose(im)
            print(f"{f}: small_share = {m['small_share']:.3f}  junk = {m['junk']}  noise = {m['noise']:.3f}({m['why']}) → {p}  ({(time.time() - t)*1000:.1f} ms)")
        sys.exit(0)
    ocr = AutoPlus(mode=mode)
    for f in a:
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR); info = {}; t = time.time(); lines = ocr(im, info)
        print(f"{f}: {info['route']} → {len(lines)} 行, {sure_chars(lines)} 確かな字, {time.time() - t:.2f} 秒")
