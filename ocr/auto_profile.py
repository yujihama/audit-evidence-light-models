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
SHARE = 0.2   # 検証データ C の一覧表(0.15〜0.17。audit が良い)と、統合報告書(0.26 以上。general が良い)の間。0.18〜0.25 のどこに置いても成績はほぼ同じだった
NOISE = 0.08  # 検証データ C のごま塩のページ(0.10〜0.27。audit が良い)と、それ以外(証跡 0.05 未満、統合報告書 0.042 以下)の間。0.05〜0.1 のどこに置いても、証跡と統合報告書の成績は同じだった
JUNK = 40.0   # ノイズ検知モデルの見積もり(本。行検出を学習し直す前の general で数えた本数を正解にしたもの)がこれ以上なら、ノイズの多いページ。合成の検証ページで「余計な行が 40 本以上か」をいちばんよく当てるあたり(40〜60)。検証データ C のノイズのページは 63 以上、それ以外は 28 以下、統合報告書は 22 以下だった(管理簿 7-28 節)
NOISY_MARGIN = 0.1   # ノイズが多く小さい字のかたまりも多いページを両方で読んだとき、general の「自信をもって読めた字の数」が audit の (1 + これ) 倍を超えたら general。検証データ C の証跡(字はふつう。比の中央 1.01、9 割のページが 1.07 以下)と、4 面に並べた証跡(字が小さい。比の中央 1.18、9 割のページが 1.07 以上)の間(管理簿 7-29 節)
_K3 = np.ones((3, 3), np.float32)


def measure(g, limit=1280, small=8.0):
    """→ (小さい字のかたまりの割合, ごま塩の点の割合)。どちらも 0〜1。g: ページ画像(白黒でも BGR でも)。
      小さい字のかたまりの割合: route_lib.img_feats の cc_lt8 と同じ測り方(大きな画像は長辺 limit に縮小してから測る)。
      ごま塩の点の割合: 黒い画素のうち、まわり 3×3 の中の黒が自分を含めて 2 個以下のもの(route_noise.feats の nz と同じ測り方)。"""
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    h, w = g.shape; s = min(1.0, limit / max(w, h))
    if s < 1.0:
        g = cv2.resize(g, (max(16, int(round(w * s))), max(16, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU); on = (b > 0).astype(np.uint8); n_on = int(on.sum())
    noise = float(((on > 0) & (cv2.boxFilter(on, cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) <= 2)).sum() / n_on) if n_on else 0.0
    st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
    if not len(st): return 0.0, noise
    cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]; big = np.maximum(cw, ch); thin = np.minimum(cw, ch)
    ok = (big >= 2.5) & (big <= 60) & (ar >= 4) & (big <= 6 * thin + 4)   # 点・汚れ、罫線、図や写真の大きなかたまりを外す
    return (float((big[ok] < small).mean()) if ok.any() else 0.0), noise


def small_share(g, limit=1280, small=8.0): return measure(g, limit, small)[0]


class NoiseModel:
    """ノイズ検知モデル(models/n1/noise.onnx。管理簿 7-28 節): ページの画像 → 「general で読むと、字のない場所に出る行の数」の見積もり(0 以上の数)。
      点・紙の地模様・しわ・しみ・すじなど、ノイズの種類は問わない(合成ページを general で実際に読んで数えた本数を、正解として学習した)。
      ページは長辺 LIM 画素までに縮め、32 画素のます目ごとの値(0〜1。4 本で頭打ち)を足して 4 倍する。map=True なら、ます目ごとの値も返す。"""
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
    """読む前に決める → ("audit" か "general" か "both", {"small_share", "junk", "noise", "why"})。why: "small" 小さい字が多い → general / "normal" 少ない → audit / "noisy" ノイズが多く、小さい字のかたまりは少ない → audit / "noisy_small" ノイズが多く、小さい字のかたまりも多い → both(両方で読んで、自信のある字が多い方)
      model: "auto" なら noise_model()(無ければ、ごま塩の点の割合で代える)。None なら、ごま塩の点の割合だけで決める(7-27 節の決め方)。
      small_share < share のときはノイズの有無にかかわらず audit が確定するため、NoiseModel の評価を省略する。"""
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
        self.models = {f"{n}: {k}": v for n, p in zip(self.names, self.pipes) for k, v in p.models.items()}   # 実際に使うモデル(確かめ用)

    @property
    def t(self): return self.pipes[self.last].t   # 段ごとの時間は、最後に読んだ方のもの

    @t.setter
    def t(self, v):
        for p in self.pipes: p.t = list(v)

    def _read(self, k, img, seal=None, on_orient=None):
        info = {}; t = time.time(); p = self.pipes[k]
        if seal is not None and on_orient is not None: lines = p(img, info, seal=seal, on_orient=on_orient)
        elif seal is not None: lines = p(img, info, seal=seal)
        elif on_orient is not None: lines = p(img, info, on_orient=on_orient)
        else: lines = p(img, info)
        self.last = k; info.update(profile=self.names[k], sec=round(time.time() - t, 3), sure=sure_chars(lines, self.th[k])); return lines, info

    def _pick(self, sures, margin=None): return 1 if sures[1] > (1 + (self.margin if margin is None else margin)) * sures[0] else 0   # 自信のある字が多い方(margin を足すと、general がその分だけ多いときに限る)

    @staticmethod
    def _est_sure(st, p, th):
        if st is None: return 0, 0
        bad = (st["P"][:, 2] >= p.drop) & (np.asarray(st["cf0"]) < p.drop_conf)
        good = [idx for idx in range(len(st["cs"])) if not bad[idx]]
        main_sure = sum(len(o["text"]) for o in st["rec"] if o.get("conf", 1.0) >= th)
        pot = 0; rd0, cf0, cs = st["rd0"], st["cf0"], st["cs"]
        for idx in good:
            t_ = rd0[idx]
            if t_ and cf0[idx] >= th: main_sure += len(t_)
            elif p.route: pot += max(len(t_) + 2, cs[idx].shape[1] // 6, 6)
        return main_sure, main_sure + pot

    def _read_both_fast(self, img, g, seal=None, mg=0.1, on_orient=None):
        p0, p1 = self.pipes[0], self.pipes[1]
        if not (hasattr(p0, "_run_stage1") and hasattr(p1, "_run_stage1")):
            l0, i0 = self._read(0, img, seal, on_orient=on_orient)
            l1, i1 = self._read(1, img, None, on_orient=None)
            k = self._pick([i0["sure"], i1["sure"]], mg)
            if k == 1 and seal is not None:
                if (i1.get("side"), i1.get("up")) == (i0.get("side"), i0.get("up")) and "seals" in i0:
                    i1["seals"], i1["t_seal"] = i0["seals"], i0["t_seal"]
                else:
                    ts = time.time(); i1["seals"], i1["t_seal"] = seal.oriented(img, i1.get("side", False), i1.get("up", False)); i1["t_seal"] = time.time() - ts
            if k == 1 and on_orient is not None and (i1.get("side"), i1.get("up")) != (i0.get("side"), i0.get("up")):
                on_orient(bool(i1.get("side", False)), bool(i1.get("up", False)))
            return (l0, i0), (l1, i1), k

        i0 = {"profile": self.names[0]}; t0 = time.time()
        st0 = p0._run_stage1(img if seal is not None else g, i0, seal=seal, on_orient=on_orient, defer_second=True)
        dt0 = time.time() - t0
        i1 = {"profile": self.names[1]}; t1 = time.time()
        st1 = p1._run_stage1(g, i1, seal=None, on_orient=None, defer_second=True)
        dt1 = time.time() - t1

        m0, ub0 = self._est_sure(st0, p0, self.th[0])
        m1, ub1 = self._est_sure(st1, p1, self.th[1])
        l0 = l1 = None; s0 = s1 = None

        if m1 > (1 + mg) * ub0:
            t1b = time.time(); l1 = p1._run_stage2(st1, i1); dt1 += time.time() - t1b; s1 = sure_chars(l1, self.th[1])
            if s1 > (1 + mg) * ub0:
                k = 1; s0 = m0
            else:
                t0b = time.time(); l0 = p0._run_stage2(st0, i0); dt0 += time.time() - t0b; s0 = sure_chars(l0, self.th[0])
                k = self._pick([s0, s1], mg)
        else:
            t0b = time.time(); l0 = p0._run_stage2(st0, i0); dt0 += time.time() - t0b; s0 = sure_chars(l0, self.th[0])
            if ub1 <= (1 + mg) * s0:
                k = 0; s1 = m1
            else:
                t1b = time.time(); l1 = p1._run_stage2(st1, i1); dt1 += time.time() - t1b; s1 = sure_chars(l1, self.th[1])
                k = self._pick([s0, s1], mg)

        if seal is not None:
            if k == 0 and "seals" not in i0:
                ts = time.time(); i0["seals"] = seal(img); i0["t_seal"] = time.time() - ts
            elif k == 1:
                if st0 is not None and st0["fseal"] is not None:
                    seals0, t_seal0 = st0["fseal"].result()
                    if (i1["side"], i1["up"]) == (i0["side"], i0["up"]):
                        i1["seals"], i1["t_seal"] = seals0, t_seal0
                    else:
                        i1["seals"], i1["t_seal"] = seal.oriented(img, i1["side"], i1["up"])
                else:
                    ts = time.time(); i1["seals"] = seal(img) if st1 is None else seal.oriented(img, i1["side"], i1["up"])[0]; i1["t_seal"] = time.time() - ts
        if k == 1 and on_orient is not None and (i1["side"], i1["up"]) != (i0["side"], i0["up"]):
            on_orient(bool(i1["side"]), bool(i1["up"]))
        i0["sec"] = round(dt0, 3); i0["sure"] = s0
        i1["sec"] = round(dt1, 3); i1["sure"] = s1
        self.last = k
        return (l0, i0), (l1, i1), k

    def __call__(self, img, info=None, seal=None, force=None, on_orient=None):
        """force: "audit" か "general" を渡すと、選ばずにその決めごとで読む(小さい字のかたまりの割合は測って、info["route"] に入れる)。"""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        t = time.time(); name, m = choose(g, self.share, self.noise, self.junk, threads=self.threads); dt = time.time() - t; route = dict(m, threshold=self.share, noise_threshold=self.noise, junk_threshold=self.junk, sec=round(dt, 4), by_size=name)   # by_size: 測った値で選ぶならどちらか
        if force in self.names: lines, i = self._read(self.names.index(force), img, seal, on_orient=on_orient); route.update(mode="forced", picked=force)
        elif self.mode == "size" and name != "both": lines, i = self._read(self.names.index(name), img, seal, on_orient=on_orient); route.update(mode="auto", picked=name)
        else:   # 両方で読み、自信をもって読めた字の数で決める("both" の指定なら多い方。ノイズが多く小さい字のかたまりも多いページなら、general が noisy_margin 以上多いときだけ general)
            mg = self.noisy_margin if self.mode == "size" else self.margin
            r0, r1, k = self._read_both_fast(img, g, seal, mg, on_orient=on_orient)
            R = [r0, r1]; self.last = k; lines, i = R[k]; route.update(mode="auto" if self.mode == "size" else "both", picked=self.names[k], sure_each=[r0[1]["sure"], r1[1]["sure"]], margin=mg, sec_each=[r0[1]["sec"], r1[1]["sec"]])
        i["route"] = route
        if info is not None: info.update(i)
        return lines

    def document(self, imgs, head=2, seal=None):
        """imgs: ページ画像の並び → [(行, info)]。"size" はページごとに決める。"both" は先頭の head ページを両方で読み、字の数の合計で決めて、残りは決めた方だけで読む"""
        imgs = list(imgs)
        if self.mode == "size":
            out = []
            for im in imgs: info = {}; out.append((self(im, info, seal), info))
            return out
        both = [[self._read(k, im, seal) for k in range(2)] for im in imgs[:head]]; k = self._pick([sum(b[j][1]["sure"] for b in both) for j in range(2)])
        out = [(b[k][0], dict(b[k][1], route={"mode": "both", "picked": self.names[k], "sec_each": [x[1]["sec"] for x in b]})) for b in both]
        for im in imgs[head:]: lines, info = self._read(k, im, seal); out.append((lines, dict(info, route={"mode": "both", "picked": self.names[k]})))
        return out


if __name__ == "__main__":
    a = sys.argv[1:]; mode = a[a.index("--mode") + 1] if "--mode" in a else "size"; files = [f for f in a if f not in ("--mode", mode)]; A = AutoPlus(mode=mode)
    for f in files:
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)   # 日本語のパスでも読めるように、ファイルを読んでから画像にする
        if img is None: print(f"{f}: 画像として読めませんでした"); continue
        info = {}; lines = A(img, info); r = info["route"]
        print(f"{f}: {r['picked']} で読んだ(小さい字のかたまり {r['small_share']:.3f}、" + (f"ノイズの見積もり {r['junk']:.0f} 本、" if r.get("junk") is not None else f"ごま塩の点 {r['noise']:.3f}、") + (f"決めるのに {r['sec'] * 1000:.0f} ミリ秒、読むのに {info['sec']} 秒" if "sure_each" not in r else f"自信のある字 audit {r['sure_each'][0]} / general {r['sure_each'][1]}、{r['sec_each'][0]} 秒 + {r['sec_each'][1]} 秒") + f")、行 {len(lines)}")
