"""決めごと(audit / general)を、ページごとに機械的に選ぶ(管理簿 7-27 節)。ページの種類(証跡か、A4 か、など)を人が先に決めない。
  選び方は 2 つ:
  - "size"(既定): 読む前に、ページの画像から「小さい字のかたまりの割合」を測り、SHARE(既定 0.2)以上なら general、未満なら audit で読む。
        かたまり = 黒い画素のつながり。audit が行を探すときの大きさ(長辺 1280 画素)に直して、字らしい大きさ(2.5〜60 画素)のものだけを数え、
        そのうち 8 画素未満のものの割合。字が細かいページ(小さい字の報告書、2 面・4 面に並べた証跡)で大きくなり、ふつうの大きさの字の一覧表で小さくなる。
        ただし、ごま塩の点が多いページ(黒い画素のうち、まわりに仲間のほとんどない点の割合が NOISE(既定 0.08)以上)は、点が小さい字に数えられて割合が当てにならないので、audit で読む。
        測る時間は 1 ページ 0.01〜0.03 秒。読むのは片方だけ。
  - "both": 両方の決めごとで読み、「自信をもって読めた字の数」(読み取りの自信が check.flag_conf 以上の行の字の数)が多い方を取る。
        しきい値を持たないが、時間は audit + general。文書なら document() で、先頭の head ページだけ両方で読んで決められる。
  部品として:
      from auto_profile import AutoPlus, choose
      name, m = choose(img)                          # 測るだけ → ("audit" か "general", {"small_share": 小さい字のかたまりの割合, "noise": ごま塩の点の割合, "why": "small" / "normal" / "noisy"})
      ocr = AutoPlus()                               # OcrPlus と同じ呼び方。audit 用と general 用の読み取りを両方持つ
      info = {}; lines = ocr(img, info)              # info["route"] = {"mode": "auto", "picked": "general", "why": "small", "small_share": 0.31, "threshold": 0.2, "noise": 0.01, "noise_threshold": 0.08, "sec": 0.011, "by_size": "general"}
      lines = ocr(img, info, force="audit")          # 選ばずに、指定の決めごとで読む(割合は測って info["route"] に入れる。by_size = 割合で選ぶならどちらか)
  簡易アプリ(demo_app.py)と、ページを並べて読む道具(page_pool.py)は、決めごとの名前に auto を渡すと、これを使う。
usage(確かめ): python auto_profile.py [--mode size|both] IMG [IMG …]"""
import sys, time
import numpy as np, cv2
M = dict(line="models/g3f_sp/line_body.onnx", det="models/d4/det.onnx", chk="models/c2/check.onnx", sec="models/g1_sp/line_body.onnx", ver="models/v3/ver.onnx", hard="models/h1_sp/line_body.onnx")
NAMES = ("audit", "general")
SHARE = 0.2   # 検証データ C の一覧表(0.15〜0.17。audit が良い)と、統合報告書(0.26 以上。general が良い)の間。0.18〜0.25 のどこに置いても成績はほぼ同じだった
NOISE = 0.08  # 検証データ C のごま塩のページ(0.10〜0.27。audit が良い)と、それ以外(証跡 0.05 未満、統合報告書 0.042 以下)の間。0.05〜0.1 のどこに置いても、証跡と統合報告書の成績は同じだった
_K3 = np.ones((3, 3), np.float32)


def measure(g, limit=1280, small=8.0):
    """→ (小さい字のかたまりの割合, ごま塩の点の割合)。どちらも 0〜1。g: ページ画像(白黒でも BGR でも)。
      小さい字のかたまりの割合: route_lib.img_feats の cc_lt8 と同じ測り方。
      ごま塩の点の割合: 黒い画素のうち、まわり 3×3 の中の黒が自分を含めて 2 個以下のもの(route_noise.feats の nz と同じ測り方)。"""
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    h, w = g.shape; s = min(1.0, limit / max(w, h)); _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU); on = b > 0; n_on = int(on.sum())
    noise = float((on & (cv2.filter2D(on.astype(np.float32), -1, _K3, borderType=cv2.BORDER_CONSTANT) <= 2)).sum() / n_on) if n_on else 0.0
    st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
    if not len(st): return 0.0, noise
    cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]; big = np.maximum(cw, ch); thin = np.minimum(cw, ch)
    ok = (big * s >= 2.5) & (big * s <= 60) & (ar >= 4) & (big <= 6 * thin + 4)   # 点・汚れ、罫線、図や写真の大きなかたまりを外す
    return (float((big[ok] * s < small).mean()) if ok.any() else 0.0), noise


def small_share(g, limit=1280, small=8.0): return measure(g, limit, small)[0]


def choose(img, share=SHARE, noise=NOISE):
    """読む前に決める → ("audit" か "general", {"small_share", "noise", "why"})。why: "small" 小さい字が多い → general / "normal" 少ない → audit / "noisy" ごま塩の点が多くて割合が当てにならない → audit"""
    v, z = measure(img); why = "noisy" if z >= noise else "small" if v >= share else "normal"
    return ("general" if why == "small" else "audit"), {"small_share": round(v, 4), "noise": round(z, 4), "why": why}


def sure_chars(lines, th=0.9):
    """自信をもって読めた字の数"""
    return sum(len(o["text"]) for o in lines if o.get("conf", 1.0) >= th)


def is_auto(profile): return isinstance(profile, str) and profile.lower() == "auto"


class AutoPlus:
    def __init__(self, make=None, threads=4, mode="size", share=SHARE, margin=0.0, noise=NOISE, **kw):
        """make(名前) → その決めごとの OcrPlus。渡さなければ、標準のモデルで作る(kw は OcrPlus にそのまま渡す)。"""
        if make is None:
            from checks import OcrPlus
            make = lambda p: OcrPlus(M["line"], M["det"], M["chk"], threads=threads, second=M["sec"], route=(M["ver"], M["hard"]), route_skip=0.99, profile=p, **kw)
        self.names = NAMES; self.mode = mode; self.share = share; self.margin = margin; self.noise = noise; self.pipes = [make(p) for p in self.names]; self.last = 0
        self.th = [p.profile["check"]["flag_conf"] for p in self.pipes]
        self.models = {f"{n}: {k}": v for n, p in zip(self.names, self.pipes) for k, v in p.models.items()}   # 実際に使うモデル(確かめ用)

    @property
    def t(self): return self.pipes[self.last].t   # 段ごとの時間は、最後に読んだ方のもの

    @t.setter
    def t(self, v):
        for p in self.pipes: p.t = list(v)

    def _read(self, k, img, seal=None):
        info = {}; t = time.time(); lines = self.pipes[k](img, info, seal=seal) if seal is not None else self.pipes[k](img, info); self.last = k; info.update(profile=self.names[k], sec=round(time.time() - t, 3), sure=sure_chars(lines, self.th[k])); return lines, info

    def _pick(self, sures): return 1 if sures[1] > (1 + self.margin) * sures[0] else 0   # 自信のある字が多い方(margin を足すと、general がその分だけ多いときに限る)

    def __call__(self, img, info=None, seal=None, force=None):
        """force: "audit" か "general" を渡すと、選ばずにその決めごとで読む(小さい字のかたまりの割合は測って、info["route"] に入れる)。"""
        t = time.time(); name, m = choose(img, self.share, self.noise); dt = time.time() - t; route = dict(m, threshold=self.share, noise_threshold=self.noise, sec=round(dt, 4), by_size=name)   # by_size: 測った値で選ぶならどちらか
        if force in self.names: lines, i = self._read(self.names.index(force), img, seal); route.update(mode="forced", picked=force)
        elif self.mode == "size": lines, i = self._read(self.names.index(name), img, seal); route.update(mode="auto", picked=name)
        else:
            R = [self._read(k, img, seal) for k in range(2)]; k = self._pick([r[1]["sure"] for r in R]); self.last = k; lines, i = R[k]; route.update(mode="both", picked=self.names[k], sure_each=[r[1]["sure"] for r in R], sec_each=[r[1]["sec"] for r in R])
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
        print(f"{f}: {r['picked']} で読んだ(小さい字のかたまり {r['small_share']:.3f}、ごま塩の点 {r['noise']:.3f}、" + (f"決めるのに {r['sec'] * 1000:.0f} ミリ秒、読むのに {info['sec']} 秒" if mode == "size" else f"自信のある字 audit {r['sure_each'][0]} / general {r['sure_each'][1]}、{r['sec_each'][0]} 秒 + {r['sec_each'][1]} 秒") + f")、行 {len(lines)}")
