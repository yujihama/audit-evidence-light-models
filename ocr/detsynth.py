"""行検出モデルの学習用の合成ページ片を作る(検証データは使わない)。
  表(罫線あり/なし、見出しの網かけ、白抜き文字)、段落、記入欄つきの様式、大きな題、写真・印影・署名・バーコードなど「字ではないもの」を並べ、
  1行(= ひと続きの文字列)ごとに、インクの外接四角形を正解として返す。全体の傾き・90 度単位の回転・スキャン風の劣化もかける。
  大きさは「検出にかける縮尺」(ページの長辺を 1280 程度に縮めた状態)で直接作る。字の高さは 7〜60 画素。"""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw
import ocrsynth as S
G = S.G
if S.MODE != "full": S.set_charset("full")
S.DITHER = True


class St:   # 文字の見た目
    def __init__(self, rng, fs=None, fill=None):
        k = rng.random(); self.fs = fs or int(rng.integers(7, 12) if k < 0.28 else rng.integers(12, 20) if k < 0.75 else rng.integers(20, 32) if k < 0.95 else rng.integers(32, 60))
        self.jf = S.JP_FONTS[int(rng.integers(len(S.JP_FONTS)))]; self.lf = S.LAT_FONTS[int(rng.integers(len(S.LAT_FONTS)))] if rng.random() < 0.35 else None; self.fill = int(rng.integers(0, 110)) if fill is None else fill; self.track = int(rng.choice([0, 0, 0, 0, 0, 1, 2]))

    def f(self, asc): return S.font(self.lf, 0, self.fs) if (asc and self.lf) else S.font(self.jf[0], self.jf[1], self.fs)

    def length(self, s):
        n = 0.0; i = 0
        while i < len(s):
            j = i; asc = ord(s[i]) < 128
            while j < len(s) and (ord(s[j]) < 128) == asc: j += 1
            n += self.f(asc).getlength(s[i:j]) + self.track * (j - i); i = j
        return n

    def fit(self, s, w):
        while len(s) > 1 and self.length(s) > w: s = s[:max(1, int(len(s) * 0.85))]
        return s if self.length(s) <= w else ""


_Z = {}


def zone(f, key, lat):
    """その書体の「字の高さの帯」(描く位置 y からの上端・下端)。漢字(欧文書体は大文字)のインクの上下を少し内側に詰めたもの。key = (書体名, 番号, 大きさ)。"""
    k = (key, lat)
    if k not in _Z: b = f.getbbox("H" if lat else "国"); h = b[3] - b[1]; _Z[k] = (b[1] + 0.1 * h, b[3] - 0.1 * h)
    return _Z[k]


def put(d, x, y, s, st, quads, fill=None):
    """文字列を (x, y) を左上にして描き、インクの外接四角形を quads に足す。右端の x を返す。"""
    fill = st.fill if fill is None else fill; x0 = None; x1 = x; t = 1e9; b = -1e9; i = 0
    while i < len(s):
        j = i; asc = ord(s[i]) < 128
        while j < len(s) and (ord(s[j]) < 128) == asc: j += 1
        f = st.f(asc); run = s[i:j]; lat = bool(asc and st.lf); z = zone(f, (st.lf, 0, st.fs) if lat else (st.jf[0], st.jf[1], st.fs), lat)
        if run.strip(): t = min(t, y + z[0]); b = max(b, y + z[1])
        if st.track:
            for ch in run:
                if not ch.isspace(): bb = f.getbbox(ch); d.text((x, y), ch, font=f, fill=fill); x0 = x + bb[0] if x0 is None else x0; x1 = x + bb[2]; t = min(t, y + bb[1]); b = max(b, y + bb[3])
                x += f.getlength(ch) + st.track
        else:
            if run.strip():
                lead = len(run) - len(run.lstrip()); xr = x + (f.getlength(run[:lead]) if lead else 0); r2 = run.strip(); bb = f.getbbox(r2); d.text((xr, y), r2, font=f, fill=fill); x0 = xr + bb[0] if x0 is None else x0; x1 = xr + bb[2]; t = min(t, y + bb[1]); b = max(b, y + bb[3])
            x += f.getlength(run)
        i = j
    if x0 is not None and x1 - x0 >= 2 and b - t >= 2: quads.append([[x0, t], [x1, t], [x1, b], [x0, b]])
    return x


def cell_text(rng, kind):
    if kind == 0: return S.code(rng)
    if kind == 1: return S.jp_word_full(rng)
    if kind == 2: a = int(rng.integers(1, 99999)) * int(rng.choice([1, 10, 100, 1000])); return str(rng.choice(["{:,}", "{:,}", "¥{:,}", "{}"])).format(a)
    if kind == 3: return str(rng.choice(["○", "×", "済", "有", "無", "-", "〃", "OK", "NG", "1", "2", "本", "個", "式", "A", "B", "要", "否", "✓"]))
    return S.rand_line(rng, int(rng.integers(4, 26)))


def table(rng, d, r, quads, neg, dense=False):
    x0, y0, x1, y1 = r; st = St(rng, fs=int(rng.integers(7, 14)) if dense else int(rng.choice([rng.integers(7, 12), rng.integers(10, 18), rng.integers(14, 26)]))); fs = st.fs; pitch = int(fs * (rng.uniform(1.1, 1.7) if dense else rng.uniform(1.12, 2.4))) + 1; ncol = int(rng.integers(5, 14) if dense else rng.integers(2, 10)); w = rng.dirichlet(np.ones(ncol) * 2.5) * (x1 - x0); xs = np.concatenate([[x0], x0 + np.cumsum(w)]).astype(int)
    grid = str(rng.choice(["full", "full", "h", "none", "outer", "v"])); lw = int(rng.choice([1, 1, 1, 2])); lc = int(rng.integers(0, 170)); kinds = rng.choice(5, ncol, p=[0.3, 0.25, 0.2, 0.1, 0.15]); align = [("r" if k == 2 else str(rng.choice(["l", "l", "c", "r"]))) for k in kinds]
    head = rng.random() < 0.75; shade = None if rng.random() < 0.4 else int(rng.integers(190, 240)) if rng.random() < 0.75 else int(rng.integers(20, 110)); zebra = rng.random() < 0.12; y = y0; row = 0; ys = [y0]
    while y + pitch <= y1:
        hd = head and row == 0; ink = None
        if hd and shade is not None: d.rectangle([x0, y, x1, y + pitch], fill=shade); ink = 255 if shade < 128 else None
        elif zebra and row % 2: d.rectangle([x0, y, x1, y + pitch], fill=int(rng.integers(222, 246)))
        for c in range(ncol):
            if rng.random() < (0.02 if hd else 0.13): continue
            cw = xs[c + 1] - xs[c] - 4 - 2 * lw
            if cw < fs * 1.2: continue
            s = st.fit(S.jp_word_full(rng)[:8] if hd else cell_text(rng, int(kinds[c])), cw)
            if not s: continue
            tl = st.length(s); a = "c" if hd and rng.random() < 0.7 else align[c]; tx = xs[c] + lw + 2 + (0 if a == "l" else (cw - tl) / 2 if a == "c" else cw - tl); put(d, tx, y + (pitch - fs * 1.18) / 2 + rng.uniform(-0.06, 0.06) * fs, s, st, quads, ink)
        y += pitch; row += 1; ys.append(y)
    if grid in ("full", "h", "outer"):
        for yy in (ys if grid != "outer" else [ys[0], ys[-1]]): d.line([(x0, yy), (x1, yy)], fill=lc, width=lw)
    if grid in ("full", "v", "outer"):
        for xx in (xs if grid != "outer" else [xs[0], xs[-1]]): d.line([(xx, ys[0]), (xx, ys[-1])], fill=lc, width=lw)


def paragraph(rng, d, r, quads, neg):
    x0, y0, x1, y1 = r; st = St(rng); fs = st.fs; pitch = fs * rng.uniform(1.15, 2.3); y = y0 + rng.uniform(0, fs); under = rng.random() < 0.08; cols = rng.random() < 0.35
    while y + fs * 1.25 < y1:
        x = x0 + (rng.uniform(0, 3 * fs) if rng.random() < 0.3 else 2)
        for _ in range(int(rng.choice([1, 1, 1, 2, 3, 4])) if cols else 1):
            mw = x1 - x - 2
            if mw < 2.5 * fs: break
            s = st.fit(S.rand_line(rng, int(rng.integers(2, max(3, min(46, int(mw / fs * 1.3)))))), mw)
            if not s: break
            xb = x; x = put(d, x, y, s, st, quads)
            if under: d.line([(xb, y + fs * 1.2), (x, y + fs * 1.2)], fill=st.fill, width=1)
            x += fs * rng.uniform(1.8, 8)
        y += pitch * (1 if rng.random() < 0.88 else rng.uniform(1.5, 3))


def form(rng, d, r, quads, neg):
    x0, y0, x1, y1 = r; st = St(rng, fs=int(rng.integers(9, 24))); fs = st.fs; pitch = int(fs * rng.uniform(1.5, 3.2)); ncol = int(rng.choice([1, 2, 2, 3])); cw = (x1 - x0) // ncol; lab_w = int(cw * rng.uniform(0.22, 0.45)); box = str(rng.choice(["box", "box", "under", "none"])); lc = int(rng.integers(0, 150)); shade = int(rng.integers(200, 240)) if rng.random() < 0.4 else None; y = y0
    while y + pitch <= y1:
        for c in range(ncol):
            bx = x0 + c * cw
            if shade is not None: d.rectangle([bx, y, bx + lab_w, y + pitch], fill=shade)
            if box == "box": d.rectangle([bx, y, bx + cw - 1, y + pitch], outline=lc); d.line([(bx + lab_w, y), (bx + lab_w, y + pitch)], fill=lc)
            elif box == "under": d.line([(bx + lab_w, y + pitch - 2), (bx + cw - 6, y + pitch - 2)], fill=lc)
            ty = y + (pitch - fs * 1.18) / 2; s = st.fit(str(rng.choice(G.FILL)) if rng.random() < 0.5 else S.jp_word_full(rng), lab_w - 6)
            if s: put(d, bx + 3 + (rng.uniform(0, max(0, lab_w - 6 - st.length(s))) if rng.random() < 0.4 else 0), ty, s, st, quads)
            if rng.random() < 0.8:
                s = st.fit(S.rand_line(rng, int(rng.integers(3, 30))), cw - lab_w - 10)
                if s: put(d, bx + lab_w + 5 + rng.uniform(0, 1.5 * fs), ty, s, st, quads)
        y += pitch + (0 if box == "box" else int(rng.uniform(0, fs)))


def title(rng, d, r, quads, neg):
    x0, y0, x1, y1 = r; st = St(rng, fs=int(rng.integers(18, 60))); st.track = int(rng.choice([0, 0, st.fs * 0.3, st.fs * 0.8, st.fs * 1.3])); y = y0 + rng.uniform(0, st.fs)
    while y + st.fs * 1.3 < y1:
        s = st.fit((str(rng.choice(G.T1)) + str(rng.choice(G.T2))) if rng.random() < 0.6 else S.rand_line(rng, int(rng.integers(2, 14))), x1 - x0 - 4)
        if not s: break
        tl = st.length(s); x = x0 + (x1 - x0 - tl) * (0.5 if rng.random() < 0.6 else rng.random()); xb = x; x = put(d, x, y, s, st, quads)
        if rng.random() < 0.2: d.line([(xb, y + st.fs * 1.25), (x, y + st.fs * 1.25)], fill=st.fill, width=int(rng.integers(1, 4)))
        y += st.fs * rng.uniform(1.4, 3); st = St(rng, fs=int(rng.integers(9, 30)))


def picture(rng, d, r, quads, neg, im=None):
    """字ではないもの: 写真風の濃淡、図形、署名風の線、バーコード、印影。"""
    x0, y0, x1, y1 = [int(v) for v in r]; k = rng.random(); w, h = x1 - x0, y1 - y0
    if w < 12 or h < 12: return
    if k < 0.4 and im is not None:   # 写真風: 粗い乱数を拡大した濃淡
        n = cv2.resize(rng.uniform(40, 255, (int(rng.integers(2, 9)), int(rng.integers(2, 9)))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) + rng.normal(0, rng.uniform(2, 25), (h, w)); im.paste(Image.fromarray(np.clip(n, 0, 255).astype(np.uint8)), (x0, y0))
        for _ in range(int(rng.integers(0, 6))): p = [(int(rng.integers(x0, x1)), int(rng.integers(y0, y1))) for _ in range(2)]; d.line(p, fill=int(rng.integers(0, 255)), width=int(rng.integers(1, 6)))
    elif k < 0.6:   # 図形・グラフ風
        for _ in range(int(rng.integers(2, 12))):
            a, b = sorted(rng.integers(x0, x1, 2)); c, e = sorted(rng.integers(y0, y1, 2)); g = int(rng.integers(0, 200))
            (d.rectangle if rng.random() < 0.5 else d.ellipse)([a, c, b + 1, e + 1], outline=g, fill=int(rng.integers(120, 250)) if rng.random() < 0.3 else None, width=int(rng.integers(1, 3)))
    elif k < 0.78:   # 署名・手書きの線
        for _ in range(int(rng.integers(1, 4))):
            p = np.cumsum(rng.normal(0, 1, (int(rng.integers(8, 30)), 2)) * [w / 14, h / 10], 0) + [x0 + w * 0.2, y0 + h * 0.5]; p[:, 0] = np.clip(p[:, 0], x0, x1); p[:, 1] = np.clip(p[:, 1], y0, y1); d.line([tuple(q) for q in p], fill=int(rng.integers(0, 120)), width=int(rng.integers(1, 3)), joint="curve")
    elif k < 0.9:   # バーコード・目盛り
        x = x0
        while x < x1 - 3: bw = int(rng.integers(1, 5)); d.rectangle([x, y0, x + bw, y1], fill=int(rng.integers(0, 60))); x += bw + int(rng.integers(1, 6))
    else:   # 点線・罫線だけの欄
        for yy in range(y0, y1, int(rng.integers(8, 30))):
            for xx in range(x0, x1, 6): d.line([(xx, yy), (xx + 3, yy)], fill=int(rng.integers(0, 150)))


def seal(rng, d, W, H, ign):
    """印影(字はあるが行としては読ませない → 採点しない領域)。"""
    r = int(rng.uniform(12, 45)); cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H)); g = int(rng.integers(60, 190)); (d.ellipse if rng.random() < 0.7 else d.rectangle)([cx - r, cy - r, cx + r, cy + r], outline=g, width=int(rng.integers(1, 4)))
    jf = S.JP_FONTS[int(rng.integers(len(S.JP_FONTS)))]; s = str(rng.choice(G.SUR))[:2]; fs = max(7, int(r * 0.7))
    for k, ch in enumerate(s): d.text((cx - fs / 2, cy - fs * len(s) / 2 + k * fs), ch, font=S.font(jf[0], jf[1], fs), fill=g)
    ign.append([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])


def split(rng, r, depth=0):
    x0, y0, x1, y1 = r; w, h = x1 - x0, y1 - y0
    if depth >= 3 or rng.random() < 0.25 + 0.2 * depth or (w < 220 and h < 160): return [r]
    if (h > w * 0.6 and rng.random() < 0.75) or w < 220: c = int(y0 + h * rng.uniform(0.25, 0.75)); g = int(rng.integers(4, 24)); return split(rng, (x0, y0, x1, c - g), depth + 1) + split(rng, (x0, c + g, x1, y1), depth + 1)
    c = int(x0 + w * rng.uniform(0.3, 0.7)); g = int(rng.integers(6, 30)); return split(rng, (x0, y0, c - g, y1), depth + 1) + split(rng, (c + g, y0, x1, y1), depth + 1)


def page_sample(rng, W=640, H=640):
    """→ (画像 uint8 [H, W], 行の四角形 float32 [N, 4, 2], 採点しない四角形 float32 [M, 4, 2])"""
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); quads = []; ign = []; m = int(rng.integers(0, 30))
    dense = rng.random() < 0.15   # 全面が細かい一覧表(システム出力の一覧など)
    if dense: table(rng, d, (m, m + int(rng.integers(0, 60)), W - m, H - m), quads, None, True)
    for r in ([] if dense else split(rng, (m, m, W - m, H - m))):
        k = rng.random(); r = (r[0] + 2, r[1] + 2, r[2] - 2, r[3] - 2)
        if r[2] - r[0] < 30 or r[3] - r[1] < 14: continue
        if k < 0.36: table(rng, d, r, quads, None)
        elif k < 0.64: paragraph(rng, d, r, quads, None)
        elif k < 0.78: form(rng, d, r, quads, None)
        elif k < 0.86: title(rng, d, r, quads, None)
        elif k < 0.96: picture(rng, d, r, quads, None, im)
    for _ in range(int(rng.choice([0, 0, 0, 1, 1, 2]))): seal(rng, d, W, H, ign)
    if rng.random() < 0.3: S.clutter(rng, d, W, H, 14)
    if rng.random() < 0.15: picture(rng, d, (rng.integers(0, W - 60), rng.integers(0, H - 40), 0, 0)[:2] + (int(rng.integers(60, W)), int(rng.integers(40, H))), quads, None)   # 字に重なる線など
    a = np.asarray(im); Q = np.array(quads, np.float32).reshape(-1, 4, 2); I = np.array(ign, np.float32).reshape(-1, 4, 2)
    if rng.random() < 0.13:   # 裏写り: 別のページを左右反転して薄く重ねる(行としては検出させない)
        im2 = Image.new("L", (W, H), 255); d2 = ImageDraw.Draw(im2); junk = []
        for r in split(rng, (m, m, W - m, H - m)):
            if r[2] - r[0] >= 40 and r[3] - r[1] >= 20: (table, paragraph, paragraph, form, title)[int(rng.integers(5))](rng, d2, r, junk, None)
        b = cv2.GaussianBlur(np.asarray(im2)[:, ::-1].astype(np.float32), (0, 0), rng.uniform(0.4, 1.3)); a = np.clip(a.astype(np.float32) * (1 - rng.uniform(0.06, 0.33) * (1 - b / 255.0)), 0, 255).astype(np.uint8)
    if rng.random() < 0.55:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3) if rng.random() < 0.85 else rng.uniform(-9, 9), 1.0); a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255); Q = Q @ M[:, :2].T + M[:, 2]; I = I @ M[:, :2].T + M[:, 2]
    a = S.degrade(rng, a, 0.8, th=20)
    if rng.random() < 0.03: a = 255 - a   # 全体が白黒反転(暗い画面の写し)
    return rot90(rng, a, Q, I)


def rot90(rng, a, Q, I):
    """まれに 90 度単位で回す(横倒し・逆さまのページ)。四角形の点の順は「字の向きに対して左上から時計回り」のまま。"""
    k = int(rng.choice([0, 1, 2, 3], p=[0.84, 0.06, 0.04, 0.06])); H, W = a.shape
    for _ in range(k):
        a = np.ascontiguousarray(np.rot90(a, -1)); Q = np.stack([H - 1 - Q[..., 1], Q[..., 0]], -1); I = np.stack([H - 1 - I[..., 1], I[..., 0]], -1); H, W = W, H
    return a, Q.astype(np.float32), I.astype(np.float32)


def rasterize(Q, I, H, W, s=2):
    """正解の地図を作る(s 画素ごと)。 核 = 各行の中央の帯(高さの 50%、左右は少し内側)。核のすぐ外側は採点しない。 → (核 uint8、採点しない uint8、行の高さ float32(÷32))"""
    k = np.zeros((H // s, W // s), np.uint8); ig = np.zeros_like(k); hm = np.zeros(k.shape, np.float32); fx = lambda P: np.round(P / s * 16).astype(np.int32)
    for q in I: cv2.fillPoly(ig, [fx(q)], 1, shift=4)
    ks = []
    for q in Q:
        e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = float(np.linalg.norm(e1)); h = float(np.linalg.norm(e2)); c = q.mean(0)
        if h < 4 or L < 4: cv2.fillPoly(ig, [fx(q)], 1, shift=4); continue   # 小さすぎて読めない字は採点しない
        u = e1 / L; v = e2 / h; mx = min(0.25 * h, 0.2 * L); box = lambda a, b: np.array([c - a * u - b * v, c + a * u - b * v, c + a * u + b * v, c - a * u + b * v], np.float32)
        cv2.fillPoly(ig, [fx(box(L / 2 - mx + 0.1 * h, 0.35 * h))], 1, shift=4); ks.append((box(L / 2 - mx, 0.25 * h), h))
    for b, h in ks: cv2.fillPoly(k, [fx(b)], 1, shift=4); cv2.fillPoly(hm, [fx(b)], h / 32.0, shift=4)
    ig[k > 0] = 0; return k, ig, hm


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); os.makedirs("peek", exist_ok=True); t = time.time(); n = 0
    for i in range(6):
        a, Q, I = page_sample(rng); n += len(Q); k, ig, hm = rasterize(Q, I, *a.shape); vis = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR); K = cv2.resize(k, a.shape[::-1], interpolation=cv2.INTER_NEAREST); G2 = cv2.resize(ig, a.shape[::-1], interpolation=cv2.INTER_NEAREST)
        vis[K > 0] = vis[K > 0] * 0.5 + np.array([0, 160, 0]) * 0.5; vis[G2 > 0] = vis[G2 > 0] * 0.6 + np.array([200, 120, 0]) * 0.4
        cv2.polylines(vis, [np.round(q).astype(np.int32) for q in Q], True, (0, 0, 255), 1); cv2.imwrite(f"peek/det_synth{i}.jpg", vis)
    print("6 枚", round(time.time() - t, 2), "秒 行", n); t = time.time()
    for i in range(40): a, Q, I = page_sample(rng); rasterize(Q, I, *a.shape)
    print("1 枚あたり", round((time.time() - t) / 40 * 1000), "ms")
