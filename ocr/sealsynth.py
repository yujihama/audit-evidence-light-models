"""押印の切り出し・ノイズ除去モデルの学習用に、印影つきの合成画像を作る(検証データは使わない)。
  S1 用(印影を見つける): ページの一部(75dpi 相当、カラー)と、印影の領域の地図(4画素ごと)。
  S2 用(印影だけにする): 印影のまわりの切り抜き(150dpi 相当、128x128、カラー)と、印影のインクだけの画像。
  印影の種類: 丸い認印、日付印(円 + 横線2本 + 部署・日付・氏名)、角印、小判型、四角い文字スタンプ。朱・赤が中心で、青や黒もある。
  かすれ・むら・回転をつけ、文字や罫線の上に重ねる。スキャンは カラー / 白黒濃淡 / 二値 を混ぜる。丸囲み数字や手書きの丸など、紛らわしい印影でないものも入れる。"""
import numpy as np, cv2
from PIL import Image, ImageDraw
import ocrsynth as S
G = S.G
WORDS = ["承認", "済", "検収済", "受領", "確認", "支払済", "写", "社外秘", "至急", "回覧", "控", "決裁", "受付", "照合済", "入力済", "PAID", "COPY", "RECEIVED", "検印", "出荷済", "検査合格", "APPROVED", "VOID", "CONFIDENTIAL", "URGENT", "DRAFT", "CANCELLED", "COMPLETED", "CHECKED", "POSTED", "ORIGINAL", "FINAL", "REJECTED", "VERIFIED", "ENTERED"]
DEPTS = ["経理課", "情シス課", "総務部", "営業部", "購買課", "製造部", "品証", "工事部", "管理部", "物流課", "監査室", "経理", "財務"]


def _font(rng, size, serif=None):
    c = [f for f in S.JP_FONTS if (serif is None or (any(k in f[0].lower() for k in ("mincho", "serif", "ipam", "ipaexm", "hgrm", "hgrgy", "hgrkk", "yumin")) == serif))] or S.JP_FONTS
    f = c[int(rng.integers(len(c)))]; return S.font(f[0], f[1], max(6, int(size)))


def _center_text(d, cx, cy, s, f, fill=255):
    b = d.textbbox((0, 0), s, font=f); d.text((cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2), s, font=f, fill=fill)


def render_seal(rng, scale=1.0, kind=None):
    """印影1つ。返り値: (インクの濃さ float32 [h, w] 0〜1、領域のマスク(中身を塗りつぶした形)、色 (r, g, b))。大きさは 150dpi 相当 × scale。"""
    kind = kind or str(rng.choice(["round", "round", "round", "date", "date", "square", "oval", "rect", "rect"])); D = {"round": rng.uniform(52, 100), "date": rng.uniform(110, 185), "square": rng.uniform(95, 150), "oval": rng.uniform(100, 165), "rect": rng.uniform(90, 220)}[kind] * scale
    W = int(D); H = int(D * (1.0 if kind in ("round", "date", "square") else rng.uniform(0.2, 0.62))); pad = int(0.25 * max(W, H)) + 4; im = Image.new("L", (W + 2 * pad, H + 2 * pad), 0); d = ImageDraw.Draw(im); reg = Image.new("L", im.size, 0); dr = ImageDraw.Draw(reg)
    x0, y0, x1, y1 = pad, pad, pad + W, pad + H; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; lw = max(1, int(round(D * rng.uniform(0.022, 0.05))))
    if kind in ("round", "date", "oval"):
        d.ellipse([x0, y0, x1, y1], outline=255, width=lw); dr.ellipse([x0, y0, x1, y1], fill=255)
        if kind != "date" and rng.random() < 0.2 and H > 6 * lw + 8: g = 2 * lw + 1; d.ellipse([x0 + g, y0 + g, x1 - g, y1 - g], outline=255, width=1)   # 二重の輪
    else:
        d.rectangle([x0, y0, x1, y1], outline=255, width=lw); dr.rectangle([x0, y0, x1, y1], fill=255)
        if rng.random() < 0.3 and H > 6 * lw + 8: d.rectangle([x0 + 2 * lw, y0 + 2 * lw, x1 - 2 * lw, y1 - 2 * lw], outline=255, width=1)
    if kind == "round":
        s = str(rng.choice(G.SUR)) if rng.random() < 0.85 else "".join(rng.choice(S.KANJI1, int(rng.integers(1, 4)))); n = len(s); fs = D * (0.62 if n == 1 else 0.40 if n == 2 else 0.29); f = _font(rng, fs, serif=rng.random() < 0.7)
        for k, ch in enumerate(s): _center_text(d, cx, cy + (k - (n - 1) / 2) * fs * 1.02, ch, f)
    elif kind == "date":
        dy = D * rng.uniform(0.16, 0.22); xr = np.sqrt(max((D / 2) ** 2 - dy ** 2, 1))
        for sgn in (-1, 1): d.line([(cx - xr, cy + sgn * dy), (cx + xr, cy + sgn * dy)], fill=255, width=max(1, lw - 1))
        y, m, dd = int(rng.integers(19, 28)), int(rng.integers(1, 13)), int(rng.integers(1, 29)); ds = str(rng.choice(["{y}.{m}.{d}", "'{y}.{m}.{d}", "20{y}.{m:02d}.{d:02d}", "{y}. {m}. {d}", "R{r}.{m}.{d}"])).format(y=y, m=m, d=dd, r=y - 18)
        _center_text(d, cx, cy, ds, _font(rng, D * rng.uniform(0.15, 0.2), serif=False)); _center_text(d, cx, cy - D * 0.31, str(rng.choice(DEPTS)), _font(rng, D * rng.uniform(0.12, 0.16))); _center_text(d, cx, cy + D * 0.31, str(rng.choice(G.SUR)), _font(rng, D * rng.uniform(0.14, 0.19)))
    elif kind == "square":
        n = int(rng.choice([2, 3])); s = (G.company(rng) + "之印印")[:n * n]; fs = D * 0.8 / n; f = _font(rng, fs, serif=True)
        for k, ch in enumerate(s): _center_text(d, x1 - (k // n + 0.5) * (W / n), y0 + (k % n + 0.5) * (H / n), ch, f)   # 右上から縦書き
    else:
        s = str(rng.choice(WORDS)) if rng.random() < 0.8 else G.date_str(rng, G.rand_date(rng, 2025), 3); two = rng.random() < 0.25; wid = sum(1.0 if ord(c) > 255 else 0.6 for c in s)
        f = _font(rng, min(H * (0.4 if two else 0.62), W * 0.85 / max(wid, 1)), serif=rng.random() < 0.3); _center_text(d, cx, cy - (H * 0.2 if two else 0), s, f)
        if two: s2 = G.date_str(rng, G.rand_date(rng, 2025), int(rng.integers(0, 4))); _center_text(d, cx, cy + H * 0.22, s2, _font(rng, min(H * 0.26, W * 0.85 / max(len(s2) * 0.6, 1)), serif=False))   # 下の行に日付
    ang = rng.uniform(-14, 14) if rng.random() < 0.8 else rng.uniform(-180, 180); im = im.rotate(ang, resample=Image.BICUBIC); reg = reg.rotate(ang, resample=Image.BICUBIC); a = np.asarray(im, np.float32) / 255.0; r = np.asarray(reg, np.float32) / 255.0
    # かすれ・むら
    n = cv2.GaussianBlur(rng.random(a.shape).astype(np.float32), (0, 0), rng.uniform(1.5, 6) * max(scale, 0.5)); n = (n - n.min()) / (np.ptp(n) + 1e-6); a = a * np.clip((n - rng.uniform(0.0, 0.45)) * rng.uniform(3, 12), rng.uniform(0.0, 0.5), 1.0)
    if rng.random() < 0.4: gx = np.linspace(rng.uniform(0.25, 1), 1, a.shape[1])[None]; a = a * (gx if rng.random() < 0.5 else gx[:, ::-1])
    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.9)) * rng.uniform(0.55, 1.0)
    return a, (r > 0.5), ink_color(rng)


def ink_color(rng):
    """スタンプのインクの色: 朱・赤が中心、青・緑・紫・黒もある。"""
    k = rng.random(); u = rng.uniform
    if k < 0.62: return (u(190, 245), u(15, 95), u(15, 85))
    if k < 0.74: return (u(20, 70), u(40, 90), u(140, 220))
    if k < 0.82: return (u(20, 80), u(110, 170), u(40, 100))
    if k < 0.90: return (u(100, 150), u(40, 90), u(140, 200))
    return (u(15, 60),) * 3


def _text_alpha(rng, s, fs):
    f = _font(rng, fs); im = Image.new("L", (int(fs * (len(s) + 1) * 1.1) + 8, int(fs * 1.6) + 8), 0); ImageDraw.Draw(im).text((4, 4), s, font=f, fill=255); return np.asarray(im, np.float32) / 255.0


def _put(rng, page, t, x, y, fs, color):
    """文字列を color で上書きする(白抜きの字や表の数字用)。"""
    a = _text_alpha(rng, t, max(6, fs)); H, W = page.shape[:2]; h, w = a.shape; xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if xa >= xb or ya >= yb: return
    al = a[ya - y:yb - y, xa - x:xb - x, None]; page[ya:yb, xa:xb] = page[ya:yb, xa:xb] * (1 - al) + np.array(color, np.float32) * al


def distract(rng, page, u, n=None):
    """印影と紛らわしいが印影ではないものを紙面(float32 [H, W, 3])に描く: 色つきのロゴ、見出しが色つきの表と ○× の並び、網点、暗い画面の写り込み、色文字、マーカー。u = 文字の大きさの目安(画素)。"""
    H, W = page.shape[:2]
    for _ in range(int(rng.choice([0, 1, 1, 2, 3])) if n is None else n):
        k = rng.random(); x, y = int(rng.integers(0, W)), int(rng.integers(0, H)); col = tuple(float(v) for v in ink_color(rng)); U = lambda a, b: int(rng.uniform(a, b) * u)
        if k < 0.18:   # 塗りつぶしの丸・四角(ロゴ)に白抜きの字
            r = U(1.0, 3.2)
            if rng.random() < 0.6: cv2.circle(page, (x, y), r, col, -1, cv2.LINE_AA)
            else: cv2.rectangle(page, (x - r, y - int(r * rng.uniform(0.4, 1))), (x + r, y + int(r * rng.uniform(0.4, 1))), col, -1)
            t = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), int(rng.integers(1, 4)))); fs = int(r * 1.5 / max(len(t) * 0.7, 1)); _put(rng, page, t, x - int(fs * len(t) * 0.35) - 4, y - int(fs * 0.7) - 4, fs, (250.0, 250.0, 250.0))
        elif k < 0.40:   # 表: 見出し行に色、罫線、セルに ○ × レ や数字
            cw, ch = U(1.8, 5), U(1.3, 2.2); nc, nr = int(rng.integers(2, 7)), int(rng.integers(2, 9)); light = tuple(float(v) for v in (255 - (255 - np.array(col)) * rng.uniform(0.12, 0.35))); g = float(rng.uniform(0, 110))
            if rng.random() < 0.7: cv2.rectangle(page, (x, y), (x + cw * nc, y + ch), light, -1)
            for i in range(nr + 1): cv2.line(page, (x, y + i * ch), (x + cw * nc, y + i * ch), (g, g, g), 1)
            for j in range(nc + 1): cv2.line(page, (x + j * cw, y), (x + j * cw, y + nr * ch), (g, g, g), 1)
            for i in range(1, nr):
                for j in range(nc):
                    q = rng.random(); c0 = (x + j * cw + cw // 2, y + i * ch + ch // 2); r = max(2, int(ch * 0.3))
                    if q < 0.25: cv2.circle(page, c0, r, (g, g, g), 1, cv2.LINE_AA)
                    elif q < 0.33: cv2.line(page, (c0[0] - r, c0[1] - r), (c0[0] + r, c0[1] + r), (g, g, g), 1, cv2.LINE_AA); cv2.line(page, (c0[0] - r, c0[1] + r), (c0[0] + r, c0[1] - r), (g, g, g), 1, cv2.LINE_AA)
                    elif q < 0.6: _put(rng, page, str(int(rng.integers(0, 9999))), c0[0] - r * 2, c0[1] - r - 4, int(ch * 0.55), (g, g, g))
        elif k < 0.52:   # 網点・網かけ
            w, h = U(3, 12), U(2, 8); pit = int(rng.integers(2, 6)); reg = page[y:y + h, x:x + w]
            if reg.size: m = np.zeros(reg.shape[:2], bool); m[::pit, ::pit] = True; m[pit // 2::pit, pit // 2::pit] = rng.random() < 0.5; reg[m] = float(rng.uniform(0, 120))
        elif k < 0.66:   # 暗い画面・写真の写り込み(暗い塗り + 明るい線)
            w, h = U(4, 14), U(3, 10); dark = np.array([rng.uniform(10, 90), rng.uniform(30, 110), rng.uniform(20, 100)]) * rng.uniform(0.5, 1.2); cv2.rectangle(page, (x, y), (x + w, y + h), tuple(float(v) for v in dark), -1)
            for _ in range(int(rng.integers(2, 9))): yy = y + int(rng.integers(0, max(h, 1))); xx = x + int(rng.integers(0, max(w // 2, 1))); cv2.line(page, (xx, yy), (xx + int(rng.integers(u, max(w // 2, u + 1))), yy), (230.0, 235.0, 230.0), max(1, u // 8))
        elif k < 0.86:   # 色文字(枠のない赤字・青字。印影ではない)
            t = str(rng.choice(WORDS + ["重要", "注意", "訂正", "要確認", "再提出"])) if rng.random() < 0.5 else S.code(rng); stamp(page, _text_alpha(rng, t, rng.uniform(0.8, 2.4) * u), col, x, y)
        else:   # マーカー・太い色の下線
            w, h = U(3, 12), U(0.3, 1.3); reg = page[y:y + h, x:x + w]
            if reg.size: reg[:] = reg * (np.array([255, rng.uniform(200, 255), rng.uniform(80, 200)]) / 255.0)


def background(rng, W, H, fs_range):
    """文字・罫線・紛らわしい図形のある紙面(カラー float32 [H, W, 3] 0〜255)。"""
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); y = int(rng.integers(-10, 20)); fs0 = int(rng.integers(*fs_range)); jf = S.JP_FONTS[int(rng.integers(len(S.JP_FONTS)))]
    while y < H:
        fs = fs0 if rng.random() < 0.7 else int(rng.integers(*fs_range)); x = int(rng.integers(-20, W // 2))
        if rng.random() < 0.2: y += int(fs * rng.uniform(1, 5)); continue
        while x < W:
            _, x = S.draw_line(rng, d, x, y, S.rand_line(rng, int(rng.integers(3, 26))), fs, jf, None, 0); x += int(fs * rng.uniform(0.6, 8))
            if rng.random() < 0.4: break
        y += int(fs * rng.uniform(1.05, 3))
    for _ in range(int(rng.integers(0, 8))):   # 罫線・枠
        g = int(rng.integers(0, 120)); x, yy = int(rng.integers(0, W)), int(rng.integers(0, H))
        if rng.random() < 0.5: d.line([(0, yy), (W, yy)], fill=g, width=int(rng.integers(1, 3)))
        else: d.rectangle([x, yy, x + int(rng.integers(20, W // 2)), yy + int(rng.integers(12, H // 3))], outline=g, width=int(rng.integers(1, 3)))
    for _ in range(int(rng.integers(0, 4))):   # 印影でない丸・だ円(丸囲み数字、チェック欄、手書きの丸)
        r = int(rng.uniform(0.5, 1.6) * fs0); x, yy = int(rng.integers(0, W)), int(rng.integers(0, H)); d.ellipse([x - r * rng.uniform(1, 2.2), yy - r, x + r * rng.uniform(1, 2.2), yy + r], outline=int(rng.integers(0, 90)), width=int(rng.integers(1, 3)))
        if rng.random() < 0.5: _center_text(d, x, yy, str(int(rng.integers(1, 20))), S.font(jf[0], jf[1], max(6, int(r * 1.2))), fill=0)
    c = (255.0 - np.asarray(im, np.float32))[:, :, None] / 255.0; paper = np.array([rng.uniform(232, 255)] * 3) + rng.uniform(-6, 6, 3); ink = np.array([rng.uniform(0, 70)] * 3) + (np.array([0, 10, 60]) if rng.random() < 0.1 else 0)
    return paper * (1 - c) + ink * c


def stamp(page, a, col, x, y):
    """紙面に印影を重ねる(乗算。下の文字は透けて残る)。"""
    H, W = page.shape[:2]; h, w = a.shape; xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if xa >= xb or ya >= yb: return
    al = a[ya - y:yb - y, xa - x:xb - x, None]; reg = page[ya:yb, xa:xb]; page[ya:yb, xa:xb] = reg * (1 - al) + reg * (np.array(col) / 255.0) * al


def scan(rng, page):
    """カラー / 白黒濃淡 / 二値 のスキャン風にする。返り値 uint8 [H, W, 3](BGR ではなく RGB)。"""
    p = np.clip(page, 0, 255).astype(np.float32); k = rng.random()
    if rng.random() < 0.6: p = cv2.GaussianBlur(p, (0, 0), rng.uniform(0.3, 1.1))
    if rng.random() < 0.6: p = p + rng.normal(0, rng.uniform(1, 10), p.shape)
    if k > 0.5:   # 色を落とす
        g = p @ np.array([0.299, 0.587, 0.114], np.float32)
        if k > 0.85: t = rng.uniform(120, 200); g = cv2.GaussianBlur(np.where(g > t, 255.0, 0.0).astype(np.float32), (0, 0), rng.uniform(0.3, 0.7))
        p = np.repeat(g[:, :, None], 3, 2)
    p = np.clip(p, 0, 255).astype(np.uint8)
    if rng.random() < 0.7: p = cv2.imdecode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 95))])[1], cv2.IMREAD_COLOR)
    return p


def page_sample(rng, W=512, H=512, stride=4):
    """S1 用: (画像 uint8 [H, W, 3]、領域の地図 int64 [H/4, W/4](1 = 印影、0 = 背景、-1 = 縁で採点しない))。75dpi 相当。"""
    page = background(rng, W, H, (6, 22)); mask = np.zeros((H, W), np.uint8); distract(rng, page, 12)
    for _ in range(int(rng.choice([0, 0, 1, 1, 1, 2, 3, 4]))):
        a, r, col = render_seal(rng, scale=0.5 * rng.uniform(0.85, 1.25)); x, y = int(rng.integers(-a.shape[1] // 3, W - a.shape[1] // 2)), int(rng.integers(-a.shape[0] // 3, H - a.shape[0] // 2)); stamp(page, a, col, x, y)
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + a.shape[1], W), min(y + a.shape[0], H)
        if xa < xb and ya < yb: mask[ya:yb, xa:xb] |= r[ya - y:yb - y, xa - x:xb - x].astype(np.uint8)
    for _ in range(int(rng.integers(0, 3))):   # 赤い手書きの丸・下線(印影ではない)
        cv2.ellipse(page, (int(rng.integers(0, W)), int(rng.integers(0, H))), (int(rng.integers(12, 60)), int(rng.integers(6, 24))), float(rng.uniform(-20, 20)), 0, 360, (float(rng.uniform(190, 240)), 40.0, 40.0), int(rng.integers(1, 3)))
    img = scan(rng, page); m = cv2.resize(mask, (W // stride, H // stride), interpolation=cv2.INTER_AREA).astype(np.float32); t = np.where(m > 0.7, 1, np.where(m < 0.05, 0, -1)).astype(np.int64)
    return img, t


def crop_sample(rng, S_=128):
    """S2 用: (切り抜き uint8 [128, 128, 3]、印影のインクだけ float32 [128, 128] 0〜1)。150dpi 相当の印影を、枠に余白つきで入れて 128 に縮める。"""
    if rng.random() < 0.3:   # 印影のない切り抜き: 何も出さないのが正解
        side = int(rng.uniform(90, 330)); page = background(rng, side, side, (13, 40)); distract(rng, page, 24, n=int(rng.integers(1, 4)))
        return cv2.resize(scan(rng, page), (S_, S_), interpolation=cv2.INTER_AREA), np.zeros((S_, S_), np.float32)
    a, r, col = render_seal(rng, scale=rng.uniform(0.8, 1.2)); wide = rng.random() < 0.35; side = int(max(a.shape) * (rng.uniform(1.15, 2.6) if wide else rng.uniform(0.75, 1.15))) + 8; page = background(rng, side, side, (13, 40)); tgt = np.zeros((side, side), np.float32)
    if rng.random() < 0.3: distract(rng, page, 24, n=1)
    if wide: x, y = int(rng.integers(-a.shape[1] // 8, side - a.shape[1] * 7 // 8 + 1)), int(rng.integers(-a.shape[0] // 8, side - a.shape[0] * 7 // 8 + 1))
    else: x, y = (side - a.shape[1]) // 2 + int(rng.uniform(-0.1, 0.1) * side), (side - a.shape[0]) // 2 + int(rng.uniform(-0.1, 0.1) * side)

    def put(a, col, x, y):
        stamp(page, a, col, x, y); xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + a.shape[1], side), min(y + a.shape[0], side)
        if xa < xb and ya < yb: tgt[ya:yb, xa:xb] = np.maximum(tgt[ya:yb, xa:xb], a[ya - y:yb - y, xa - x:xb - x])
    if rng.random() < (0.45 if wide else 0.15): a2, _, c2 = render_seal(rng, scale=rng.uniform(0.8, 1.2)); put(a2, c2, int(rng.integers(-a2.shape[1] // 2, side - a2.shape[1] // 2)), int(rng.integers(-a2.shape[0] // 2, side - a2.shape[0] // 2)))   # 隣の印影・重なった印影
    put(a, col, x, y)
    img = cv2.resize(scan(rng, page), (S_, S_), interpolation=cv2.INTER_AREA); return img, np.clip(cv2.resize(tgt, (S_, S_), interpolation=cv2.INTER_AREA) * 1.6, 0, 1)


if __name__ == "__main__":
    import os, time
    rng = np.random.default_rng(0); os.makedirs("peek", exist_ok=True); t = time.time(); P = [page_sample(rng) for _ in range(6)]; print("page ms", (time.time() - t) / 6 * 1000); t = time.time(); C = [crop_sample(rng) for _ in range(16)]; print("crop ms", (time.time() - t) / 16 * 1000)
    row = []
    for img, m in P[:3]: v = img.copy(); mm = cv2.resize((m == 1).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST); v[mm > 0] = (v[mm > 0] * 0.6 + np.array([0, 255, 0]) * 0.4).astype(np.uint8); row.append(v)
    cv2.imwrite("peek/seal_pages.jpg", cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
    cv2.imwrite("peek/seal_crops.png", cv2.cvtColor(np.concatenate([np.concatenate([c[0] for c in C[:8]], 1), np.concatenate([np.repeat((255 - c[1][:, :, None] * 255).astype(np.uint8), 3, 2) for c in C[:8]], 1), np.concatenate([c[0] for c in C[8:]], 1), np.concatenate([np.repeat((255 - c[1][:, :, None] * 255).astype(np.uint8), 3, 2) for c in C[8:]], 1)]), cv2.COLOR_RGB2BGR))
