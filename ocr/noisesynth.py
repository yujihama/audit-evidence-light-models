"""ノイズ検知モデル(管理簿 7-28 節)の学習用ページを作る。検証データは使わない(字は合成、ノイズは計算で描く)。
  もとのページは行検出の学習用と同じ作り(detsynth2.page_sample)。そこへ、点・紙の地模様・かすれ線・網点・しわ・しみ・影・暗い写真・感熱紙の薄れ・水ぬれ・粗い画像・コピーの汚れ・書き込み・とじ穴・撮影(机と傾き)を、
  種類と強さを乱数で変えて重ねる(4 割のページは何も重ねない)。どのノイズが「余計な行」を生むかは人が決めず、できたページを general で実際に読んで数える(正解 = 字のない場所に出た行の位置)。
  1) 作る:   python noisesynth.py gen OUT_DIR N [SEED0=0] [--procs 12]   → OUT_DIR/NNNNN.jpg と NNNNN.npz(行の四角形 Q、採点しない四角形 I、重ねたノイズの名前 ops)
  2) 数える: python noisesynth.py label OUT_DIR [--workers 12] [--arm general]   → OUT_DIR/labels.ARM.json({名前: {"n": 行の数, "junk": [[x, y], …] 字のない場所に出た行の中心, "sec"}})
  3) 見る:   python noisesynth.py peek [SEED]                             → peek/noise_*.jpg(ノイズの種類ごとの見本)"""
import glob, json, os, sys, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))


def field(rng, h, w, cells, interp=cv2.INTER_CUBIC):
    """ゆっくり変わる乱数の地図(0〜1)。cells = 長辺あたりの山の数"""
    c = max(2, int(cells)); m = max(h, w); return np.clip(cv2.resize(rng.random((max(2, round(c * h / m)) + 1, max(2, round(c * w / m)) + 1)).astype(np.float32), (w, h), interpolation=interp), 0, 1)


def bg_of(a): return float(np.percentile(a[::8, ::8], 90))


def specks(rng, a):
    """点(ごま塩・コピーのごみ・紙のごみ): 濃い点 / 薄い点、まばら〜密、ところどころに固まることもある"""
    h, w = a.shape; dens = 10 ** rng.uniform(-3.8, -1.7); m = rng.random((h, w), dtype=np.float32)
    if rng.random() < 0.5: dens = dens * field(rng, h, w, rng.integers(2, 9)) ** rng.uniform(1, 4) * 2
    mask = (m < dens).astype(np.uint8); k = int(rng.choice([1, 1, 1, 2, 2, 3]))
    if k > 1: mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k) if rng.random() < 0.7 else (k + int(rng.integers(1, 4)), 1)))
    bg = bg_of(a); val = rng.uniform(0, 90) if rng.random() < 0.55 else bg - rng.uniform(8, 70); v = np.where(mask > 0, val + rng.normal(0, 8, (h, w)), 255.0).astype(np.float32)
    if rng.random() < 0.5: v = cv2.GaussianBlur(v, (0, 0), rng.uniform(0.3, 0.9))
    return np.minimum(a, v)


def grain(rng, a):
    """粒のノイズ(暗い場所で撮った写真、粗い複写)"""
    n = rng.normal(0, 1, a.shape).astype(np.float32)
    if rng.random() < 0.5: n = cv2.GaussianBlur(n, (0, 0), rng.uniform(0.4, 1.3)); n /= n.std() + 1e-6
    return a + n * rng.uniform(3, 28)


def texture(rng, a):
    """紙の地模様(繊維・むら・再生紙の点)"""
    h, w = a.shape; out = a
    for _ in range(int(rng.integers(1, 4))):
        s = rng.uniform(0.6, 5); n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), s); n /= n.std() + 1e-6
        if rng.random() < 0.4: n = np.maximum(n - rng.uniform(0.8, 2.2), 0); n /= n.max() + 1e-6; out = out - n * rng.uniform(15, 90)   # まばらな濃い点(再生紙)
        else: out = out - np.abs(n) * rng.uniform(3, 22)
    return out


def streaks(rng, a):
    """かすれ線・すじ(FAX の横すじ、コピーの縦すじ)"""
    h, w = a.shape; out = a.copy(); horiz = rng.random() < 0.7; n = int(rng.integers(3, 70))
    for _ in range(n):
        dark = rng.random() < 0.75; v = rng.uniform(0, 140) if dark else 255.0; t = int(rng.choice([1, 1, 1, 2, 3]))
        if horiz: y = int(rng.integers(0, h - t)); x0 = int(rng.integers(0, w)); x1 = min(w, x0 + int(rng.integers(20, w))); seg = out[y:y + t, x0:x1]
        else: x = int(rng.integers(0, w - t)); y0 = int(rng.integers(0, h)); y1 = min(h, y0 + int(rng.integers(20, h))); seg = out[y0:y1, x:x + t]
        keep = rng.random(seg.shape) < rng.uniform(0.3, 1.0); seg[keep] = np.minimum(seg[keep], v) if dark else v
    return out


def halftone(rng, a):
    """灰色の地が点の模様になる(FAX・新聞のような網点)。字は黒のまま"""
    h, w = a.shape; lvl = rng.uniform(0.8, 0.98) * (1 - rng.uniform(0, 0.25) * field(rng, h, w, rng.integers(2, 6))) if rng.random() < 0.5 else rng.uniform(0.82, 0.98); k = int(rng.choice([1, 1, 2]))
    if rng.random() < 0.6: B = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32); T = np.kron((B + 0.5) / 16, np.ones((k, k), np.float32)); T = np.tile(T, (h // T.shape[0] + 1, w // T.shape[1] + 1))[:h, :w]
    else: T = cv2.resize(rng.random((h // k + 1, w // k + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    out = np.where(np.clip(a / 255.0, 0, 1) * lvl > T, 255.0, 0.0).astype(np.float32)
    return cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.7)) if rng.random() < 0.5 else out


def binarize(rng, a):
    """白黒 2 値(FAX・古いコピー)。むらがあると暗い側が黒くつぶれる"""
    h, w = a.shape; b = a + (field(rng, h, w, rng.integers(2, 7)) - 0.5) * rng.uniform(0, 120) + rng.normal(0, rng.uniform(2, 30), (h, w)); return np.where(b > rng.uniform(110, 200), 255.0, 0.0).astype(np.float32)


def crumple(rng, a):
    """しわ・折り目: 面ごとに明るさが変わり、折れ線が濃く(または明るく)出る"""
    h, w = a.shape; sh = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 4))): sh += (field(rng, h, w, rng.integers(3, 14), cv2.INTER_LINEAR) - 0.5) * rng.uniform(0.1, 0.5)
    out = a * (1 + sh - rng.uniform(0, 0.15)); lines = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(2, 30))):
        p = rng.uniform(0, 1, (2, 2)) * [w, h]; cv2.line(lines, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), float(rng.uniform(-1, 0.5)), int(rng.integers(1, 3)), cv2.LINE_AA)
    return out + cv2.GaussianBlur(lines, (0, 0), rng.uniform(0.4, 1.5)) * rng.uniform(20, 90)


def stain(rng, a):
    """しみ(コーヒーの輪など): 中が少し暗く、ふちが濃い"""
    h, w = a.shape; out = a
    for _ in range(int(rng.integers(1, 4))):
        f = field(rng, h, w, rng.integers(3, 10)); t = rng.uniform(0.55, 0.8); e = rng.uniform(0.01, 0.04); out = out - (f > t) * rng.uniform(5, 45) - (np.abs(f - t) < e) * rng.uniform(10, 70)
    return out


def shadow(rng, a):
    """影・照明のむら: 片側が暗い、四すみが暗い"""
    h, w = a.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); out = a
    if rng.random() < 0.7: th = rng.uniform(0, 2 * np.pi); d = (xx - rng.uniform(0, w)) * np.cos(th) + (yy - rng.uniform(0, h)) * np.sin(th); out = out * (1 - rng.uniform(0.15, 0.65) / (1 + np.exp(-d / rng.uniform(3, 200))))
    if rng.random() < 0.5: r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h); out = out * (1 - rng.uniform(0.2, 0.9) * np.clip(r - rng.uniform(0.2, 0.45), 0, 1) * 2)
    return out


def dim(rng, a):
    """暗い場所で撮った写真: 全体が暗く、粒が乗る"""
    return grain(rng, a * rng.uniform(0.3, 0.75) + rng.uniform(0, 25))


def fade(rng, a):
    """感熱紙の薄れ: 字がところどころ薄くなり、地に薄い点が出る"""
    h, w = a.shape; lo = rng.uniform(0.08, 0.5); f = lo + (1 - lo) * field(rng, h, w, rng.integers(2, 10)) ** rng.uniform(0.5, 2); out = 255 - (255 - a) * f - rng.uniform(0, 30)
    return specks(rng, out) if rng.random() < 0.5 else texture(rng, out)


def wet(rng, a):
    """水ぬれ: ぬれた所だけ字がにじんで太り、紙が波打って暗くなる"""
    h, w = a.shape; m = np.clip((field(rng, h, w, rng.integers(2, 8)) - rng.uniform(0.35, 0.6)) * 8, 0, 1); b = cv2.GaussianBlur(cv2.erode(a, np.ones((int(rng.integers(2, 5)),) * 2, np.uint8)), (0, 0), rng.uniform(0.8, 3))
    out = a * (1 - m) + b * m - m * rng.uniform(0, 35); return out + (field(rng, h, w, rng.integers(8, 40), cv2.INTER_LINEAR) - 0.5) * rng.uniform(5, 50) * (0.3 + m)


def lowres(rng, a):
    """粗い画像・強い JPEG"""
    h, w = a.shape; f = rng.uniform(0.25, 0.65); b = cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.8: b = cv2.imdecode(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(4, 35))])[1], cv2.IMREAD_GRAYSCALE)
    return cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR if rng.random() < 0.6 else cv2.INTER_CUBIC).astype(np.float32)


def copyfx(rng, a):
    """コピーのコピー: 線が太り、端が黒くなり、ごみとすじが乗る"""
    h, w = a.shape; out = cv2.erode(a, np.ones((int(rng.integers(2, 4)),) * 2, np.uint8)) if rng.random() < 0.7 else a; out = 255 * np.clip(out / 255.0, 0, 1) ** rng.uniform(1.0, 2.5)
    for _ in range(int(rng.integers(0, 3))):
        bw = int(rng.integers(10, 140)); ramp = np.linspace(rng.uniform(0.0, 0.5), 1, bw, dtype=np.float32) ** rng.uniform(0.5, 2); side = int(rng.integers(4))
        if side == 0: out[:, :bw] *= ramp[None]
        elif side == 1: out[:, w - bw:] *= ramp[None, ::-1]
        elif side == 2: out[:bw] *= ramp[:, None]
        else: out[h - bw:] *= ramp[::-1, None]
    out = specks(rng, out)
    return streaks(rng, out) if rng.random() < 0.5 else out


def marks(rng, a):
    """書き込み: ペンのなぐり書き・丸、マーカーの帯"""
    h, w = a.shape; out = a.copy()
    for _ in range(int(rng.integers(1, 6))):
        if rng.random() < 0.4: y = int(rng.integers(0, h - 40)); x0 = int(rng.integers(0, w - 60)); out[y:y + int(rng.integers(12, 40)), x0:x0 + int(rng.integers(60, w))] *= rng.uniform(0.7, 0.95)   # マーカー
        elif rng.random() < 0.5: c = (int(rng.integers(0, w)), int(rng.integers(0, h))); cv2.ellipse(out, c, (int(rng.integers(15, 160)), int(rng.integers(10, 70))), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(20, 150)), int(rng.integers(1, 4)), cv2.LINE_AA)
        else: p = np.cumsum(rng.normal(0, 1, (int(rng.integers(8, 60)), 2)) * rng.uniform(4, 40), 0) + [rng.uniform(0, w), rng.uniform(0, h)]; cv2.polylines(out, [p.astype(np.int32)], False, float(rng.uniform(20, 150)), int(rng.integers(1, 4)), cv2.LINE_AA)
    return out


def punch(rng, a):
    """とじ穴と、とじ側の影"""
    h, w = a.shape; out = a.copy(); x = int(rng.uniform(0.02, 0.07) * w); r = int(rng.uniform(0.008, 0.016) * h)
    for y in (rng.uniform(0.25, 0.45) * h, rng.uniform(0.55, 0.75) * h): cv2.circle(out, (x, int(y)), r, float(rng.uniform(0, 120)), -1, cv2.LINE_AA)
    bw = int(rng.integers(20, 160)); out[:, :bw] *= np.linspace(rng.uniform(0.2, 0.7), 1, bw, dtype=np.float32)[None]; return out


def blur(rng, a):
    """ピンぼけ・手ぶれ"""
    if rng.random() < 0.6: return cv2.GaussianBlur(a, (0, 0), rng.uniform(1.0, 3.2))
    k = int(rng.integers(5, 16)); K = np.zeros((k, k), np.float32); K[k // 2] = 1.0 / k; return cv2.filter2D(a, -1, cv2.warpAffine(K, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0), (k, k)))


def relief(rng, a):
    """紙の細かい凹凸(感熱紙・和紙の地、細かいしわの影): ぼかした乱数の傾きを明暗にし、濃いところは点になる"""
    h, w = a.shape; n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(0.8, 3.0)); th = rng.uniform(0, 2 * np.pi)
    e = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3) * np.cos(th) + cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3) * np.sin(th); e /= e.std() + 1e-6; out = a + e * rng.uniform(3, 18) - rng.uniform(0, 25)
    if rng.random() < 0.6: f = np.maximum(e - rng.uniform(1.5, 2.8), 0); out = out - f / (f.max() + 1e-6) * rng.uniform(30, 150)
    return out


def blots(rng, a):
    """不規則な汚れ: 大小の黒い塊・かすれ、引っかき傷、ひび"""
    h, w = a.shape; out = a.copy()
    for _ in range(int(rng.integers(1, 3))):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(1.0, 6.0)); n /= n.std() + 1e-6; m = np.clip((n - rng.uniform(2.2, 3.4)) * rng.uniform(1, 4), 0, 1)
        if rng.random() < 0.5: m = m * np.clip(field(rng, h, w, rng.integers(2, 8)) ** rng.uniform(1, 3) * 2, 0, 1)
        out = out * (1 - m) + m * rng.uniform(0, 110)
    L = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(0, 80))):
        x, y = rng.uniform(0, w), rng.uniform(0, h); th = rng.uniform(0, np.pi); l = rng.uniform(3, 60); cv2.line(L, (int(x), int(y)), (int(x + l * np.cos(th)), int(y + l * np.sin(th))), 1.0, int(rng.choice([1, 1, 2, 3])), cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 4))):
        q = np.cumsum(rng.normal(0, 1, (int(rng.integers(20, 200)), 2)) * rng.uniform(2, 8) + rng.normal(0, 1, 2) * 4, 0) + [rng.uniform(0, w), rng.uniform(0, h)]; cv2.polylines(L, [q.astype(np.int32)], False, 1.0, 1, cv2.LINE_AA)
    return out * (1 - L) + L * rng.uniform(0, 120)


def photo(rng, a, Q, I):
    """机の上の紙を斜めから撮った写真: 少しゆがみ、まわりに机が見える"""
    h, w = a.shape; j = rng.uniform(0.0, 0.07); src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); dst = (src + rng.uniform(0, j, (4, 2)) * [w, h] * [[1, 1], [-1, 1], [-1, -1], [1, -1]]).astype(np.float32); M = cv2.getPerspectiveTransform(src, dst)
    desk = np.clip(rng.uniform(20, 170) + cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(0.5, 6)) * rng.uniform(0, 400), 0, 255); m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (w, h)); out = cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_LINEAR) * m + desk * (1 - m)
    tr = lambda P: cv2.perspectiveTransform(P.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 4, 2) if len(P) else P
    return out, tr(Q), tr(I)


OPS = dict(specks=specks, grain=grain, texture=texture, streaks=streaks, halftone=halftone, binarize=binarize, crumple=crumple, stain=stain, shadow=shadow, dim=dim, fade=fade, wet=wet, lowres=lowres, copyfx=copyfx, marks=marks, punch=punch, blur=blur, relief=relief, blots=blots)
ORDER = ["marks", "punch", "wet", "fade", "crumple", "stain", "texture", "relief", "blots", "photo", "shadow", "dim", "blur", "grain", "copyfx", "specks", "streaks", "binarize", "halftone", "lowres"]   # 紙の上のもの → 紙のいたみ → 撮り方 → 機械のノイズ
WEIGHT = dict(specks=3, grain=1.5, texture=3, streaks=1.5, halftone=1, binarize=1, crumple=2.5, stain=1.5, shadow=1.5, dim=1.5, fade=1.5, wet=1.5, lowres=1.5, copyfx=2, marks=1, punch=0.7, blur=1, photo=1.5, relief=5, blots=5)   # relief・blots は、読みにくくしたページ(imggen/editj)での見逃しを見て足した(2 回目に作るページから入る)


def sample(rng, clean=None):
    """→ (画像 uint8 [H, W], 行の四角形 [N, 4, 2], 採点しない四角形 [M, 4, 2], 重ねたノイズの名前)。ページの大きさは長辺 1100〜2600 画素(多くは 150dpi の A4 に近い大きさ)"""
    import detsynth2 as D2
    L = int(rng.choice([rng.integers(1100, 1500), rng.integers(1500, 1900), rng.integers(1500, 1900), rng.integers(1900, 2600)])); S_ = int(L / rng.uniform(1.3, 1.5)); W, H = (S_, L) if rng.random() < 0.8 else (L, S_); W, H = W // 32 * 32, H // 32 * 32
    a, Q, I = D2.page_sample(rng, W=W, H=H, p_small=0.3, p_vert=0.2); a = a.astype(np.float32); clean = rng.random() < 0.4 if clean is None else clean; names = []
    if not clean:
        ks = list(WEIGHT); p = np.array([WEIGHT[k] for k in ks]); names = sorted(rng.choice(ks, int(rng.choice([1, 1, 2, 2, 3])), replace=False, p=p / p.sum()), key=ORDER.index)
        for k in names:
            if k == "photo": a, Q, I = photo(rng, a, Q, I)
            else: a = OPS[k](rng, np.clip(a, 0, 255).astype(np.float32))
    return np.clip(a, 0, 255).astype(np.uint8), Q.astype(np.float32), I.astype(np.float32), names


def _gen(job):
    out, i, seed = job; import pin
    rng = np.random.default_rng(seed); a, Q, I, names = sample(rng); cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])[1].tofile(os.path.join(out, "%05d.jpg" % i)); np.savez(os.path.join(out, "%05d.npz" % i), Q=Q, I=I, ops=",".join(names)); return i


def inside(c, quads, grow=3.0, gy=1.35):
    """点 c が、どれかの四角形(少し広げたもの)の中か"""
    for q in quads:
        m = q.mean(0); e = (m + (q - m) * gy).astype(np.float32)
        if cv2.pointPolygonTest(e, (float(c[0]), float(c[1])), True) >= -grow: return True
    return False


_OCR = None


def _init(arm):
    global _OCR
    os.chdir(HERE); sys.path.insert(0, HERE); import pin
    from checks import OcrPlus
    _OCR = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=1, profile=arm)


def kept_boxes(g):
    """読み取りを省いた数え方: 行検出の枠のうち、行の確認で「字ではない」(確率が check.drop 以上)とされなかったもの。→ (残る枠の中心 [N, 2], 検出した枠の数)
      本物の読み取りは、「字ではない」行でも読みの自信が高ければ残し、読みが空の行は落とす。その分だけ違う(検証データ C で、本物との差を確かめた)。"""
    from ocr_pipe import crop, order
    o = _OCR; Q = o.det(g, up=o.up)
    if len(Q) == 0: return np.zeros((0, 2), np.float32), 0
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q; W0 = g.shape[1]
    if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], W0 - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q, o.pol, o.vertical == "restack") for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]
    if not keep: return np.zeros((0, 2), np.float32), len(Q)
    P = o.chk([cr[k] for k in keep]); ok = [keep[k] for k in range(len(keep)) if P[k, 2] < o.drop]; return Q[ok].mean(1) if ok else np.zeros((0, 2), np.float32), len(Q)


def _lab(f):
    t = time.time(); g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); C, nq = kept_boxes(g); z = np.load(f[:-4] + ".npz"); G = list(z["Q"]) + list(z["I"])
    return os.path.basename(f)[:-4], {"n": int(len(C)), "det": int(nq), "junk": [[round(float(c[0]), 1), round(float(c[1]), 1)] for c in C if not inside(c, G)], "gt": int(len(z["Q"])), "ops": str(z["ops"]), "sec": round(time.time() - t, 2), "w": int(g.shape[1]), "h": int(g.shape[0])}


def _srcq(f):
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); return os.path.basename(f)[:-4], [q for q in _OCR.det(g, up=_OCR.up)]


def _cen(f):
    t = time.time(); g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); C, nq = kept_boxes(g); return f, C, int(nq), round(time.time() - t, 2)


def _cnt(f):
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); C, nq = kept_boxes(g); return f, int(len(C)), int(nq)


if __name__ == "__main__":
    mode = sys.argv[1]; a = sys.argv[2:]; opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    if mode == "gen":
        import multiprocessing as mp
        out, n = a[0], int(a[1]); s0 = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 0; os.makedirs(out, exist_ok=True); t = time.time()
        with mp.Pool(opt("--procs", 12)) as pool:
            for k, i in enumerate(pool.imap_unordered(_gen, [(out, i, 1000003 * 7 + i) for i in range(s0, s0 + n)], chunksize=4)):
                if k % 500 == 0: print(k, n, round(time.time() - t), "秒", flush=True)
        print("GEN DONE", n, round(time.time() - t), "秒", flush=True)
    elif mode == "label":   # 速い数え方(読み取りを省く)。学習の正解はこれで作る
        import multiprocessing as mp
        out = a[0]; arm = opt("--arm", "general"); files = sorted(glob.glob(os.path.join(out, "*.jpg"))); res = {}; t = time.time(); dst = os.path.join(out, f"labels.{arm}.json")
        with mp.Pool(opt("--workers", 12), initializer=_init, initargs=(arm,)) as pool:
            for k, (name, r) in enumerate(pool.imap_unordered(_lab, files, chunksize=2)):
                res[name] = r
                if k % 500 == 0: print(k, len(files), round(time.time() - t), "秒", flush=True)
        json.dump(res, open(dst, "w")); print("LABEL DONE", len(res), round(time.time() - t), "秒", flush=True)
    elif mode == "label_edit":   # 見た目だけ変えたページ(imggen/editj)の正解: 元のきれいなページで見つかった枠のどれにも入らない行 = 余計な行。ページの形が変わる見た目(photo・punch)は数えない(余計な行はほとんど出ない)
        import multiprocessing as mp
        src, edit = a[0], a[1]; arm = opt("--arm", "general"); S = sorted(glob.glob(os.path.join(src, "p*.png"))); E = sorted(glob.glob(os.path.join(edit, "p*.jpg"))); t = time.time(); res = {}
        with mp.Pool(opt("--workers", 12), initializer=_init, initargs=(arm,)) as pool:
            SQ = dict(pool.imap_unordered(_srcq, S, chunksize=2)); print("元のページ", len(SQ), round(time.time() - t), "秒", flush=True)
            for f, C, nq, sec in pool.imap_unordered(_cen, E, chunksize=2):
                name = os.path.basename(f)[:-4]; pid, st = name.split("_"); G = SQ[pid]; res[name] = {"n": len(C), "det": nq, "junk": [] if st in ("photo", "punch") else [[round(float(c[0]), 1), round(float(c[1]), 1)] for c in C if not inside(c, G, grow=6.0, gy=1.5)], "gt": len(G), "ops": st, "sec": sec}
        json.dump(res, open(os.path.join(edit, f"labels.{arm}.json"), "w")); print("LABEL DONE", len(res), round(time.time() - t), "秒", flush=True)
    elif mode == "count":   # 速い数え方が本物の読み取りとどれだけ合うかを確かめる用: 画像の一覧 → {ファイル: [残る枠の数, 検出した枠の数]}
        import multiprocessing as mp
        files = [f for f in a[1:] if not f.startswith("--") and os.path.exists(f)]; arm = opt("--arm", "general")
        with mp.Pool(opt("--workers", 8), initializer=_init, initargs=(arm,)) as pool: res = {f: [n, q] for f, n, q in pool.imap_unordered(_cnt, files)}
        json.dump(res, open(a[0], "w")); print("COUNT DONE", len(res))
    elif mode == "label_full":   # 本物の読み取りで数える(遅い。ノイズの多いページでは 1 ページに何分もかかる)
        from page_pool import PagePool
        out = a[0]; arm = opt("--arm", "general"); files = sorted(glob.glob(os.path.join(out, "*.jpg"))); res = {}; t = time.time(); dst = os.path.join(out, f"labels.{arm}.json")
        with PagePool(workers=opt("--workers", 12), profile=arm) as pool:
            for k, (f, r) in enumerate(zip(files, pool.map(files))):
                name = os.path.basename(f)[:-4]; z = np.load(f[:-4] + ".npz"); G = list(z["Q"]) + list(z["I"]); C = [np.asarray(o["box"], np.float32).reshape(-1, 2).mean(0) for o in r.get("lines", [])]
                res[name] = {"n": len(C), "junk": [[round(float(c[0]), 1), round(float(c[1]), 1)] for c in C if not inside(c, G)], "gt": int(len(z["Q"])), "ops": str(z["ops"]), "sec": round(r.get("sec", 0), 2), "w": r.get("w"), "h": r.get("h"), "err": r.get("error")}
                if k % 250 == 0: print(k, len(files), round(time.time() - t), "秒", flush=True); json.dump(res, open(dst, "w"))
        json.dump(res, open(dst, "w")); print("LABEL DONE", len(res), round(time.time() - t), "秒", flush=True)
    else:
        rng = np.random.default_rng(int(a[0]) if a else 0); os.makedirs(os.path.join(HERE, "peek"), exist_ok=True); import detsynth2 as D2
        base, Q, I = D2.page_sample(rng, W=896, H=1280, p_small=0.0, p_vert=0.0); base = base.astype(np.float32)
        for k in list(OPS) + ["photo"]:
            o = photo(rng, base, Q, I)[0] if k == "photo" else OPS[k](rng, base.copy()); cv2.imwrite(os.path.join(HERE, "peek", f"noise_{k}.jpg"), np.clip(o, 0, 255).astype(np.uint8)[200:840, 100:740])
        print("peek/noise_*.jpg")
