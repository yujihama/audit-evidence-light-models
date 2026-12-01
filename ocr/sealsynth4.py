"""押印を探すモデル(S1)の 4 版目用の合成ページ。3 版目(sealsynth.page_sample)に、検証で弱かった場面を足す(検証データそのものは使わない):
  (1) 大きさの幅を広げる(渡す画像の解像度が変わっても拾えるように。75〜130dpi 相当)
  (2) 承認欄: 見出し(作成・確認・承認、課長 など)つきのマス目の中に押印が並ぶ。空のマスもある
  (3) 色つきの紙(クリーム、ピンク、灰色がかった写真風)と、明るさのむら
  (4) 薄い印影  (5) ページごと上下逆"""
import numpy as np, cv2
import sealsynth as Z
HEADS = ["作成", "確認", "承認", "起票", "起案", "申請者", "担当", "係長", "課長", "部長", "所属長", "検印", "査定", "照合", "受付", "審査", "決裁", "経理課長", "営業部長", "製造課長", "品証課長", "購買課長", "工事部長", "受入確認", "実施者", "報告", "立会"]


def grid(rng, page, mask, sc):
    """承認欄を 1 つ描く。sc = 印影の縮尺(render_seal の scale)。"""
    H, W = page.shape[:2]; n = int(rng.integers(1, 6)); kind = str(rng.choice(["round", "date", "date", "date"])); D = (rng.uniform(52, 75) if kind == "round" else rng.uniform(110, 150)) * sc; cw = int(D * rng.uniform(1.15, 2.4)); ch = int(D * rng.uniform(1.1, 1.7)); hh = int(max(8, D * rng.uniform(0.22, 0.5))); x0 = int(rng.integers(0, max(W - cw * n, 1))); y0 = int(rng.integers(0, max(H - ch - hh, 1))); g = float(rng.uniform(0, 140)); lw = int(rng.integers(1, 3)); top = rng.random() < 0.85
    if rng.random() < 0.4: cv2.rectangle(page, (x0, y0), (x0 + cw * n, y0 + hh), tuple(float(v) for v in rng.uniform(170, 235, 3)) if rng.random() < 0.5 else (float(rng.uniform(190, 230)),) * 3, -1)
    for j in range(n + 1): cv2.line(page, (x0 + j * cw, y0), (x0 + j * cw, y0 + hh + ch), (g, g, g), lw)
    for yy in (y0, y0 + hh, y0 + hh + ch): cv2.line(page, (x0, yy), (x0 + cw * n, yy), (g, g, g), lw)
    for j in range(n):
        if top: t = str(rng.choice(HEADS)); fs = int(min(hh * 0.7, cw * 0.8 / max(len(t), 1))); Z._put(rng, page, t, x0 + j * cw + (cw - fs * len(t)) // 2 - 4, y0 + (hh - fs) // 2 - 5, fs, (g * 0.5,) * 3)
        if rng.random() < 0.3:
            if rng.random() < 0.4: cv2.line(page, (x0 + j * cw, y0 + hh + ch), (x0 + (j + 1) * cw, y0 + hh), (g, g, g), 1, cv2.LINE_AA)   # 空のマス(斜線)
            continue
        a, r, col = Z.render_seal(rng, scale=sc * D / ((rng.uniform(52, 75) if kind == "round" else rng.uniform(110, 150)) * sc) * 1.0, kind=kind)
        if rng.random() < 0.8: col = (rng.uniform(185, 245), rng.uniform(15, 110), rng.uniform(15, 100))
        if rng.random() < 0.35: a = a * rng.uniform(0.3, 0.65)   # 薄い印影
        x = x0 + j * cw + (cw - a.shape[1]) // 2 + int(rng.normal(0, 0.06 * cw)); y = y0 + hh + (ch - a.shape[0]) // 2 + int(rng.normal(0, 0.06 * ch)); put(page, mask, a, r, col, x, y)


def put(page, mask, a, r, col, x, y):
    H, W = page.shape[:2]; Z.stamp(page, a, col, x, y); xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + a.shape[1], W), min(y + a.shape[0], H)
    if xa < xb and ya < yb: mask[ya:yb, xa:xb] |= r[ya - y:yb - y, xa - x:xb - x].astype(np.uint8)


def page_sample(rng, W=512, H=512, stride=4):
    """S1 用: (画像 uint8 [H, W, 3]、領域の地図 int64 [H/4, W/4](1 = 印影、0 = 背景、-1 = 縁で採点しない))。"""
    z = float(rng.uniform(0.8, 1.75)); page = Z.background(rng, W, H, (int(6 * z), int(22 * z))); mask = np.zeros((H, W), np.uint8); Z.distract(rng, page, int(12 * z))
    if rng.random() < 0.45:   # 色つきの紙
        tint = np.array({0: [255, 250, 232], 1: [252, 236, 236], 2: [222, 214, 196], 3: [240, 244, 252]}[int(rng.integers(0, 4))], np.float32) + rng.uniform(-8, 8, 3); page = page * (tint / 255.0) * rng.uniform(0.72, 1.0)
    for _ in range(int(rng.choice([0, 1, 1, 2]))): grid(rng, page, mask, 0.5 * z * rng.uniform(0.85, 1.15))
    for _ in range(int(rng.choice([0, 0, 1, 1, 2, 3]))):
        a, r, col = Z.render_seal(rng, scale=0.5 * z * rng.uniform(0.85, 1.25))
        if rng.random() < 0.25: a = a * rng.uniform(0.3, 0.65)
        put(page, mask, a, r, col, int(rng.integers(-a.shape[1] // 3, W - a.shape[1] // 2)), int(rng.integers(-a.shape[0] // 3, H - a.shape[0] // 2)))
    for _ in range(int(rng.integers(0, 3))): cv2.ellipse(page, (int(rng.integers(0, W)), int(rng.integers(0, H))), (int(rng.integers(12, 60)), int(rng.integers(6, 24))), float(rng.uniform(-20, 20)), 0, 360, (float(rng.uniform(190, 240)), 40.0, 40.0), int(rng.integers(1, 3)))
    if rng.random() < 0.3:   # 明るさのむら(撮影)
        gx = np.linspace(rng.uniform(0.7, 1), rng.uniform(0.7, 1), W, dtype=np.float32)[None, :, None]; gy = np.linspace(rng.uniform(0.8, 1), rng.uniform(0.8, 1), H, dtype=np.float32)[:, None, None]; page = page * gx * gy
    img = Z.scan(rng, page)
    if img.mean() < 90: return page_sample(rng, W, H, stride)   # 二値にしたら真っ黒になったページは作り直す
    if rng.random() < 0.15: img = np.ascontiguousarray(img[::-1, ::-1]); mask = np.ascontiguousarray(mask[::-1, ::-1])
    m = cv2.resize(mask, (W // stride, H // stride), interpolation=cv2.INTER_AREA).astype(np.float32); return img, np.where(m > 0.7, 1, np.where(m < 0.05, 0, -1)).astype(np.int64)


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(5); rows = []
    for _ in range(3):
        row = []
        for _ in range(4): img, t = page_sample(rng); v = cv2.cvtColor(img, cv2.COLOR_RGB2BGR); m = cv2.resize((t == 1).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST); v[m > 0] = v[m > 0] // 2 + np.array([0, 90, 0], np.uint8); row.append(v)
        rows.append(np.concatenate(row, 1))
    cv2.imwrite(sys.argv[1], np.concatenate(rows))
