"""行検出の作り直し(1 回の検出で小さい字・縦組みまで拾う)用の合成ページ。detsynth.py の部品に、次の 2 つを足す(検証データは使わない)。
  (1) 縦組みの段: 列を右から左へ並べ、字を 1 つずつ上から下へ描く。正解は列ごとに 1 つの枠(列の長さ方向 = 行の長さ方向)。
  (2) 小さい字のページ: 2 倍の大きさで作ってから半分に縮める(字の高さ 3.5〜30 画素。4 画素未満は採点しない)。行間の詰まった段落・表を、拡大なしで 1 行ずつに分けられるようにする。
usage(動作の確認): python detsynth2.py [SEED] → peek/det2_synth*.jpg"""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw
import ocrsynth as S, detsynth as D


def vertical(rng, d, r, quads, neg):
    """縦組みの段。字は立てたまま上から下へ。列の途中で切れることもある(2 つの枠になる)。"""
    x0, y0, x1, y1 = r; st = D.St(rng, fs=int(rng.integers(7, 13) if rng.random() < 0.45 else rng.integers(13, 30))); fs = st.fs; f = S.font(st.jf[0], st.jf[1], fs); pitch = fs * rng.uniform(1.25, 2.1); step = fs * rng.uniform(1.0, 1.12) + st.track; x = x1 - fs - rng.uniform(0, fs)
    while x > x0 + 1:
        y = y0 + (rng.uniform(0, 3 * fs) if rng.random() < 0.3 else rng.uniform(0, 0.5 * fs)); room = int((y1 - y) / step)
        for _ in range(int(rng.choice([1, 1, 1, 1, 2]))):
            if room < 2: break
            n = int(rng.integers(2, room + 1)) if rng.random() < 0.4 else room; s = "".join(S.rand_line(rng, n + 6).split())[:n]; xa, xb, ya, yb = 1e9, -1e9, 1e9, -1e9
            for ch in s:
                bb = f.getbbox(ch); cx = x + (fs - (bb[2] - bb[0])) / 2 - bb[0]; d.text((cx, y), ch, font=f, fill=st.fill); xa = min(xa, cx + bb[0]); xb = max(xb, cx + bb[2]); ya = min(ya, y + bb[1]); yb = max(yb, y + bb[3]); y += step
            if xb - xa >= 2 and yb - ya >= 2: quads.append([[xb, ya], [xb, yb], [xa, yb], [xa, ya]])
            y += step * rng.uniform(1.5, 4); room = int((y1 - y) / step)
        x -= pitch * (1 if rng.random() < 0.9 else rng.uniform(1.5, 3))


def page_sample(rng, W=640, H=640, p_small=0.35, p_vert=0.3):
    """→ (画像 uint8 [H, W], 行の四角形 float32 [N, 4, 2], 採点しない四角形 float32 [M, 4, 2])。作りは detsynth.page_sample と同じで、縦組みの段と、小さい字のページが加わる。"""
    k = 2 if rng.random() < p_small else 1; W2, H2 = W * k, H * k; im = Image.new("L", (W2, H2), 255); d = ImageDraw.Draw(im); quads = []; ign = []; m = int(rng.integers(0, 30)) * k; pv = p_vert if rng.random() < 0.5 else 0.0   # 縦組みは半分のページにだけ出す
    dense = rng.random() < 0.15
    if dense: D.table(rng, d, (m, m + int(rng.integers(0, 60)), W2 - m, H2 - m), quads, None, True)
    for r in ([] if dense else D.split(rng, (m, m, W2 - m, H2 - m))):
        u = rng.random(); r = (r[0] + 2, r[1] + 2, r[2] - 2, r[3] - 2)
        if r[2] - r[0] < 30 or r[3] - r[1] < 14: continue
        if rng.random() < pv and r[3] - r[1] >= 60: vertical(rng, d, r, quads, None)
        elif u < 0.36: D.table(rng, d, r, quads, None)
        elif u < 0.64: D.paragraph(rng, d, r, quads, None)
        elif u < 0.78: D.form(rng, d, r, quads, None)
        elif u < 0.86: D.title(rng, d, r, quads, None)
        elif u < 0.96: D.picture(rng, d, r, quads, None, im)
    for _ in range(int(rng.choice([0, 0, 0, 1, 1, 2]))): D.seal(rng, d, W2, H2, ign)
    if rng.random() < 0.3: S.clutter(rng, d, W2, H2, 14)
    a = np.asarray(im); Q = np.array(quads, np.float32).reshape(-1, 4, 2); I = np.array(ign, np.float32).reshape(-1, 4, 2)
    if k > 1: a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA); Q = Q / k; I = I / k
    if rng.random() < 0.55:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3) if rng.random() < 0.85 else rng.uniform(-9, 9), 1.0); a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255); Q = Q @ M[:, :2].T + M[:, 2]; I = I @ M[:, :2].T + M[:, 2]
    a = S.degrade(rng, a, 0.8 if k == 1 else 0.4, th=20)
    if rng.random() < 0.03: a = 255 - a
    return D.rot90(rng, a, Q, I)


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); os.makedirs("peek", exist_ok=True); t = time.time(); n = 0
    for i in range(8):
        a, Q, I = page_sample(rng, p_small=0.5, p_vert=0.6); n += len(Q); k, ig, hm = D.rasterize(Q, I, *a.shape); vis = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR); K = cv2.resize(k, a.shape[::-1], interpolation=cv2.INTER_NEAREST)
        vis[K > 0] = vis[K > 0] * 0.5 + np.array([0, 160, 0]) * 0.5; cv2.polylines(vis, [np.round(q).astype(np.int32) for q in Q], True, (0, 0, 255), 1); cv2.imwrite(f"peek/det2_synth{i}.jpg", vis)
    print("8 枚", round(time.time() - t, 2), "秒 行", n)
