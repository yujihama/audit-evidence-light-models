"""表の構造のモデル(t1)の学習用に、表のあるページを合成する(検証データは使わない)。
  page_sample(rng) → (白黒の画像 uint8 [H, W]、正解 uint8 [3, H/2, W/2](0 = 表の領域、1 = 行の区切り、2 = 列の区切り)、表の一覧)
  表の種類: 全部の罫線 / 外枠 + 見出しの下の線 + 横線だけ / 横線だけ(上下と見出しの下)/ 罫線なし(余白で区切る)/ 行ごとの塗り分け / 見出し + 値の書式(フォーム)/ 承認欄。
  見出しの結合(列をまたぐ)、行の結合(1 列目が縦にまたぐ)、2 行にわたる値も入れる。区切りの正解は、罫線を描いたかどうかに関係なく、レイアウト上のセルの境目に置く。
  表ではないもの(本文、見出し、下線、1 つだけの枠、押印)も一緒に描く。"""
import os
import numpy as np, cv2
from PIL import Image, ImageDraw
import ocrsynth as S
import sealsynth as Z
G = S.G
_WF = os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "wordfreq.json")
_CLEAN = bool(os.environ.get("FONT_DIR") or os.environ.get("NO_WORDFREQ") or not os.path.exists(_WF))
if _CLEAN: S.set_charset("full")
elif not S.JA: S._load_v3()
_cd = S.code if _CLEAN else S.code_v3
_jw = S.jp_word_full if _CLEAN else S.jp_word_v3
_rl = S.rand_line if _CLEAN else S.rand_line_v3


def _font(rng, size):
    jf = S.JP_FONTS[int(rng.integers(len(S.JP_FONTS)))]; return S.font(jf[0], jf[1], max(7, int(size)))


def _val(rng, kind):
    """セルの値(種類: num 数 / amt 金額 / code 番号 / date 日付 / word 言葉 / name 名前 / text 文)"""
    if kind == "num": return str(int(rng.integers(0, 2000))) if rng.random() < 0.8 else f"{rng.uniform(0, 99):.1f}"
    if kind == "amt": v = int(10 ** rng.uniform(2, 7.5)); return f"{v:,}" + ("" if rng.random() < 0.7 else "円")
    if kind == "code": return _cd(rng)[:14]
    if kind == "date": return G.date_str(rng, G.rand_date(rng, int(rng.integers(2019, 2027))), int(rng.integers(0, 4)))
    if kind == "name": return G.company(rng) if rng.random() < 0.5 else G.person(rng)
    if kind == "word": return _jw(rng)[:10]
    return _rl(rng, int(rng.integers(6, 26)))


def _text(d, x0, y0, x1, y1, s, f, al, fill):
    if not s: return
    bb = d.textbbox((0, 0), s, font=f); tw, th = bb[2] - bb[0], bb[3] - bb[1]
    if tw > x1 - x0 - 4:   # 入らない分は切る
        while s and d.textbbox((0, 0), s, font=f)[2] > x1 - x0 - 4: s = s[:-1]
        bb = d.textbbox((0, 0), s, font=f); tw = bb[2] - bb[0]
    x = x0 + 3 if al == "l" else (x1 - 3 - tw if al == "r" else (x0 + x1 - tw) / 2); y = (y0 + y1 - th) / 2 - bb[1]; d.text((x, y), s, font=f, fill=fill)


def _mtext(d, box, rng, f, fs, ink):
    """セルの中に、2〜3 行の文を上から詰めて書く(罫線のある表の、背の高いセル)"""
    x0, y0, x1, y1 = box; n = max(2, min(int((y1 - y0) / (fs * 1.45)), 3)); lead = (y1 - y0) / (n + 0.4)
    for k in range(n): _text(d, x0, y0 + 0.2 * lead + k * lead, x1, y0 + 0.2 * lead + (k + 1) * lead, _rl(rng, int(rng.integers(8, 40))), f, "l", ink)


def table(rng, d, x, y, W, fs, ink, style=None):
    """表を 1 つ描く。→ (外枠の箱, セルの一覧 [(r0, c0, r1, c1, x0, y0, x1, y1)], 下の端の y)"""
    style = style or str(rng.choice(["grid", "grid", "grid", "outer_h", "rules", "none", "zebra", "form", "form", "appr"])); f = _font(rng, fs); fh = _font(rng, fs * rng.uniform(0.9, 1.05))
    if style == "appr":   # 承認欄: 見出しの行 + 押印の行
        nc = int(rng.integers(2, 6)); cw = int(fs * rng.uniform(4.5, 7)); nc = max(2, min(nc, int(W // cw))); hh = int(fs * 1.6); bh = int(cw * rng.uniform(0.8, 1.05)); xs = [x + k * cw for k in range(nc + 1)]; ys = [y, y + hh, y + hh + bh]
        cells = [(0, c, 1, c + 1) for c in range(nc)] + [(1, c, 2, c + 1) for c in range(nc)]; heads = [str(rng.choice(["作成", "確認", "承認", "起票", "担当", "課長", "部長", "検印", "受付", "照合"])) for _ in range(nc)]
        for c in range(nc):
            d.rectangle([xs[c], ys[0], xs[c + 1], ys[1]], fill=(235,) * 3 if rng.random() < 0.6 else None, outline=ink, width=1); d.rectangle([xs[c], ys[1], xs[c + 1], ys[2]], outline=ink, width=1); _text(d, xs[c], ys[0], xs[c + 1], ys[1], heads[c], fh, "c", ink)
        return xs, ys, cells, ys[-1], style
    if style == "form":   # 見出し + 値 の組を並べる(2 列 か 4 列)
        pairs = int(rng.choice([1, 2])); nr = int(rng.integers(2, 9)); lw = int(min(fs * rng.uniform(4, 7), W / (pairs * 2.5))); vw = int((W - pairs * lw) / pairs); rh = int(fs * rng.uniform(1.8, 2.6)); xs = [x]
        for _ in range(pairs): xs += [xs[-1] + lw, xs[-1] + lw + vw]
        ys = [y]; cells = []
        for r in range(nr):
            h = rh * int(rng.choice([1, 1, 1, 1, 1, 2, 3])); ys.append(ys[-1] + h); span = pairs == 2 and rng.random() < 0.25
            for p in range(pairs):
                c0 = 2 * p; cells.append((r, c0, r + 1, c0 + 1))
                if span and p == 0: cells.append((r, 1, r + 1, 2 * pairs)); break
                cells.append((r, c0 + 1, r + 1, c0 + 2))
        fill = (rng.integers(220, 245),) * 3
        for (r0, c0, r1, c1) in cells:
            lab = c0 % 2 == 0 and c1 - c0 == 1; d.rectangle([xs[c0], ys[r0], xs[c1], ys[r1]], fill=fill if lab else None, outline=ink, width=1)
            if not lab and ys[r1] - ys[r0] >= fs * 2.8 and rng.random() < 0.7: _mtext(d, [xs[c0], ys[r0], xs[c1], ys[r1]], rng, f, fs, ink)
            else: _text(d, xs[c0], ys[r0], xs[c1], ys[r1], _jw(rng)[:6] if lab else _val(rng, str(rng.choice(["word", "name", "date", "amt", "code", "text"]))), fh if lab else f, "l", ink)
        return xs, ys, cells, ys[-1], style
    nc = int(rng.integers(2, 10)); nr = int(rng.integers(2, 26)) if rng.random() < 0.85 else int(rng.integers(26, 61)); kinds = [str(rng.choice(["num", "amt", "code", "date", "word", "name", "text"])) for _ in range(nc)]
    wts = np.array([{"num": 0.6, "amt": 1.0, "code": 1.1, "date": 1.0, "word": 1.1, "name": 1.4, "text": 2.4}[k] for k in kinds]) * rng.uniform(0.7, 1.3, nc); ruled = style in ("grid", "outer_h"); wts = wts * (rng.uniform(0.6, 2.6, nc) if ruled and rng.random() < 0.6 else 1.0); cen = ruled and rng.random() < 0.5; cw = np.maximum(wts / wts.sum() * W, fs * 2.2).astype(int)   # 罫線のある表: 字の長さと関係ない列の幅、中央寄せ(セルの中の余白は区切りではない)
    xs = [x] + list(x + np.cumsum(cw)); rh = int(fs * rng.uniform(1.5, 2.3)); hh = int(rh * rng.uniform(1.0, 1.6)); two_head = rng.random() < 0.2 and nc >= 4
    ys = [y, y + hh] + ([y + 2 * hh] if two_head else []); body0 = len(ys) - 1
    for r in range(nr): q = rng.random(); ys.append(ys[-1] + rh * (2 if q < 0.12 else 3 if q < 0.16 else 1))
    cells = []; nh = 2 if two_head else 1; heads = {}
    if two_head:   # 上の見出しが列をまたぐ
        c = 0
        while c < nc:
            span = int(rng.integers(1, 4)) if rng.random() < 0.6 else 1; span = min(span, nc - c)
            if span > 1: cells.append((0, c, 1, c + span)); heads[(0, c)] = _jw(rng)[:6]; cells += [(1, k, 2, k + 1) for k in range(c, c + span)]
            else: cells.append((0, c, 2, c + 1))
            c += span
    else: cells += [(0, c, 1, c + 1) for c in range(nc)]
    rspan = rng.random() < 0.15; r = 0
    while r < nr:
        sp = int(rng.integers(2, 4)) if rspan and rng.random() < 0.4 else 1; sp = min(sp, nr - r); cells.append((nh + r, 0, nh + r + sp, 1)); cells += [(nh + k, c, nh + k + 1, c + 1) for k in range(r, r + sp) for c in range(1, nc)]; r += sp
    hfill = (int(rng.integers(205, 240)),) * 3 if rng.random() < 0.7 else None; zebra = style == "zebra"; lw = int(rng.choice([1, 1, 1, 2])); lc = (int(rng.choice([0, 0, rng.integers(0, 120), rng.integers(100, 190)])),) * 3; blank = int(rng.integers(1, max(2, nr // 2))) if rng.random() < 0.2 else 0   # lc = 罫線の色、blank = 末尾の空の行
    for (r0, c0, r1, c1) in cells:
        box = [xs[c0], ys[r0], xs[c1], ys[r1]]; head = r0 < nh
        if head and hfill: d.rectangle(box, fill=hfill)
        elif zebra and r0 % 2: d.rectangle(box, fill=(int(rng.integers(225, 245)),) * 3)
        if style == "grid": d.rectangle(box, outline=lc, width=lw)
        if head: s = heads.get((r0, c0)) or _jw(rng)[:8]; _text(d, *box, s, fh, "c", ink)
        elif r0 < nh + nr - blank and rng.random() < 0.9 and style in ("grid", "outer_h") and ys[r1] - ys[r0] >= fs * 2.8 and rng.random() < 0.7: _mtext(d, box, rng, f, fs, ink)
        elif r0 < nh + nr - blank and rng.random() < 0.9: k = kinds[c0]; _text(d, *box, _val(rng, k), f, "c" if cen else ("r" if k in ("num", "amt") else ("c" if k in ("date", "code") and rng.random() < 0.5 else "l")), ink)
    X0, Y0, X1, Y1 = xs[0], ys[0], xs[-1], ys[-1]
    if style == "outer_h":
        d.rectangle([X0, Y0, X1, Y1], outline=lc, width=lw)
        for yy in ys[1:-1]:
            if rng.random() < 0.3: [d.line([(xx, yy), (min(xx + 3, X1), yy)], fill=lc, width=1) for xx in range(X0, X1, 6)]   # 点線
            else: d.line([(X0, yy), (X1, yy)], fill=lc, width=1)
    if style == "rules":
        for yy in (Y0, ys[nh], Y1): d.line([(X0, yy), (X1, yy)], fill=lc, width=lw)
    return xs, ys, cells, Y1, style


def page_sample(rng, LONG=1024):
    """→ (画像 [H, W] uint8、正解 [3, H/2, W/2] uint8、表の一覧 [{"xs", "ys", "cells"}])"""
    land = rng.random() < 0.2; W, H = (LONG, int(LONG / 1.414)) if land else (int(LONG / 1.414), LONG); W -= W % 32; H -= H % 32; z = rng.uniform(0.75, 1.3)
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im); ink = (int(rng.integers(0, 70)),) * 3; fs = int(rng.uniform(9, 15) * z); m = int(W * rng.uniform(0.04, 0.1)); y = int(rng.uniform(0.03, 0.08) * H); T = []
    _text(d, 0, y, W, y + fs * 2.4, _jw(rng) + str(rng.choice(["書", "表", "票", "一覧", "報告書", "記録"])), _font(rng, fs * 1.7), "c", ink); y += int(fs * 3.5)
    stop = H * (0.9 if rng.random() < 0.7 else rng.uniform(0.35, 0.8))   # ページの下が空いていることもある
    while y < stop:
        k = rng.random()
        if k < 0.5:   # 表
            w = max(int((W - 2 * m) * rng.uniform(0.35, 1.0)), int(fs * 14)); x = m if rng.random() < 0.6 else int(rng.uniform(m, W - m - w)); xs, ys, cells, yb, style = table(rng, d, x, y, w, fs, ink)
            if yb > H - 4 or xs[-1] > W - 2: im = Image.new("RGB", (W, H), (255, 255, 255)); return page_sample(rng, LONG)   # はみ出したら作り直す
            T.append({"xs": xs, "ys": ys, "cells": cells, "style": style}); y = yb + int(fs * (rng.uniform(0.3, 1.0) if rng.random() < 0.35 else rng.uniform(1.2, 4)))
        elif k < 0.58:   # 枠のない「見出し: 値」の並び(表ではない)+ すぐ右に承認欄(表)
            x = m; yy = y; f2 = _font(rng, fs)
            for _ in range(int(rng.integers(2, 5))): d.text((x, yy), _jw(rng)[:5] + "　" * int(rng.integers(1, 3)) + _val(rng, str(rng.choice(["date", "name", "code", "word"]))), font=f2, fill=ink); yy += int(fs * rng.uniform(1.5, 2.0))
            w = int(fs * rng.uniform(4.5, 7)) * int(rng.integers(2, 5)); xa = W - m - w
            if xa > W * 0.45:
                xs, ys, cells, yb, style = table(rng, d, xa, y, w, fs, ink, style="appr")
                if xs[-1] < W - 2 and yb < H - 4: T.append({"xs": xs, "ys": ys, "cells": cells, "style": style}); yy = max(yy, yb)
            y = max(yy, y) + int(fs * rng.uniform(1.0, 3))
        elif k < 0.8:   # 本文・見出し + 値(枠なし)
            for _ in range(int(rng.integers(1, 5))):
                if y > H - fs * 2: break
                x = m + int(rng.uniform(0, 0.3) * W) * (rng.random() < 0.3); s = (_jw(rng)[:6] + str(rng.choice(["：", "  ", ": "])) + _val(rng, str(rng.choice(["date", "name", "code", "amt"])))) if rng.random() < 0.5 else _rl(rng, int(rng.integers(10, 40)))
                d.text((x, y), s, font=_font(rng, fs), fill=ink); y += int(fs * rng.uniform(1.6, 2.2))
                if rng.random() < 0.15: d.line([(x, y - fs * 0.3), (x + int(rng.uniform(0.2, 0.6) * W), y - fs * 0.3)], fill=ink, width=1)   # 下線(表ではない)
            y += int(fs * rng.uniform(0.5, 2))
        elif k < 0.9:   # 枠 1 つだけ(表ではない)
            w = int((W - 2 * m) * rng.uniform(0.3, 1)); h = int(fs * rng.uniform(2, 6)); d.rectangle([m, y, m + w, y + h], outline=ink, width=1); d.text((m + 6, y + 6), _rl(rng, 30), font=_font(rng, fs), fill=ink); y += h + int(fs * 1.5)
        else: d.line([(m, y), (W - m, y)], fill=ink, width=int(rng.integers(1, 3))); y += int(fs * 1.5)   # 区切りの線
    page = np.asarray(im, np.float32).copy()
    if rng.random() < 0.5: page = page * (np.array([[255, 250, 232], [252, 238, 238], [225, 225, 225], [238, 242, 250], [215, 210, 195]][int(rng.integers(0, 5))], np.float32) / 255.0)   # 色つきの紙
    if rng.random() < 0.4: gx = np.linspace(rng.uniform(0.75, 1), rng.uniform(0.75, 1), W, dtype=np.float32)[None, :, None]; gy = np.linspace(rng.uniform(0.8, 1), rng.uniform(0.8, 1), H, dtype=np.float32)[:, None, None]; page = page * gx * gy   # 明るさのむら
    for _ in range(int(rng.choice([0, 0, 0, 1, 2]))):   # 押印
        a, _, col = Z.render_seal(rng, scale=0.6 * z); Z.stamp(page, a, col, int(rng.integers(0, W - a.shape[1])), int(rng.integers(0, H - a.shape[0])))
    lab = np.zeros((3, H // 2, W // 2), np.uint8); h2 = lambda v: int(round(v / 2))
    for t in T:
        xs, ys = t["xs"], t["ys"]; cv2.rectangle(lab[0], (h2(xs[0]) + 1, h2(ys[0]) + 1), (h2(xs[-1]) - 1, h2(ys[-1]) - 1), 1, -1)
        for (r0, c0, r1, c1) in t["cells"]:
            for yy in (ys[r0], ys[r1]): cv2.line(lab[1], (h2(xs[c0]), h2(yy)), (h2(xs[c1]), h2(yy)), 1, 1)
            for xx in (xs[c0], xs[c1]): cv2.line(lab[2], (h2(xx), h2(ys[r0])), (h2(xx), h2(ys[r1])), 1, 1)
    g = Z.scan(rng, page); g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    k = rng.random()
    if k < 0.15: gf = g.astype(np.float32) * rng.uniform(0.75, 0.95) + rng.uniform(-a, a, g.shape) if (a := rng.uniform(60, 140)) else g; g = np.where(gf > 128, 255, 0).astype(np.uint8)   # 灰色の地を 2 値にしたときの細かい点(ディザ)
    elif k < 0.35: m_ = rng.random(g.shape) < rng.uniform(0.005, 0.08); g = g.copy(); g[m_] = rng.integers(0, 120)   # ごま塩の点
    if rng.random() < 0.6:   # 少しの傾き(正解も同じだけ回す)
        ang = rng.uniform(-2.5, 2.5); M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0); g = cv2.warpAffine(g, M, (W, H), borderValue=int(np.median(g))); M2 = M.copy(); M2[:, 2] /= 2
        lab = np.stack([cv2.warpAffine(l, M2, (W // 2, H // 2), flags=cv2.INTER_NEAREST) for l in lab])
    return g, lab, T


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(3); rows = []
    for _ in range(2):
        row = []
        for _ in range(3):
            g, lab, T = page_sample(rng); v = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); L = cv2.resize(lab.transpose(1, 2, 0), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            v[L[:, :, 0] > 0] = (v[L[:, :, 0] > 0] * 0.8 + np.array([0, 40, 0])).astype(np.uint8); v[L[:, :, 1] > 0] = (0, 0, 255); v[L[:, :, 2] > 0] = (255, 0, 0)
            row.append(cv2.resize(v, (380, int(380 * g.shape[0] / g.shape[1]))))
        h = max(r.shape[0] for r in row); rows.append(np.concatenate([np.pad(r, ((0, h - r.shape[0]), (0, 4), (0, 0)), constant_values=255) for r in row], 1))
    w = max(r.shape[1] for r in rows); cv2.imwrite(sys.argv[1], np.concatenate([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]))
