"""B の出力(字の地図)から、字の位置を取り出し、行にまとめ、問いの文字列と照合する(numpy だけ)。
  地図 m: [NC + 1, H/4, W/4]。m[0] = 背景の確率、m[1:NC] = 各字種の確率、m[NC] = 字の大きさ ÷ 32。"""
import numpy as np
import cv2
import ocrsynth as S

NC = len(S.CHARS) + 1; STRIDE = 4


def decode_map(m, th=0.3):
    """字の中心を取り出す。返り値: 字ごとの (x, y, 大きさ, 字種の確率ベクトル) を、強い順に重なりを除いたもの。"""
    fg = 1.0 - m[0]; pk = (fg >= th) & (fg >= cv2.dilate(fg, np.ones((3, 3), np.uint8)) - 1e-6); ys, xs = np.where(pk)
    if not len(ys): return []
    sc = fg[ys, xs]; h = np.clip(m[NC, ys, xs] * 32.0, 8, 80); x = xs * STRIDE + 2.0; y = ys * STRIDE + 2.0; o = np.argsort(-sc); keep = []; dead = np.zeros(len(o), bool)
    for a in o:   # 強い順に、字の大きさの 0.3 倍以内にある弱い山を消す
        if dead[a]: continue
        keep.append(a); d = np.hypot(x - x[a], (y - y[a]) * 1.5) < 0.3 * h[a]; dead |= d
    return [(float(x[a]), float(y[a]), float(h[a]), m[1:NC, ys[a], xs[a]] / max(fg[ys[a], xs[a]], 1e-6)) for a in keep]


def group_lines(chars):
    """字を左から右へつないで行にする。返り値: 行ごとの字の一覧(左から順)。"""
    if not chars: return []
    n = len(chars); X = np.array([c[0] for c in chars]); Y = np.array([c[1] for c in chars]); Hh = np.array([c[2] for c in chars]); nxt = np.full(n, -1); has_prev = np.zeros(n, bool); order = np.argsort(X)
    for i in order:
        dx = X - X[i]; ok = (dx > 0.15 * Hh[i]) & (dx < 2.4 * Hh[i]) & (np.abs(Y - Y[i]) < 0.42 * Hh[i]) & (Hh / Hh[i] > 0.55) & (Hh / Hh[i] < 1.8) & ~has_prev
        if ok.any(): j = int(np.where(ok)[0][np.argmin(dx[ok])]); nxt[i] = j; has_prev[j] = True
    lines = []
    for i in np.where(~has_prev)[0]:
        ln = []; k = int(i)
        while k >= 0: ln.append(chars[k]); k = int(nxt[k])
        lines.append(ln)
    lines.sort(key=lambda ln: (round(ln[0][1] / 12), ln[0][0])); return lines


def lines_text(chars_or_lines):
    """行ごとの文字列(いちばん確率の高い字種を並べる。□ の連続は1つに、字の間が大きく空いたら空白)。"""
    lines = group_lines(chars_or_lines) if chars_or_lines and not isinstance(chars_or_lines[0], list) else chars_or_lines; out = []
    for ln in lines:
        s = []; px = None
        for x, y, h, p in ln:
            ch = S.CHARS[int(np.argmax(p))]
            if px is not None and x - px > 1.25 * h: s.append(" ")
            if not (ch == S.OTHER and s and s[-1] == S.OTHER): s.append(ch)
            px = x
        out.append("".join(s))
    return out


def pack(lines):
    """行ごとの字種の確率を、照合用にまとめる。返り値: 対数確率 [行数, 最大字数, 字種数](足りない所は低い確率で埋める)。"""
    lines = [l for l in lines if len(l) >= 2]
    if not lines: return np.zeros((0, 1, NC - 1), np.float32)
    n = max(len(l) for l in lines); L = np.full((len(lines), n, NC - 1), 1e-4, np.float32)
    for i, l in enumerate(lines): L[i, :len(l)] = np.stack([c[3] for c in l])
    return np.log(np.clip(L, 1e-4, 1.0))


def spot(query, LP, gap=0.02):
    """問いの文字列 query(to_label 済み)が、どこかの行に続けて現れる度合い(0〜1)。確定した文字ではなく、字種の確率で照合する。
    得点 = 問いの各字の確率の幾何平均の、位置をずらしたときの最大値(字の脱落・余分は確率 gap として数える)。"""
    q = [S.C2I[c] - 1 for c in query if c in S.C2I and c != S.OTHER]
    if len(q) < 2 or not len(LP): return 0.0
    P = LP[:, :, q]; L, n, k = P.shape; g = float(np.log(gap)); D = np.zeros((L, n + 1), np.float32); idx = (np.arange(n + 1) * g).astype(np.float32)
    for j in range(k):
        A = np.full((L, n + 1), -1e9, np.float32); A[:, 1:] = D[:, :-1] + P[:, :, j]; A = np.maximum(A, D + g)   # 一致 / 問いの字が画像に無い
        D = np.maximum.accumulate(A - idx, axis=1) + idx                                                      # 画像に余分な字がある
    return float(np.exp(D.max() / k))
