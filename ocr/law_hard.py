"""見た目を変えたページ(FLUX.2 klein の画像編集。imggen/edit_batch.py)の行に、正解を付ける。前回 h1 の学習でやった方法(build_hard.py)と同じ流れ。
  元のページと画像の位置合わせ(射影変換)をして、描いた行の位置を写し、同じ行を切り抜く。位置合わせの一致度が低いページは使わない(撮影・暗い写真の見た目は、前回もここで落ちた)。
  外す行(編集モデルが字を描き直した疑い、位置がずれた疑い):
    描き直し: 2 人の読み手(g3f と h1)が、どちらも自信 0.9 以上で同じ読みをしたのに、正解と違う行。
              ただし、形の似た字(一 / ー、口 / ロ、力 / カ など)の違いだけなら描き直しとは見なさない(その取り違えこそ学ばせたいので、残す)。
              また、汚す前の同じ行でも読み手のどちらかが同じ読み違いをしているなら、描き直しではなく読み手の苦手(濁点の見落としなど)なので、残す。
    ずれ・つぶれ: 2 人の読みが、どちらも正解と半分も合わない行(別の行を切り抜いた、または字が残っていない)。
  汚さない行も同じ形で入れる(元のページの行。見た目の名前は "clean")。
usage: python law_hard.py SRC_DIR EDIT_DIR OUT.pkl   → [(元ページ番号, 見た目, 行の画像 [32, w], 正解の文字列)]"""
import glob, json, os, pickle, sys, unicodedata
import pin
import numpy as np, cv2
from rapidfuzz.distance import Levenshtein
import ocrsynth as S
from ocr_pipe import LineReader, crop
S.set_charset("v3"); src, edit, outp = sys.argv[1:4]
small = lambda g: cv2.GaussianBlur(cv2.resize(g, (480, 672), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32) / 255
FOLD = {ord(c): g[0] for g in "一ー 口ロ 力カ 夕タ 二ニ 工エェ 卜ト 八ハ 才オォ 千チ 土士 末未 大太 人入 バパ ビピ ブプ へヘべベぺペ ボポ ッツ ャヤ ュユ ョヨ ァア ィイ ゥウ りリ 0Oo 1lI|".split() for c in g[1:]}   # 形の似た字を同じ字にそろえる(行を外すかどうかの判定にだけ使う。学習の正解は変えない)
fold = lambda s: unicodedata.normalize("NFKC", s.translate(S.TR)).translate(S.TR).replace(" ", "").translate(FOLD)


def quad(rng, b):
    """描いた行の四角(x0, y0, x1, y1)→ 行検出の枠に近い、少し余白のある四角形(余白は行ごとに振る)"""
    x0, y0, x1, y1 = b; h = y1 - y0; l, r = rng.uniform(0.05, 0.5, 2) * h; t, bt = rng.uniform(0.05, 0.3, 2) * h; return np.array([[x0 - l, y0 - t], [x1 + r, y0 - t], [x1 + r, y1 + bt], [x0 - l, y1 + bt]], np.float32)


def page_job(a):
    """元ページ 1 枚ぶん: 汚す前の行と、見た目を変えた版の同じ行を切り抜く。→ (ページ番号, [(行番号, 画像, 正解)], [(見た目, 画像, 正解, 行番号)], {見た目: [ページ, 位置合わせできたページ, 行の候補, 枠が崩れた行]})"""
    n, f = a; cv2.setNumThreads(1); pid = os.path.basename(f)[:-4]; rng = np.random.default_rng(n); L = [l for l in json.load(open(f"{src}/{pid}.json", encoding="utf-8"))["lines"] if S.OTHER not in S.to_label(l[4])]; g0 = cv2.imread(f, cv2.IMREAD_GRAYSCALE); s0 = small(g0); H, W = g0.shape; cl = []; cd = []; st = {}
    for li, l in enumerate(L):
        a = crop(g0, quad(rng, l[:4]))
        if a is not None and a.shape[1] <= 768: cl.append((li, a, l[4]))
    for e in sorted(glob.glob(f"{edit}/{pid}_*.png")):
        style = os.path.basename(e)[:-4].split("_")[1]; g1 = cv2.imread(e, cv2.IMREAD_GRAYSCALE); s = st.setdefault(style, [0, 0, 0, 0]); s[0] += 1
        if g1 is None: continue
        if g1.shape != g0.shape: g1 = cv2.resize(g1, (W, H))
        try: cc, M = cv2.findTransformECC(s0, small(g1), np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)   # 元 → 見た目を変えた版 の対応
        except cv2.error: continue
        if cc < 0.35: continue
        sx = W / 480; sy = H / 672; A = np.diag([sx, sy, 1]) @ M.astype(np.float64) @ np.diag([1 / sx, 1 / sy, 1]); s[1] += 1
        for li, l in enumerate(L):
            q0 = quad(rng, l[:4]); q = cv2.perspectiveTransform(q0.reshape(1, 4, 2).astype(np.float64), A)[0].astype(np.float32); side = lambda Q: (np.linalg.norm(Q[1] - Q[0]), np.linalg.norm(Q[3] - Q[0]), np.linalg.norm(Q[2] - Q[3]), np.linalg.norm(Q[2] - Q[1]))
            if not np.isfinite(q).all() or q[:, 0].min() < -0.05 * W or q[:, 0].max() > 1.05 * W or q[:, 1].min() < -0.05 * H or q[:, 1].max() > 1.05 * H or any(not 0.5 <= b / max(a, 1e-6) <= 2.0 for a, b in zip(side(q0), side(q))): s[3] += 1; continue   # 位置合わせが崩れて、枠がページの外に出た・大きさが倍半分以上変わった(そのまま切り抜くと、けた外れに大きい画像になる)
            a = crop(g1, q)
            if a is not None and a.shape[1] <= 768: cd.append((style, a, l[4], li)); s[2] += 1
    return n, cl, cd, st


if __name__ == "__main__":
    from multiprocessing import Pool
    rows = []; st = {}; cand = []; base = {}   # base = (ページ, 行) → 汚す前の行(rows の番号)。st = 見た目ごとの [ページ, 位置合わせできたページ, 行の候補, 描き直しで外した, ずれ・つぶれで外した, 採った行, 枠が崩れた行]
    with Pool(int(os.environ.get("PROCS", 10))) as pool:
        for k, (n, cl, cd, s1) in enumerate(pool.imap(page_job, list(enumerate(sorted(glob.glob(f"{src}/p*.png")))), chunksize=2)):
            for li, a, t in cl: base[(n, li)] = len(rows); rows.append((n, "clean", a, t))
            for style, a, t, li in cd: cand.append((n, style, a, t, base.get((n, li))))
            for style, v in s1.items(): s = st.setdefault(style, [0, 0, 0, 0, 0, 0, 0]); s[0] += v[0]; s[1] += v[1]; s[2] += v[2]; s[6] += v[3]
            if k % 50 == 0: print(k, "ページ | 汚さない行", len(rows), "汚した行の候補", len(cand), flush=True)
    R = [LineReader("models/g3f_sp/line_body.onnx", threads=6, fix=False), LineReader("models/h1_sp/line_body.onnx", threads=6, fix=False)]   # 読み手は、子プロセスを使い終えてから作る
    T = [r([c[2] for c in cand]) for r in R]; T0 = [r([c[2] for c in rows]) for r in R]; nb = 0   # T0 = 汚す前の行の読み
    for k, c in enumerate(cand):
        t = fold(c[3]); a, b = fold(T[0][0][k]), fold(T[1][0][k]); ca, cb = float(T[0][1][k]), float(T[1][1][k]); s = st[c[1]]
        if a == b != t and min(ca, cb) >= 0.9:
            if c[4] is None or a not in (fold(T0[0][0][c[4]]), fold(T0[1][0][c[4]])): s[3] += 1; continue   # 描き直しの疑い
            nb += 1   # 汚す前から同じ読み違い = 読み手の苦手。残す
        if max(Levenshtein.normalized_similarity(t, a), Levenshtein.normalized_similarity(t, b)) < 0.5: s[4] += 1; continue   # ずれ・つぶれ
        rows.append(c[:4]); s[5] += 1
    pickle.dump(rows, open(outp, "wb")); print("見た目ごとの(ページ、位置合わせできたページ、行の候補、描き直しで外した、ずれ・つぶれで外した、採った行、枠が崩れて切り抜かなかった行):"); [print("  ", k, v) for k, v in sorted(st.items())]
    print("汚す前から同じ読み違いなので残した行", nb, "| 汚さない行のうち、読み手のどちらかが読み違える行", sum(fold(r[3]) not in (fold(T0[0][0][k]), fold(T0[1][0][k])) or fold(T0[0][0][k]) != fold(T0[1][0][k]) for k, r in enumerate(rows[:len(T0[0][0])]) if r[1] == "clean"))
    print("HARD DONE 汚さない行", sum(r[1] == "clean" for r in rows), "汚した行", sum(r[1] != "clean" for r in rows))
