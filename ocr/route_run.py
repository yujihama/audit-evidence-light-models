"""振り分けの検討用: 検証データ C のページから、字の小さいページ(縮小したもの、2 面・4 面に並べたもの)を作り、設定ごとに読んで採点の材料を残す。
  作るページ(VARIANT): x1 そのまま / c そのまま(正解のある全ページ) / s80・s67・s50 ページを 0.8・0.67・0.5 倍に縮める(粗い読み取り) / n2・n4 同じ向きのページを 2 枚・4 枚並べて 1 ページにする(大きな紙面。画素は元のまま)
  設定(ARM): audit / general / プロファイルの JSON のパス / normT(audit のまま、1 回目の行検出で測った字の高さが T 画素になるように、拡大して探し直す。例 norm18)
  正解の語の位置は、縮めた・並べたぶんだけ動かす。ページは、正解のあるページからファイルごとに最大 PER 枚(既定 4)を取る。検証データは採点にだけ使う。
usage: python route_run.py VARIANT ARM   → results_w/route/VARIANT.ARM.json({ページの名前: {lines, sec, up, w, h, boxes(audit の 1 回目の枠), src, dev, words}})"""
import collections, json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
HERE = os.path.dirname(os.path.abspath(__file__)); PER = int(os.environ.get("PER", 4)); LIMIT = 1280
M = dict(line="models/g3f_sp/line_body.onnx", det="models/d4/det.onnx", chk="models/c2/check.onnx", sec="models/g1_sp/line_body.onnx", ver="models/v3/ver.onnx", hard="models/h1_sp/line_body.onnx")


def pick():
    """正解のあるページを、ファイルごとに最大 PER 枚(間をあけて)。→ ページ番号の一覧"""
    by = collections.defaultdict(list)
    for i in sorted(W.WORDS): by[W.FKEY(i)].append(i)
    out = []
    for f in sorted(by):
        v = by[f]; out += [v[int(round(k))] for k in np.linspace(0, len(v) - 1, min(PER, len(v)))]
    return sorted(set(out))


def load(i): return cv2.imread(os.path.join(HERE, "cpages", "%04d.jpg" % i), cv2.IMREAD_GRAYSCALE)


def pages(variant):
    """→ [(名前, 画像, 語 [[x0, y0, x1, y1, 文字, 行]], 元のページ番号の一覧)]"""
    ids = sorted(W.WORDS) if variant == "c" else pick()   # c = 正解のある全ページ(時間を測るとき用)
    if variant in ("x1", "c") or variant[0] == "s":
        r = 1.0 if variant in ("x1", "c") else int(variant[1:]) / 100
        for i in ids:
            g = load(i); h, w = g.shape
            if r != 1.0: g = cv2.resize(g, (int(round(w * r)), int(round(h * r))), interpolation=cv2.INTER_AREA)
            yield "p%04d" % i, g, [[x0 * r, y0 * r, x1 * r, y1 * r, t, l] for x0, y0, x1, y1, t, l in W.WORDS[i]["words"]], [i]
        return
    n = int(variant[1:]); groups = collections.defaultdict(list)
    for i in ids:
        g = load(i); groups[g.shape].append(i)   # 同じ大きさ・同じ向きのページどうしを並べる
    for shape, v in sorted(groups.items()):
        h, w = shape
        for k in range(0, len(v) - n + 1, n):
            grp = v[k:k + n]; cols = 2 if (n == 4 or w < h) else 1; rows = n // cols; canvas = np.full((rows * h, cols * w), 255, np.uint8); words = []
            for j, i in enumerate(grp):
                ox, oy = (j % cols) * w, (j // cols) * h; canvas[oy:oy + h, ox:ox + w] = load(i); words += [[x0 + ox, y0 + oy, x1 + ox, y1 + oy, t, l] for x0, y0, x1, y1, t, l in W.WORDS[i]["words"]]
            yield "g" + "_".join("%04d" % i for i in grp), canvas, words, grp


def box_feats(Q, w, h):
    """行検出の枠だけから作る指標(読む前に分かる)。字の高さ = 枠の短い辺を、audit が探すときの大きさ(長辺 1280)に直した画素。枠の長い辺(字の数の目安)で重みを付ける。"""
    s = min(1.0, LIMIT / max(w, h)); f = {"w": int(w), "h": int(h), "scale": round(s, 3), "boxes": int(len(Q))}
    if not len(Q): return dict(f, hmed=0.0, h10=0.0, h25=0.0, cover=0.0, per_mp=0.0)
    Q = np.asarray(Q, np.float32).reshape(-1, 4, 2); a = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); b = np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1); ch = np.minimum(a, b) * s; wt = np.maximum(a, b) * s
    o = np.argsort(ch); cw = np.cumsum(wt[o]) / wt.sum(); q = lambda p: float(ch[o][min(np.searchsorted(cw, p), len(ch) - 1)])
    return dict(f, hmed=round(q(0.5), 2), h10=round(q(0.1), 2), h25=round(q(0.25), 2), cover=round(float((a * b).sum() / (w * h)), 4), per_mp=round(float(len(Q) / (w * h * s * s / 1e6)), 1))


if __name__ == "__main__":
    variant, arm = sys.argv[1:3]; norm = float(arm[4:]) if arm.startswith("norm") else None; prof = "audit" if norm else arm
    pipe = OcrPlus(M["line"], M["det"], M["chk"], second=M["sec"], route=(M["ver"], M["hard"]), route_skip=0.99, profile=prof)
    first = OcrPlus(M["line"], M["det"], M["chk"], profile="audit").det if (prof != "audit") else pipe.det   # audit の 1 回目の行検出(指標を取るため。どの設定でも同じものを使う)
    out = {}; name = os.path.basename(arm).replace(".json", ""); dst = os.path.join(HERE, "results_w", "route"); os.makedirs(dst, exist_ok=True); t0 = time.time()
    for key, g, words, src in pages(variant):
        h, w = g.shape; t = time.time(); Q = first(g); f = box_feats(Q, w, h); td = time.time() - t; up = 1.0
        if norm and f["hmed"] > 0: up = float(np.clip(norm / f["hmed"], 1.0, 3.0)); up = up if up >= 1.15 else 1.0   # 字が T 画素より小さいときだけ、T 画素になる倍率で探し直す
        pipe.up = up if norm else pipe.up; info = {}; t = time.time(); lines = pipe(g, info); sec = time.time() - t
        out[key] = {"lines": [{k: o[k] for k in ("box", "text", "conf", "check", "reader") if k in o} for o in lines], "sec": round(sec, 3), "sec_det1": round(td, 3), "up": round(up, 2), "f": f, "src": src, "dev": bool(W.is_wdev(src[0])), "words": [x for x in words if W.norm(x[4])]}
        print(f"{variant} {name} {key[:24]:24s} {w}x{h} hmed {f['hmed']:5.1f} up {up:.2f} 行 {len(lines):5d} {sec:6.2f} 秒", flush=True)
    json.dump(out, open(os.path.join(dst, f"{variant}.{name}.json"), "w", encoding="utf-8"), ensure_ascii=False); print(f"終わり {variant} {name}: {len(out)} ページ、{time.time() - t0:.0f} 秒", flush=True)
