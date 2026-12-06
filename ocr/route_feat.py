"""ページごとに、audit と general のどちらが読めたかと、振り分けに使えそうな指標(audit の 1 回目の行検出から取れるもの)を並べる。
  指標は、audit で読んだ結果の枠だけから作る(正解は使わない)。字の高さは、audit が行を探すときの大きさ(長辺 1280 画素)に直した画素数。
usage(検証データ C): python route_feat.py OUT.json AUDIT.json GENERAL.json [名前=RESULT.json …]"""
import json, os, sys
import numpy as np, cv2
import wordeval as W
HERE = os.path.dirname(os.path.abspath(__file__)); LIMIT = 1280


def feats(lines, w, h):
    """lines: [{box, text, conf, vert}]、w・h: ページの画素 → 指標の dict"""
    s = min(1.0, LIMIT / max(w, h)); f = {"w": w, "h": h, "scale": round(s, 3), "lines": len(lines)}
    if not lines: return dict(f, hmed=0, h10=0, h25=0, small=0, chars=0, cover=0, per_mp=0, conf=0)
    Q = np.array([o["box"] for o in lines], np.float32); bw = Q[:, :, 0].max(1) - Q[:, :, 0].min(1); bh = Q[:, :, 1].max(1) - Q[:, :, 1].min(1)
    ch = np.minimum(bw, bh) * s; n = np.array([max(len(o["text"]), 1) for o in lines])   # 字の高さ = 枠の短い辺(縦書きの列でも字の大きさになる)
    rep = np.repeat(ch, n)   # 字の数で重みを付ける(長い行ほど効く)
    f.update(hmed=float(np.median(rep)), h10=float(np.percentile(rep, 10)), h25=float(np.percentile(rep, 25)), small=float((rep < 12).mean()), chars=int(n.sum()), cover=float((bw * bh).sum() / (w * h)), per_mp=float(len(lines) / (w * h * s * s / 1e6)), conf=float(np.mean([o.get("conf", 1.0) for o in lines])))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()}


if __name__ == "__main__":
    out, fa, fg = sys.argv[1:4]; extra = dict(a.split("=", 1) for a in sys.argv[4:])
    load = lambda f: {int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()}
    R = {"audit": load(fa), "general": load(fg)}; R.update({k: load(v) for k, v in extra.items()})
    rows = []
    for i in sorted(R["audit"]):
        im = cv2.imread(os.path.join(HERE, "cpages", "%04d.jpg" % i)); h, w = im.shape[:2]
        r = {"page": i, "file": W.FKEY(i), "dev": bool(W.is_wdev(i)), "gt": i in W.WORDS, "f": feats(R["audit"][i], w, h), "lines_g": len(R["general"].get(i, []))}
        if r["gt"]:
            for k, res in R.items():
                sc = W.score_page(W.WORDS[i]["words"], res.get(i, [])); r["n"] = len(sc); r["hit_" + k] = int(sum(x[1] for x in sc)); r["miss_" + k] = int(sum(not x[3] for x in sc))
            wd = W.WORDS[i]["words"]; r["gt_h"] = round(float(np.median([y1 - y0 for _, y0, _, y1, _, _ in wd])) * r["f"]["scale"], 2) if wd else 0   # 正解の語の高さ(見るだけ。振り分けには使わない)
        rows.append(r)
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    g = [r for r in rows if r["gt"] and r.get("n")]
    print("ページ", len(rows), "正解あり", len(g), "語", sum(r["n"] for r in g))
    for k in R: print(f"  {k:10s} 読めた語 {100 * sum(r['hit_' + k] for r in g) / sum(r['n'] for r in g):.2f}%")
