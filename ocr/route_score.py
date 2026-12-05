"""振り分けの検討の集計。作ったページ(検証データ C のそのまま・縮小・2 面・4 面)と、PDF のページ(統合報告書。Colab で採点したもの ir.ARM.json)を合わせて見る。
  1) ページの種類ごとに、設定ごとの読めた語・検出もれ・時間
  2) 指標ごとに、「指標がしきい値より 大きい / 小さい ページを B に回す」としたときの成績。しきい値と向きは開発用のページで選び、確認用のページで見る
  3) 選んだ指標の帯ごとの内訳(--bins KEY)
usage: python route_score.py ARM_A ARM_B [--arms 他の設定,…] [--keys 指標,…] [--bins 指標] [--sets x1,s80,…,ir]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route")
args = sys.argv[1:]; opt = {}
while "--" in "".join(a[:2] for a in args[2:]):
    k = next(i for i, a in enumerate(args) if a.startswith("--")); opt[args[k][2:]] = args[k + 1]; del args[k:k + 2]
A, B = args[:2]; ARMS = [A, B] + [x for x in opt.get("arms", "").split(",") if x]; SETS = opt.get("sets", "x1,s80,s67,s50,n2,n4,ir").split(",")
KEYS = opt.get("keys", "hmed,h25,h10,boxes,per_mp,cover,cc_n,cc_mp,cc_q25,cc_q50,cc_q75,cc_q90,cc_lt5,cc_lt6,cc_lt7,cc_lt8,uncov,ink,scale").split(",")
pct = lambda x, n: 100 * x / max(n, 1); P = lambda f: os.path.join(D, f); J = lambda f: json.load(open(P(f), encoding="utf-8"))


def load(v):
    """→ [{v, key, dev, n, f, hit: {arm: 読めた語}, miss: {arm}, sec: {arm}, nl: {arm}}]。設定のどれかの結果がまだ無い種類は飛ばす"""
    if not all(os.path.exists(P(f"{v}.{a}.json")) for a in ARMS) or not os.path.exists(P(f"{v}.feat.json")): print("まだ無い:", v, [a for a in ARMS if not os.path.exists(P(f"{v}.{a}.json"))]); return []
    R = {a: J(f"{v}.{a}.json") for a in ARMS}; F = J(f"{v}.feat.json"); out = []
    if v != "ir": import wordeval as W
    for k in R[A]:
        if any(k not in R[a] for a in ARMS) or k not in F: continue
        r = dict(v=v, key=k, dev=R[A][k]["dev"], f=F[k], hit={}, miss={}, sec={}, nl={})
        for a in ARMS:
            x = R[a][k]
            if v == "ir": r["n"] = x["n"]; r["hit"][a] = x["hit"]; r["miss"][a] = x["miss"]; r["nl"][a] = x["nl"]
            else: sc = W.score_page(R[A][k]["words"], x["lines"]); r["n"] = len(sc); r["hit"][a] = sum(s[1] for s in sc); r["miss"][a] = sum(not s[3] for s in sc); r["nl"][a] = len(x["lines"])
            r["sec"][a] = x["sec"]
        if r["n"]: out.append(r)
    return out


rows = [r for v in SETS for r in load(v)]; GROUPS = [(v, [r for r in rows if r["v"] == v]) for v in SETS] + [("証跡ぜんぶ", [r for r in rows if r["v"] != "ir"]), ("ぜんぶ", rows)]
print(f"== 1) ページの種類ごと(読めた語 % / 検出もれ % / 秒)")
for name, R in GROUPS:
    if not R: continue
    n = sum(r["n"] for r in R); s = f"  {name:10s} ページ {len(R):4d} 語 {n:6d} |"
    for a in ARMS: s += f" {a} {pct(sum(r['hit'][a] for r in R), n):6.2f} / {pct(sum(r['miss'][a] for r in R), n):5.2f} / {np.mean([r['sec'][a] for r in R]):5.2f} |"
    print(s + f" {A}・{B} の良い方 {pct(sum(max(r['hit'][A], r['hit'][B]) for r in R), n):6.2f} | {B} が良い {sum(r['hit'][B] > r['hit'][A] for r in R)} / {A} が良い {sum(r['hit'][A] > r['hit'][B] for r in R)} | 行 {sum(r['nl'][A] for r in R)} → {sum(r['nl'][B] for r in R)}")


def routed(R, key, th, sign):
    """sign=+1: 指標 >= th を B へ、-1: 指標 < th を B へ → (読めた語の数, 秒の合計, B に回したページ)"""
    to = [(r["f"][key] >= th) if sign > 0 else (r["f"][key] < th) for r in R]
    return sum(r["hit"][B] if t else r["hit"][A] for r, t in zip(R, to)), sum(r["sec"][B] if t else r["sec"][A] for r, t in zip(R, to)), sum(to)


dev = [r for r in rows if r["dev"]]; tst = [r for r in rows if not r["dev"]]
print(f"== 2) 指標 1 つ + しきい値 1 つで {B} に回す(開発用 {len(dev)} ページで選び、確認用 {len(tst)} ページで見る。語で数える)")
for name, R in (("開発用", dev), ("確認用", tst)):
    n = sum(r["n"] for r in R); print(f"  {name}: いつも {A} {pct(sum(r['hit'][A] for r in R), n):.2f}% / いつも {B} {pct(sum(r['hit'][B] for r in R), n):.2f}% / ページごとに良い方 {pct(sum(max(r['hit'][A], r['hit'][B]) for r in R), n):.2f}%")
res = []
for key in KEYS:
    xs = sorted(set(r["f"][key] for r in dev)); cand = [(a + b) / 2 for a, b in zip(xs, xs[1:])]
    if not cand: continue
    th, sign = max(((t, s) for t in cand for s in (1, -1)), key=lambda q: routed(dev, key, *q)[0]); res.append((key, th, sign))
nd, nt = sum(r["n"] for r in dev), sum(r["n"] for r in tst)
for key, th, sign in sorted(res, key=lambda q: -routed(tst, *q)[0]):
    hd, _, kd = routed(dev, key, th, sign); ht, tt, kt = routed(tst, key, th, sign); parts = ""
    for gname in ("x1", "call", "ir"):
        G = [r for r in tst if r["v"] == gname]
        if G: g, _, k = routed(G, key, th, sign); parts += f" | {gname}: {pct(g, sum(r['n'] for r in G)):.2f}%({k}/{len(G)} ページ)"
    G = [r for r in tst if r["v"] not in ("x1", "call", "ir")]
    if G: g, _, k = routed(G, key, th, sign); parts += f" | 小さくした証跡: {pct(g, sum(r['n'] for r in G)):.2f}%({k}/{len(G)})"
    print(f"  {key:8s} {'>=' if sign > 0 else '< '} {th:8.3f}  開発用 {pct(hd, nd):6.2f}%  確認用 {pct(ht, nt):6.2f}%  {tt / len(tst):5.2f} 秒/ページ  回した {kt}/{len(tst)}{parts}")
if "bins" in opt:
    key = opt["bins"]; x = np.array([r["f"][key] for r in rows]); qs = np.unique(np.percentile(x, np.linspace(0, 100, 13))); print(f"== 3) {key} の帯ごと(全部のページ)")
    for lo, hi in zip(qs, qs[1:]):
        R = [r for r, xv in zip(rows, x) if lo <= xv < hi or (hi == qs[-1] and xv == hi)]
        if R: n = sum(r["n"] for r in R); print(f"  {lo:8.2f}〜{hi:8.2f} ページ {len(R):4d}(ir {sum(r['v'] == 'ir' for r in R):3d}) 語 {n:6d}  {A} {pct(sum(r['hit'][A] for r in R), n):6.2f}%  {B} {pct(sum(r['hit'][B] for r in R), n):6.2f}%  差 {pct(sum(r['hit'][B] - r['hit'][A] for r in R), n):+6.2f}  {B} が良い {sum(r['hit'][B] > r['hit'][A] for r in R):3d} / {A} が良い {sum(r['hit'][A] > r['hit'][B] for r in R):3d}")
