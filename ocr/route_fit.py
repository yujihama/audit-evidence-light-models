"""振り分けの決め方を選んで、確かめる。route_score.py と同じ材料(作ったページ + PDF のページ)を使う。
  決め方の形: 指標 1 つ + しきい値 1 つ(「指標 >= しきい値」または「指標 < しきい値」のページを B に回す)、または 2 つの条件を「かつ / または」でつないだもの。
  選び方: 開発用のページで読めた語がいちばん多いもの。差が TOL ポイント以内なら、B に回すページが少ないもの(B は遅いので)を取る。
  確かめ方: (1) 確認用のページ (2) 文書ごとに外して選び直す(その文書を見ずに選んだ決め方で、その文書を振り分ける)
usage: python route_fit.py ARM_A ARM_B [--sets call,s50,n2,n4,ir] [--keys …] [--pairs 1] [--tol 0.05]"""
import collections, itertools, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); P = lambda f: os.path.join(D, f); J = lambda f: json.load(open(P(f), encoding="utf-8"))
args = sys.argv[1:]; opt = {}
while any(a.startswith("--") for a in args): k = next(i for i, a in enumerate(args) if a.startswith("--")); opt[args[k][2:]] = args[k + 1]; del args[k:k + 2]
A, B = args[:2]; SETS = opt.get("sets", "call,s50,n2,n4,ir").split(","); TOL = float(opt.get("tol", 0.05)); PAIRS = opt.get("pairs", "0") == "1"
KEYS = opt.get("keys", "boxes,per_mp,cover,cc_n,cc_mp,cc_q25,cc_q50,cc_q75,cc_q90,cc_lt5,cc_lt6,cc_lt7,cc_lt8,uncov,ink,scale").split(",")


def load(v):
    R = {a: J(f"{v}.{a}.json") for a in (A, B)}; F = J(f"{v}.feat.json"); out = []; W = None
    if v != "ir": import wordeval as W
    src = J(f"{v}.audit.json")
    for k in R[A]:
        if k not in R[B] or k not in F: continue
        if v == "ir": n, ha, hb, doc = R[A][k]["n"], R[A][k]["hit"], R[B][k]["hit"], "ir/" + R[A][k]["doc"]
        else:
            words = src[k]["words"]; sa, sb = (W.score_page(words, R[x][k]["lines"]) for x in (A, B)); n, ha, hb = len(sa), sum(s[1] for s in sa), sum(s[1] for s in sb)
            doc = src[k].get("file") or W.FKEY(src[k]["src"][0])
        if n: out.append(dict(v=v, key=k, dev=R[A][k]["dev"], n=n, a=ha, b=hb, doc=doc, f=F[k], ta=R[A][k].get("sec", float("nan")), tb=R[B][k].get("sec", float("nan"))))
    return out


rows = [r for v in SETS for r in load(v)]; N = len(rows); n = np.array([r["n"] for r in rows]); a = np.array([r["a"] for r in rows]); b = np.array([r["b"] for r in rows]); gain = b - a
dev = np.array([r["dev"] for r in rows]); X = {k: np.array([r["f"][k] for r in rows], np.float64) for k in KEYS}; docs = np.array([r["doc"] for r in rows]); sets = np.array([r["v"] for r in rows])
pct = lambda m, to: 100 * (a[m].sum() + gain[m & to].sum()) / max(n[m].sum(), 1)


def conds(m):
    """開発用のページ m で試す条件の一覧 → [(名前, ページごとの真偽)]"""
    out = []
    for k in KEYS:
        xs = np.unique(X[k][m]); ths = (xs[:-1] + xs[1:]) / 2; ths = ths if len(ths) <= 60 else np.unique(np.percentile(X[k][m], np.linspace(1, 99, 60)))
        for t in ths: out += [(f"{k} >= {t:.4g}", X[k] >= t), (f"{k} < {t:.4g}", X[k] < t)]
    return out


def fit(m, pairs=PAIRS):
    """ページ m で、いちばん良い決め方を選ぶ → (名前, ページごとの「B に回す」)"""
    C = conds(m); sc = [(a[m].sum() + gain[m & c].sum(), -(m & c).sum(), nm, c) for nm, c in C]
    if pairs:
        top = sorted(sc, key=lambda q: -q[0])[:40]
        for (s1, _, n1, c1), (s2, _, n2, c2) in itertools.combinations(top, 2):
            for nm, c in ((f"{n1} かつ {n2}", c1 & c2), (f"{n1} または {n2}", c1 | c2)): sc.append((a[m].sum() + gain[m & c].sum(), -(m & c).sum(), nm, c))
    best = max(q[0] for q in sc); ok = [q for q in sc if q[0] >= best - TOL / 100 * n[m].sum()]; q = max(ok, key=lambda q: (q[1], q[0])); return q[2], q[3]


def show(name, m, to):
    s = f"  {name:22s} ページ {m.sum():4d} 語 {n[m].sum():6d} | いつも {A} {pct(m, np.zeros(N, bool)):6.2f}% | いつも {B} {pct(m, np.ones(N, bool)):6.2f}% | 振り分け {pct(m, to):6.2f}% | 良い方 {100 * np.maximum(a, b)[m].sum() / max(n[m].sum(), 1):6.2f}% | {B} に回した {(m & to).sum():4d}"
    t = np.array([r["tb"] if x else r["ta"] for r, x in zip(rows, to)])[m]
    if np.isfinite(t).all() and m.sum(): s += f" | {np.mean(t):.2f} 秒/ページ({A} {np.mean([r['ta'] for r, x in zip(rows, m) if x]):.2f}、{B} {np.mean([r['tb'] for r, x in zip(rows, m) if x]):.2f})"
    print(s)


print(f"== ページ {N}(開発用 {dev.sum()}、確認用 {(~dev).sum()})、文書 {len(set(docs))}")
name, to = fit(dev); print(f"== 開発用で選んだ決め方: 「{name}」のページを {B} に回す")
for nm, m in [("開発用", dev), ("確認用", ~dev)] + [(f"確認用 {v}", ~dev & (sets == v)) for v in SETS] + [(f"全部 {v}", sets == v) for v in SETS]: show(nm, m, to)
print("== 文書ごとに外して選び直す(その文書を見ないで選んだ決め方で振り分ける)")
to2 = np.zeros(N, bool); picked = collections.Counter()
for d in sorted(set(docs)):
    m = docs != d; nm, c = fit(m, pairs=False); to2[~m] = c[~m]; picked[nm.split(" ")[0] + " " + nm.split(" ")[1]] += 1
print("  選ばれた指標と向き:", dict(picked.most_common(6)))
for nm, m in [("全部", np.ones(N, bool))] + [(v, sets == v) for v in SETS]: show(nm, m, to2)
