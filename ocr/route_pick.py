"""指標を使わない選び方の採点: audit と general の両方で読み、「自信をもって読めた字」(自信 0.9 以上の行の字の数。0.9 は要確認の印を付けるのと同じ値)が多い方を取る。
  ページごとに選ぶ場合と、文書ごとに先頭の K ページだけ両方で読んで決め、残りはその設定だけで読む場合を比べる。
usage: python route_pick.py [--sets call,x1,s80,s67,s50,n2,n4,ir] [--stat c9]"""
import collections, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); J = lambda f: json.load(open(os.path.join(D, f), encoding="utf-8"))
args = sys.argv[1:]; opt = {args[i][2:]: args[i + 1] for i in range(0, len(args), 2)}; SETS = opt.get("sets", "call,x1,s80,s67,s50,n2,n4,ir").split(","); STAT = opt.get("stat", "c9")


def stat(lines): return {"chars": sum(len(o["text"]) for o in lines), "c9": sum(len(o["text"]) for o in lines if o.get("conf", 1.0) >= 0.9), "csum": sum(len(o["text"]) * o.get("conf", 1.0) for o in lines), "nocheck": sum(len(o["text"]) for o in lines if not o.get("check"))}


def load(v):
    A, G = J(f"{v}.audit.json"), J(f"{v}.general.json"); out = []
    if v == "ir":
        for k in A: out.append(dict(v=v, key=k, doc="ir/" + A[k]["doc"], n=A[k]["n"], a=A[k]["hit"], g=G[k]["hit"], sa={s: A[k][s] for s in ("chars", "c9", "csum", "nocheck")}, sg={s: G[k][s] for s in ("chars", "c9", "csum", "nocheck")}, ta=A[k]["sec"], tg=G[k]["sec"]))
        return out
    import wordeval as W
    full = {"a": json.load(open(os.path.join(HERE, "results_w", "norule_new.json"), encoding="utf-8")), "g": json.load(open(os.path.join(HERE, "results_w", "c_general.json"), encoding="utf-8"))} if v == "call" else None   # 全ページの結果(自信・要確認の印つき)
    for k in A:
        la = full["a"][str(int(k[1:]))] if full else A[k]["lines"]; lg = full["g"][str(int(k[1:]))] if full else G[k]["lines"]; sa, sg = W.score_page(A[k]["words"], la), W.score_page(A[k]["words"], lg)
        if sa: out.append(dict(v=v, key=k, doc=A[k].get("file") or W.FKEY(A[k]["src"][0]), n=len(sa), a=sum(s[1] for s in sa), g=sum(s[1] for s in sg), sa=stat(la), sg=stat(lg), ta=A[k].get("sec", float("nan")), tg=G[k].get("sec", float("nan"))))
    return out


def report(name, R, pick, both):
    """pick: ページごとに general を取るか、both: そのページを両方で読んだか"""
    n = sum(r["n"] for r in R); h = sum(r["g"] if p else r["a"] for r, p in zip(R, pick)); t = [(r["ta"] + r["tg"]) if b else (r["tg"] if p else r["ta"]) for r, p, b in zip(R, pick, both)]
    return f"{name} {100 * h / n:6.2f}%(general {sum(pick):3d}" + (f"、{np.mean(t):.2f} 秒)" if np.isfinite(t).all() else ")")


MARG = [float(x) for x in opt.get("margins", "0,0.02,0.05,0.1,0.2").split(",")]; T = collections.OrderedDict()
for v in SETS:
    R = load(v); n = sum(r["n"] for r in R); by = collections.defaultdict(list)
    for i, r in enumerate(R): by[r["doc"]].append(i)
    c = lambda name, pick, both=None: T.setdefault(name, {}).__setitem__(v, (100 * sum(r["g"] if p else r["a"] for r, p in zip(R, pick)) / n, sum(pick), len(R), float(np.mean([(r["ta"] + r["tg"]) if b else (r["tg"] if p else r["ta"]) for r, p, b in zip(R, pick, both or [False] * len(R))]))))
    c("いつも audit", [False] * len(R)); c("いつも general", [True] * len(R)); c("ページごとに良い方(上限)", [r["g"] > r["a"] for r in R], [True] * len(R))
    for m in MARG:
        c(f"ページごと: general が {m:.0%} 以上多いとき", [r["sg"][STAT] > (1 + m) * r["sa"][STAT] for r in R], [True] * len(R))
    for m in MARG:
        pick = [False] * len(R); both = [False] * len(R)
        for d, ix in by.items():
            head = ix[:2]; g = sum(R[i]["sg"][STAT] for i in head) > (1 + m) * sum(R[i]["sa"][STAT] for i in head)
            for i in ix: pick[i] = g
            for i in head: both[i] = True
        c(f"文書の先頭 2 ページ: {m:.0%} 以上多いとき", pick, both)
print(f"{'':36s}" + "".join(f"{v:>22s}" for v in SETS))
for name, d in T.items(): print(f"{name:36s}" + "".join(f"  {d[v][0]:6.2f}%({d[v][1]:3d}/{d[v][2]:3d}" + (f" {d[v][3]:4.1f}s)" if np.isfinite(d[v][3]) else "      )") for v in SETS))
