"""行検出を学習し直した general(管理簿 7-29 節)を、今までの audit・general・auto と比べる。検証データは採点にだけ使う。
  usage: python route_d6.py NEW [--sets call,ir,s80,s67,s50,n2,n4] [--margin 0.1]     NEW = 新しい general の結果の名前(例: general_d6)
  要るもの(results_w/route/): SET.audit.json、SET.general.json、SET.NEW.json(route_run.py SET ARM。ir は Colab の route_ir.py の結果を ir.ARM.json として置く)、SET.nfeat.json(小さい字のかたまりの割合)、SET.mfeat.json(ノイズ検知モデル n1 の見積もり)
            call(証跡の全ページ)は results_w/norule_new.json(audit)、c_general.json、c_NEW.json(eval_plus3.py)から読む
  出すもの: 決め方ごとの、読めた語・general に回るページ数・行の数・余計な行(正解の語の中心が 1 つも入っていない行。統合報告書では出せない)・両方で読むページ数
  新しい auto = 小さい字のかたまりの割合 0.2 以上のページのうち、ノイズの見積もり 40 本未満は新しい general、40 本以上は audit と新しい general の両方で読み、自信をもって読めた字(自信 0.9 以上の行の字)が general の方で 1 割以上多いときだけ general(auto_profile.NOISY_MARGIN)。
  実際に auto を通した値は route_auto.py で出す(同じ値になる)。"""
import collections, json, os, sys
import numpy as np
import wordeval as W
from route_model import junk_lines
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); J = lambda f: json.load(open(f, encoding="utf-8"))


def load(v, arms):
    """→ {ページ: {arm: (語の数, 読めた語, 行の数, 余計な行, 秒)}}"""
    out = collections.defaultdict(dict)
    if v == "ir":
        for a in arms:
            for k, r in J(os.path.join(D, f"ir.{a}.json")).items(): out[k][a] = (r["n"], r["hit"], r["nl"], 0, r.get("sec", 0))
        return out
    if v == "call":
        base = J(os.path.join(D, "call.audit.json")); full = {a: J(os.path.join(HERE, "results_w", "norule_new.json" if a == "audit" else f"c_{a}.json")) for a in arms}
        for k in base:
            for a in arms:
                L = full[a][str(int(k[1:]))]; s = W.score_page(base[k]["words"], L)
                if s: out[k][a] = (len(s), sum(x[1] for x in s), len(L), junk_lines(L, base[k]["words"]), 0)
        return out
    for a in arms:
        for k, r in J(os.path.join(D, f"{v}.{a}.json")).items():
            s = W.score_page(r["words"], r["lines"])
            if s: out[k][a] = (len(s), sum(x[1] for x in s), len(r["lines"]), junk_lines(r["lines"], r["words"]), r.get("sec", 0))
    return out


def sures(v, a):
    """→ {ページ: 自信をもって読めた字の数}(auto_profile.sure_chars と同じ)。統合報告書は行を持っていないので空"""
    if v == "ir": return {}
    if v == "call": full = J(os.path.join(HERE, "results_w", "norule_new.json" if a == "audit" else f"c_{a}.json")); L = {k: full[str(int(k[1:]))] for k in J(os.path.join(D, "call.audit.json"))}
    else: L = {k: r["lines"] for k, r in J(os.path.join(D, f"{v}.{a}.json")).items()}
    return {k: sum(len(o["text"]) for o in x if o.get("conf", 1.0) >= 0.9) for k, x in L.items()}


if __name__ == "__main__":
    new = sys.argv[1]; a = sys.argv[2:]; sets = (a[a.index("--sets") + 1] if "--sets" in a else "call,ir,s80,s67,s50,n2,n4").split(","); MARGIN = float(a[a.index("--margin") + 1]) if "--margin" in a else 0.1; arms = ["audit", "general", new]
    for v in sets:
        R = load(v, arms); F = J(os.path.join(D, f"{v}.nfeat.json")); M = J(os.path.join(D, f"{v}.mfeat.json")); ks = [k for k in R if all(x in R[k] for x in arms) and k in F and k in M]; n = sum(R[k]["audit"][0] for k in ks); S = {x: sures(v, x) for x in ("audit", new)}
        both = lambda k: new if S[new][k] > (1 + MARGIN) * S["audit"][k] else "audit"
        rules = [("いつも audit", lambda f, m, k: "audit"), ("いつも general(今までの行検出)", lambda f, m, k: "general"), ("いつも general(新しい行検出)", lambda f, m, k: new),
                 ("前の auto(小さい字 0.2 以上 + ノイズ 40 本未満 → 今までの general)", lambda f, m, k: "general" if f >= 0.2 and m < 40 else "audit"),
                 ("新しい auto(小さい字 0.2 以上: ノイズ 40 本未満 → 新しい general、40 本以上 → 両方で読んで選ぶ)", lambda f, m, k: (both(k) if m >= 40 else new) if f >= 0.2 else "audit"),
                 ("比べる用: 前の決め方のまま、行検出だけ新しく", lambda f, m, k: new if f >= 0.2 and m < 40 else "audit"),
                 ("比べる用: 小さい字 0.2 以上は全部、新しい general(ノイズの判定なし)", lambda f, m, k: new if f >= 0.2 else "audit")]
        print(f"\n{v}: {len(ks)} ページ、語 {n}")
        for name, rule in rules:
            p = {k: rule(F[k]["m0"], M[k], k) for k in ks}; hit = sum(R[k][p[k]][1] for k in ks); nl_ = sum(R[k][p[k]][2] for k in ks); jk = sum(R[k][p[k]][3] for k in ks); nb = sum(M[k] >= 40 and F[k]["m0"] >= 0.2 for k in ks) if name.startswith("新しい auto") else 0
            print(f"  {name:52s} 読めた語 {100 * hit / n:6.2f}%  general へ {sum(x != 'audit' for x in p.values()):4d}  行 {nl_:7d}" + (f"  余計な行 {jk:6d}" if v != "ir" else "") + (f"  両方で読む {nb} ページ" if nb else ""))
