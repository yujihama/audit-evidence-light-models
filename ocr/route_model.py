"""振り分けの検討(ノイズ検知モデル): 学習したモデル(models/n1/noise.onnx)の点数を、検証用のページで測り、振り分けの成績を比べる(管理簿 7-28 節)。検証データは採点にだけ使う。
  1) 点数を測る:  python route_model.py feat SET… [--model models/n1/noise.onnx]   → results_w/route/SET.mfeat.json({名前: 点数})。SET = call, s80, s67, s50, n2, n4(検証データ C から作るページ)、hard(読みにくくしたページ)
                  python route_model.py dir WORK [--model …]                       → WORK/route.mfeat.json(WORK/pages/*.png。統合報告書など。Colab で)
  2) 余計な行を数える(検証データ C。正解の語がどれも入っていない行): python route_model.py junk   → results_w/route/call.junk.json({名前: {"a": audit の余計な行, "g": general の余計な行}})
  3) 比べる:      python route_model.py score [--sets call,ir,s80,s67,s50,n2,n4]   → 決め方ごとの読めた語(と、証跡では行の数・余計な行の数)
  4) 採用した決め方で、検証データ C の全ページの結果をつなぐ: python route_model.py mix OUT.json [T]   → 関連判定の採点(rel_cmp2.py audit OUT.json)用"""
import collections, json, os, sys, time
import pin
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); MODEL = "models/n1/noise.onnx"


def scorer(model=None):
    import auto_profile as AP
    return AP.NoiseModel(os.path.join(HERE, model or MODEL), threads=4)


def junk_lines(lines, words):
    """正解の語(の中心)が 1 つも入っていない行の数"""
    if not len(words): return len(lines)
    C = np.array([[(w[0] + w[2]) / 2, (w[1] + w[3]) / 2] for w in words], np.float32); n = 0
    for o in lines:
        b = np.asarray(o["box"], np.float32).reshape(-1, 2); x0, y0 = b.min(0) - 2; x1, y1 = b.max(0) + 2; n += not bool(((C[:, 0] >= x0) & (C[:, 0] <= x1) & (C[:, 1] >= y0) & (C[:, 1] <= y1)).any())
    return n


if __name__ == "__main__":
    mode = sys.argv[1]; a = sys.argv[2:]; opt = {a[i][2:]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}; pos = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    if mode == "feat":
        import route_run as RR, route_hard as RH
        M = scorer(opt.get("model"))
        for v in pos:
            t = time.time(); out = {name: round(M(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)), 2) for name, f in RH.items()} if v == "hard" else {key: round(M(g), 2) for key, g, _, _ in RR.pages("c" if v == "call" else v)}
            json.dump(out, open(os.path.join(D, f"{v}.mfeat.json"), "w")); print(v, len(out), "ページ", f"1 ページ {1000 * (time.time() - t) / max(len(out), 1):.0f} ミリ秒(読み込みを含む)", flush=True)
    elif mode == "dir":
        M = scorer(opt.get("model")); work = pos[0]; out = {os.path.splitext(f)[0]: round(M(cv2.imread(os.path.join(work, "pages", f), cv2.IMREAD_GRAYSCALE)), 2) for f in sorted(os.listdir(os.path.join(work, "pages")))}; json.dump(out, open(os.path.join(work, "route.mfeat.json"), "w")); print(len(out), "ページ")
    elif mode == "junk":
        import wordeval as W
        A = json.load(open(os.path.join(HERE, "results_w", "norule_new.json"), encoding="utf-8")); G = json.load(open(os.path.join(HERE, "results_w", "c_general.json"), encoding="utf-8")); out = {}
        for k in A:
            i = int(k)
            if i in W.WORDS: out["p%04d" % i] = {"a": junk_lines(A[k], W.WORDS[i]["words"]), "g": junk_lines(G[k], W.WORDS[i]["words"]), "la": len(A[k]), "lg": len(G[k])}
        json.dump(out, open(os.path.join(D, "call.junk.json"), "w")); v = list(out.values()); print(len(out), "ページ: 余計な行 audit", sum(x["a"] for x in v), "general", sum(x["g"] for x in v), "/ 行 audit", sum(x["la"] for x in v), "general", sum(x["lg"] for x in v))
    elif mode == "mix":
        A = json.load(open(os.path.join(HERE, "results_w", "norule_new.json"), encoding="utf-8")); G = json.load(open(os.path.join(HERE, "results_w", "c_general.json"), encoding="utf-8")); import auto_profile as AP
        out = {}; why = collections.Counter()
        for k in A:
            name, m = AP.choose(cv2.imread(os.path.join(HERE, "cpages", "%04d.jpg" % int(k)), cv2.IMREAD_GRAYSCALE)); out[k] = (G if name == "general" else A)[k]; why[m["why"]] += 1
        json.dump(out, open(pos[0], "w", encoding="utf-8"), ensure_ascii=False); print(f"{len(out)} ページ: {dict(why)}、行 {sum(len(v) for v in out.values())}")
    else:
        import route_noise as RN
        SETS = opt.get("sets", "call,ir,s80,s67,s50,n2,n4").split(","); R = {}; rows = collections.OrderedDict(); J = json.load(open(os.path.join(D, "call.junk.json"))) if os.path.exists(os.path.join(D, "call.junk.json")) else {}
        for v in SETS:
            F = json.load(open(os.path.join(D, f"{v}.nfeat.json"))); Mf = json.load(open(os.path.join(D, f"{v}.mfeat.json"))); R[v] = [dict(r, ms=Mf[r["key"]], **F[r["key"]]) for r in RN.load_hits(v) if r["key"] in F and r["key"] in Mf]
        def add(name, pick):
            rows[name] = [(100 * sum(r["g"] if pick(r) else r["a"] for r in R[v]) / sum(r["n"] for r in R[v]), sum(bool(pick(r)) for r in R[v]), len(R[v])) for v in SETS]
            if "call" in R: rc = R["call"]; rows[name].append((sum(r["lg"] if pick(r) else r["la"] for r in rc), sum(J[r["key"]]["g" if pick(r) else "a"] for r in rc) if J else -1))
        add("いつも audit", lambda r: False); add("いつも general", lambda r: True); add("ページごとに良い方(上限)", lambda r: r["g"] > r["a"]); add("小さい字 0.2 だけ", lambda r: r["m0"] >= 0.2); add("今の auto(+ ごま塩 0.08)", lambda r: r["m0"] >= 0.2 and r["nz"] < 0.08)
        for t in (30, 40, 50, 60, 100): add(f"小さい字 0.2 + モデル < {t}", lambda r, t=t: r["m0"] >= 0.2 and r["ms"] < t)
        for t in (40,): add(f"上 + ごま塩 0.08(モデル < {t})", lambda r, t=t: r["m0"] >= 0.2 and r["ms"] < t and r["nz"] < 0.08)
        print(f"{'':30s}" + "".join(f"{v:>20s}" for v in SETS) + ("   証跡の行 / 余計な行" if "call" in R else ""))
        for name, d in rows.items(): print(f"{name:30s}" + "".join(f"  {x[0]:6.2f}%({x[1]:3d}/{x[2]:3d})" for x in d[:len(SETS)]) + (f"   {d[-1][0]:7d} / {d[-1][1]:6d}" if "call" in R else ""))
