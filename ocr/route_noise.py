"""振り分けの検討(ノイズの多いページ): ごま塩の点が「小さい字のかたまり」に数えられて general に回るのを直せるか、測り方の候補を比べる(管理簿 7-27 節)。
  候補: m0 今の測り方 / m1・m2 まわりに仲間の少ない黒い画素(3×3 の中の黒が 2 個以下・3 個以下)を消してから測る / nz ごま塩の度合い(黒い画素のうち、仲間が 2 個以下のものの割合)
  1) 測る:  python route_noise.py feat SET…        → results_w/route/SET.nfeat.json(SET = call, s80, s67, s50, n2, n4。検証データ C から作るページ)
            python route_noise.py dir WORK          → WORK/route.nfeat.json(WORK/pages/*.png。統合報告書など。Colab で)
  2) 比べる: python route_noise.py score [--sets call,ir,s80,s67,s50,n2,n4]   → 候補ごと・しきい値ごとの読めた語(audit / general の結果をページごとに選び直す)
  3) 採用した決め方(auto_profile.choose)で、検証データ C の全ページの結果をつなぐ: python route_noise.py mix OUT.json   → 関連判定の採点(rel_cmp2.py audit OUT.json)用。時間と、general に回るページ数も出す"""
import collections, json, os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); K3 = np.ones((3, 3), np.float32)


def share(b, s, small=8.0):
    st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
    if not len(st): return 0.0, 0
    cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]; big = np.maximum(cw, ch); thin = np.minimum(cw, ch); ok = (big * s >= 2.5) & (big * s <= 60) & (ar >= 4) & (big <= 6 * thin + 4)
    return (float((big[ok] * s < small).mean()) if ok.any() else 0.0), int(ok.sum())


def feats(g, limit=1280):
    h, w = g.shape; s = min(1.0, limit / max(w, h)); _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU); on = b > 0
    nb = cv2.filter2D(on.astype(np.float32), -1, K3, borderType=cv2.BORDER_CONSTANT)   # 3×3 の中の黒い画素の数(自分を含む)
    f = {}; f["m0"], f["n0"] = share(b, s)
    for name, k in (("m1", 2), ("m2", 3)): f[name], f["n" + name[1]] = share(np.where(on & (nb > k), 255, 0).astype(np.uint8), s)
    f["nz"] = round(float((on & (nb <= 2)).sum() / max(on.sum(), 1)), 4); f["nz_page"] = round(float((on & (nb <= 2)).mean()), 5)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()}


def load_hits(v):
    """→ [{key, doc, n, a, g}](ページごとの、語の数と、audit・general で読めた語)"""
    J = lambda f: json.load(open(os.path.join(D, f), encoding="utf-8")); A, G = J(f"{v}.audit.json"), J(f"{v}.general.json"); out = []
    if v == "ir": return [dict(key=k, doc="ir/" + A[k]["doc"], n=A[k]["n"], a=A[k]["hit"], g=G[k]["hit"]) for k in A]
    import wordeval as W
    full = {"a": json.load(open(os.path.join(HERE, "results_w", "norule_new.json"), encoding="utf-8")), "g": json.load(open(os.path.join(HERE, "results_w", "c_general.json"), encoding="utf-8"))} if v == "call" else None
    for k in A:
        la = full["a"][str(int(k[1:]))] if full else A[k]["lines"]; lg = full["g"][str(int(k[1:]))] if full else G[k]["lines"]; sa, sg = W.score_page(A[k]["words"], la), W.score_page(A[k]["words"], lg)
        if sa: out.append(dict(key=k, doc=A[k].get("file") or W.FKEY(A[k]["src"][0]), n=len(sa), a=sum(x[1] for x in sa), g=sum(x[1] for x in sg), la=len(la), lg=len(lg)))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dir":
        work = sys.argv[2]; out = {}
        for f in sorted(os.listdir(os.path.join(work, "pages"))): out[os.path.splitext(f)[0]] = feats(cv2.imread(os.path.join(work, "pages", f), cv2.IMREAD_GRAYSCALE))
        json.dump(out, open(os.path.join(work, "route.nfeat.json"), "w")); print(len(out), "ページ")
    elif mode == "mix":
        import auto_profile as AP
        A = json.load(open(os.path.join(HERE, "results_w", "norule_new.json"), encoding="utf-8")); G = json.load(open(os.path.join(HERE, "results_w", "c_general.json"), encoding="utf-8")); TA = json.load(open(os.path.join(D, "c.audit.json"), encoding="utf-8")); TG = json.load(open(os.path.join(D, "c.general.json"), encoding="utf-8")); out = {}; why = collections.Counter(); sec = []
        for k in A:
            name, m = AP.choose(cv2.imread(os.path.join(HERE, "cpages", "%04d.jpg" % int(k)), cv2.IMREAD_GRAYSCALE)); out[k] = (G if name == "general" else A)[k]; why[m["why"]] += 1; key = "p%04d" % int(k)
            if key in TA: sec.append((TG if name == "general" else TA)[key]["sec"])
        json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print(f"{len(out)} ページ: {dict(why)}、行 {sum(len(v) for v in out.values())}、時間(正解のある {len(sec)} ページの平均){np.mean(sec):.3f} 秒")
    elif mode == "feat":
        import route_run as RR
        for v in sys.argv[2:]:
            out = {key: feats(g) for key, g, _, _ in RR.pages("c" if v == "call" else v)}; json.dump(out, open(os.path.join(D, f"{v}.nfeat.json"), "w")); print(v, len(out), "ページ", flush=True)
    else:
        a = sys.argv[2:]; opt = {a[i][2:]: a[i + 1] for i in range(0, len(a), 2)}; SETS = opt.get("sets", "call,ir,s80,s67,s50,n2,n4").split(","); R = {}; rows = collections.OrderedDict()
        for v in SETS:
            F = json.load(open(os.path.join(D, f"{v}.nfeat.json"))); R[v] = [dict(r, **F[r["key"]]) for r in load_hits(v) if r["key"] in F]
        def add(name, pick):
            rows[name] = [(100 * sum(r["g"] if pick(r) else r["a"] for r in R[v]) / sum(r["n"] for r in R[v]), sum(bool(pick(r)) for r in R[v]), len(R[v])) for v in SETS]
        add("いつも audit", lambda r: False); add("いつも general", lambda r: True); add("ページごとに良い方(上限)", lambda r: r["g"] > r["a"])
        for th in (0.2, 0.25): add(f"m0 >= {th}(今)", lambda r, th=th: r["m0"] >= th)
        for m in ("m1", "m2"):
            for th in (0.1, 0.15, 0.2, 0.25, 0.3): add(f"{m} >= {th}", lambda r, m=m, th=th: r[m] >= th)
        for t in (0.02, 0.05, 0.08, 0.1, 0.2, 0.3): add(f"m0 >= 0.2 かつ nz < {t}", lambda r, t=t: r["m0"] >= 0.2 and r["nz"] < t)
        print(f"{'':26s}" + "".join(f"{v:>20s}" for v in SETS))
        for name, d in rows.items(): print(f"{name:26s}" + "".join(f"  {x[0]:6.2f}%({x[1]:3d}/{x[2]:3d})" for x in d))
        if "call" in R:   # 証跡で、今の測り方と変わるページ
            for m, th in (("m1", 0.2), ("m2", 0.2)):
                ch = [r for r in R["call"] if (r["m0"] >= 0.2) != (r[m] >= th)]; print(f"\n証跡で {m} >= {th} にすると振り分けが変わるページ {len(ch)}: general → audit {sum(r['m0'] >= 0.2 for r in ch)}(語 audit {sum(r['a'] for r in ch if r['m0'] >= 0.2)} / general {sum(r['g'] for r in ch if r['m0'] >= 0.2)}、行 audit {sum(r['la'] for r in ch if r['m0'] >= 0.2)} / general {sum(r['lg'] for r in ch if r['m0'] >= 0.2)})、audit → general {sum(r['m0'] < 0.2 for r in ch)}(語 audit {sum(r['a'] for r in ch if r['m0'] < 0.2)} / general {sum(r['g'] for r in ch if r['m0'] < 0.2)})")
