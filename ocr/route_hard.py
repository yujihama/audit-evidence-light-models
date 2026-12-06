"""振り分けの検討(点ではないノイズ): 字を自分で描いて見た目だけ変えた「読みにくいページ」(しわ・撮影・水ぬれ・暗い写真など 12 種類。正解つき。作り方は gen_src.py と imggen/edit_batch.py)で、audit と general を比べる(管理簿 7-28 節)。
  1) 読む:   python route_hard.py run audit|general [--workers 6]   → results_w/route/hard.ARM.json({名前: {"t": [行の文字], "sec"}})。名前 = src/pNNNN(元のきれいなページ)、editj/pNNNN_STYLE
  2) 測る:   python route_hard.py feat                               → results_w/route/hard.nfeat.json(小さい字のかたまりの割合 m0、ごま塩の点の割合 nz)
  3) 比べる: python route_hard.py score [PICK.json] [--from 300]     → 見た目ごとの、読めた文字列・行の数・余計な行。7-27 節の auto(小さい字の割合 + ごま塩の点)と、PICK.json({名前: "audit" か "general"}。別の決め方の振り分け先)での値も出す。
                                                                       --from N: 元ページの番号が N 以上のものだけ(ノイズ検知モデルの学習に使っていないページ = 300 以上)
  4) 並べる: python route_hard.py cmp ARM[=見出し] … [--from 300]   → hard.ARM.json(run で読んだもの。ARM は何でもよい。例: audit general_d5c=前の general general auto)を、見た目ごとに並べる(管理簿 7-29 節)
  読めた文字列 = ページに書いた文字列のうち、どれかの行の読みと一致するか、(3 字以上なら)どれかの行の読みに含まれるもの。余計な行 = 書いた文字列を 1 つも含まず、書いた文字列の並びでもない行。"""
import collections, glob, json, os, sys, time
import pin
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); GEN = os.path.join(HERE, "..", "imggen")


def items():
    out = [("src/" + os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(GEN, "src", "p*.png")))]
    return out + [("editj/" + os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(GEN, "editj", "p*.jpg")))]


def style(name): return "そのまま" if name.startswith("src/") else name.rsplit("_", 1)[1]


def made_of(t, G, k=6):
    if not t: return False
    ok = {0: 0}
    for i in range(len(t)):
        if i not in ok or ok[i] >= k: continue
        for g in G:
            if t.startswith(g, i): j = i + len(g); ok[j] = min(ok.get(j, 99), ok[i] + 1)
    return len(t) in ok


def score_page(G, lines, W):
    T = [W.norm(t) for t in lines]; T = [t for t in T if t]; S = set(T); hit = sum((g in S) or (len(g) >= 3 and any(g in t for t in T)) for g in G)
    junk = sum(not made_of(t, G) and not any(len(g) >= 2 and g in t for g in G) for t in T)
    return hit, len(T), junk


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        from page_pool import PagePool
        arm = sys.argv[2]; nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6; it = items(); out = {}; t0 = time.time()
        with PagePool(workers=nw, profile=arm) as pool:
            for k, ((name, _), r) in enumerate(zip(it, pool.map([f for _, f in it]))):
                out[name] = {"t": [o["text"] for o in r.get("lines", [])], "sec": round(r.get("sec", 0), 3), "err": r.get("error")}
                if k % 100 == 0: print(k, len(it), round(time.time() - t0), "秒", flush=True)
        json.dump(out, open(os.path.join(D, f"hard.{arm}.json"), "w", encoding="utf-8"), ensure_ascii=False); print("DONE", arm, len(out), round(time.time() - t0), "秒", flush=True)
    elif mode == "cmp":
        import wordeval as W
        cols = [(x.split("=") + [x])[:2] for x in sys.argv[2:] if not x.startswith("--") and not x.isdigit()]; lo = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0; A = {a: json.load(open(os.path.join(D, f"hard.{a}.json"), encoding="utf-8")) for a, _ in cols}; R = collections.defaultdict(list)
        for name in A[cols[0][0]]:
            if int(name.split("/")[1][1:5]) < lo: continue
            meta = json.load(open(os.path.join(GEN, "src", name.split("/")[1][:5] + ".json"), encoding="utf-8")); G = sorted({W.norm(s) for s in meta["strings"] if W.norm(s)}); R[style(name)].append((len(G), {a: score_page(G, A[a][name]["t"], W) for a, _ in cols}))
        def line(label, rows): n = sum(r[0] for r in rows); print(f"{label:8s} {len(rows):4d} 枚 | " + " | ".join(f"{t} {100 * sum(r[1][a][0] for r in rows) / n:6.2f}% 行 {sum(r[1][a][1] for r in rows):5d} 余計 {sum(r[1][a][2] for r in rows):5d}" for a, t in cols))
        for st in sorted(R, key=lambda s: (s != "そのまま", s)): line(st, R[st])
        line("読みにくい計", [r for st, rows in R.items() if st != "そのまま" for r in rows])
    elif mode == "feat":
        import route_noise as RN
        out = {name: RN.feats(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)) for name, f in items()}; json.dump(out, open(os.path.join(D, "hard.nfeat.json"), "w")); print(len(out), "ページ")
    else:
        import wordeval as W
        A, Gn, F = (json.load(open(os.path.join(D, f), encoding="utf-8")) for f in ("hard.audit.json", "hard.general.json", "hard.nfeat.json")); extra = json.load(open(sys.argv[2], encoding="utf-8")) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None; lo = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0   # extra: {名前: "audit" か "general"}(別の決め方の振り分け先)
        R = collections.defaultdict(list)
        for name in A:
            if int(name.split("/")[1][1:5]) < lo: continue
            meta = json.load(open(os.path.join(GEN, "src", name.split("/")[1][:5] + ".json"), encoding="utf-8")); G = sorted({W.norm(s) for s in meta["strings"] if W.norm(s)}); f = F[name]
            a = score_page(G, A[name]["t"], W); g = score_page(G, Gn[name]["t"], W); pick = "audit" if f["nz"] >= 0.08 or f["m0"] < 0.2 else "general"
            R[style(name)].append(dict(name=name, n=len(G), a=a, g=g, pick=pick, m0=f["m0"], nz=f["nz"], x=(extra or {}).get(name)))
        tot = lambda rows, k, j: sum(r[k][j] for r in rows)
        print(f"{'見た目':10s}{'枚':>5s}  {'読めた文字列 audit':>16s}{'general':>9s}  {'行 audit':>9s}{'general':>9s}  {'余計な行 audit':>12s}{'general':>9s}  {'7-27 の auto: general へ':>20s}{'文字列':>8s}{'行':>7s}{'余計':>6s}" + (f"{'別の決め方: general へ':>18s}{'文字列':>8s}{'行':>7s}{'余計':>6s}" if extra else ""))
        allr = [r for st, rows in R.items() if st != "そのまま" for r in rows]

        def line(label, rows):
            n = sum(r["n"] for r in rows); au = sum((r["g"] if r["pick"] == "general" else r["a"])[0] for r in rows); s = f"{label:10s}{len(rows):5d}  {100 * tot(rows, 'a', 0) / n:15.2f}%{100 * tot(rows, 'g', 0) / n:8.2f}%  {tot(rows, 'a', 1):9d}{tot(rows, 'g', 1):9d}  {tot(rows, 'a', 2):12d}{tot(rows, 'g', 2):9d}  {sum(r['pick'] == 'general' for r in rows):20d}{100 * au / n:9.2f}%{sum((r['g'] if r['pick'] == 'general' else r['a'])[1] for r in rows):8d}{sum((r['g'] if r['pick'] == 'general' else r['a'])[2] for r in rows):7d}"
            if extra: s += f"{sum(r['x'] == 'general' for r in rows):20d}{100 * sum((r['g'] if r['x'] == 'general' else r['a'])[0] for r in rows) / n:9.2f}%{sum((r['g'] if r['x'] == 'general' else r['a'])[1] for r in rows):8d}{sum((r['g'] if r['x'] == 'general' else r['a'])[2] for r in rows):7d}"
            print(s)
        for st in sorted(R, key=lambda s: (s != "そのまま", s)): line(st, R[st])
        line("読みにくい計", allr)
