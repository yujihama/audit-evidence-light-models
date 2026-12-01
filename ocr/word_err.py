"""文字層の正解に対する誤りの内訳を出す(どこを直せば効くかを見るため)。開発用の半分(ファイル単位で分けた wdev)だけを見る。
usage: python word_err.py RESULT.json [比較する RESULT.json]"""
import collections, json, sys
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
import wordeval as W
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; raw = W.evaluate(res, verbose=False, keep=True)["_raw"]["all"]; raw = [x for x in raw if W.is_wdev(x[0])]
n = len(raw); miss = [x for x in raw if not x[2]]; print(f"wdev: 語 {n} 読めた {1 - len(miss) / n:.4f} 外した {len(miss)} うち検出もれ {sum(not x[4] for x in miss)}")
sub = collections.Counter(); dele = collections.Counter(); ins = collections.Counter(); kinds = collections.Counter(); bylen = collections.Counter(); totlen = collections.Counter(); ex = collections.defaultdict(list); perpage = collections.Counter(); pagetot = collections.Counter()
for x in raw: totlen[min(len(x[7]), 30) // 5] += 1; pagetot[x[0]] += 1
for i, nch, ok, okc, cov, sim, oos, g, T in miss:
    bylen[min(len(g), 30) // 5] += 1; perpage[i] += 1
    if not cov: kinds["検出もれ(重なる行なし)"] += 1; continue
    al = fuzz.partial_ratio_alignment(g, T); w = T[al.dest_start:al.dest_end] if al else ""; ops = Levenshtein.editops(g, w); k = None
    for op, a, b in ops:
        if op == "replace": sub[(g[a], w[b])] += 1
        elif op == "delete": dele[g[a]] += 1
        else: ins[w[b]] += 1
    if sim < 0.5: k = "ほぼ読めていない(一致度 0.5 未満)"
    elif len(ops) == 1: k = "1字だけ違う"
    elif len(ops) == 2: k = "2字違う"
    else: k = "3字以上違う"
    kinds[k] += 1
    if len(ex[k]) < 14 and hash(g) % 5 == 0: ex[k].append((g[:40], w[:40]))
print("外し方:", dict(kinds.most_common())); print("語の長さ別の外した割合(5字刻み):", {f"{k * 5}-": f"{bylen[k]}/{totlen[k]}={bylen[k] / max(totlen[k], 1):.2f}" for k in sorted(totlen)})
print("取り違え 上位:", " ".join(f"{a}→{b}:{c}" for (a, b), c in sub.most_common(70))); print("読み落とし 上位:", " ".join(f"{a}:{c}" for a, c in dele.most_common(40))); print("余計な字 上位:", " ".join(f"{a}:{c}" for a, c in ins.most_common(30)))
for k, v in ex.items():
    print("例", k)
    for g, w in v: print("    正:", g, "| 読:", w)
print("外した語の多いページ:", [(i, f"{perpage[i]}/{pagetot[i]}", W.ROWS[i]["doc"][:14]) for i, _ in perpage.most_common(14)])
if len(sys.argv) > 2:
    r2 = {int(k): v for k, v in json.load(open(sys.argv[2], encoding="utf-8")).items()}; raw2 = [x for x in W.evaluate(r2, verbose=False, keep=True)["_raw"]["all"] if W.is_wdev(x[0])]; a = sum(x[2] and not y[2] for x, y in zip(raw, raw2)); b = sum(y[2] and not x[2] for x, y in zip(raw, raw2)); print(f"1つ目だけ読めた {a}、2つ目だけ読めた {b}")
    k = 0
    for x, y in zip(raw, raw2):
        if y[2] and not x[2] and x[4] and hash(x[7]) % 7 == 0 and k < 25: k += 1; print("    正:", x[7][:40], "| 1:", x[8][:50], "| 2:", y[8][:50])
