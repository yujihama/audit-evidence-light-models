"""金額・数値の語の「検出もれ」(重なる行が無い)の中身を調べる。どのファイル・どんな語・どんな大きさかを出す。 usage: python miss_amount.py RESULT.json"""
import collections, json, re, sys
import numpy as np
import wordeval as W
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; byf = collections.Counter(); ex = collections.defaultdict(list); hs = []; tot = 0
for i, v in W.WORDS.items():
    if i not in res or not W.is_wdev(i): continue
    sc = W.score_page(v["words"], res[i]); ws = [w for w in v["words"] if W.norm(w[4])]
    for w, s in zip(ws, sc):
        g = s[6]
        if not re.fullmatch(r"[¥0-9,.\-+%()]+", g) or re.fullmatch(r"[0-9]+", g): continue
        tot += 1
        if not s[3]:
            byf[W.FKEY(i)] += 1; hs.append(w[3] - w[1]); ex[W.FKEY(i)].append((i, g, [round(float(x)) for x in w[:4]]))
print("金額・数値の語", tot, "検出もれ", sum(byf.values()), "語の高さ(画素)の中央値", np.median(hs) if hs else None)
for f, n in byf.most_common(8): print(" ", n, f, ex[f][:6])
