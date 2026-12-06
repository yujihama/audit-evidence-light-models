"""表の採点結果(eval_table.py の OUT.json)を、文書ごと・誤りの種類ごとにまとめる。usage: python tab_ana.py OUT.json [N]"""
import collections, json, sys
R = json.load(open(sys.argv[1], encoding="utf-8")); C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
D = collections.defaultdict(lambda: collections.Counter())
for i, a, perfect, gr, gc, pr, pc, cm, ng, npd in R["per"]:
    d = D[C[i]["file"]]; d["表"] += 1; d["正解"] += perfect; d["列-"] += pc < gc; d["列+"] += pc > gc; d["行-"] += pr < gr; d["行+"] += pr > gr; d["形は合うがセルが違う"] += (pr == gr and pc == gc and not perfect); d["セル不足"] += ng - cm; d["セル余分"] += npd - cm; d.setdefault("pages", set()); d["p"] = 0
    D[C[i]["file"]].setdefault("pg", set()).add(i)
rows = sorted(D.items(), key=lambda kv: -(kv[1]["表"] - kv[1]["正解"]))
print("文書 | 種類 | 表 | 正解 | 列- 列+ 行- 行+ 形○セル× | セル不足 余分 | ページ")
ty = {r["file"]: r["type"] for r in C}
for f, d in rows[:N]: print(f"{f[:44]:44s} {str(ty[f])[:10]:10s} {d['表']:3d} {d['正解']:3d} | {d['列-']:2d} {d['列+']:2d} {d['行-']:2d} {d['行+']:2d} {d['形は合うがセルが違う']:2d} | {d['セル不足']:4d} {d['セル余分']:4d} | {sorted(d['pg'])[:8]}")
T = collections.Counter()
for f, d in D.items():
    for k in ("表", "正解", "列-", "列+", "行-", "行+", "形は合うがセルが違う", "セル不足", "セル余分"): T[k] += d[k]
print(dict(T))
