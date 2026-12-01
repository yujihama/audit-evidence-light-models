"""ふるいの条件ごとに、拾えた数と誤検出の数を並べる(条件は dev 半分で選ぶ。test は確かめるだけ)。 usage: python seal_curve.py seal_stats.json"""
import json, sys
import numpy as np
R = json.load(open(sys.argv[1], encoding="utf-8")); NEG = ("cord", "sroie", "flow", "funsd")


def sc(rows, f):
    st = [r for r in rows if r["set"] == "stamp"]; k = [sum(f(x) for x in r["det"]) for r in st]; out = [sum(a == r["true"] for a, r in zip(k, st)), sum(min(a, r["true"]) for a, r in zip(k, st)), sum(max(a - r["true"], 0) for a, r in zip(k, st))]
    for s in NEG: ng = [r for r in rows if r["set"] == s]; out.append(sum(any(f(x) for x in r["det"]) for r in ng))
    return out


for part in (True, False):
    rows = [r for r in R if r["dev"] == part and r["set"] != "C"]; st = [r for r in rows if r["set"] == "stamp"]
    print("dev" if part else "test", "印影つき", len(st), "正解", sum(r["true"] for r in st), "| 印影なし", {s: sum(r["set"] == s for r in rows) for s in NEG}); print("  strong crisp s1 | 一致 拾えた 余分 | cord sroie flow funsd")
    for ts in (0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.015):
        for tc in (0, 0.2, 0.3):
            for t1 in (0.5, 0.7, 0.85):
                if (tc and not ts): continue
                print(f"  {ts:<6} {tc:<4} {t1:<4} |", *sc(rows, lambda x: x["strong"] >= ts and x["crisp"] >= tc and x["s1"] >= t1))
C = [r for r in R if r["set"] == "C"]
for name, key in (("strong", "strong"), ("crisp", "crisp"), ("s1", "s1"), ("side", "side")):
    for s in ("stamp",) + NEG + ("C",):
        v = np.array([x[key] for r in R if r["set"] == s for x in r["det"]]);
        if len(v): print(name, s, len(v), "分位 10/25/50/75/90:", np.round(np.percentile(v, [10, 25, 50, 75, 90]), 4).tolist())
