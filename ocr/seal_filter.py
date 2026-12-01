"""押印候補のふるい(濃さ strong・くっきりさ crisp のしきい値)を dev 半分で選び、test 半分で確かめる。 usage: python seal_filter.py seal_stats.json OUT.json"""
import json, sys
import numpy as np
R = json.load(open(sys.argv[1], encoding="utf-8")); NEG = ("cord", "sroie", "flow", "funsd")


def score(rows, ts, tc):
    keep = lambda r: sum(x["strong"] >= ts and x["crisp"] >= tc for x in r["det"]); st = [r for r in rows if r["set"] == "stamp"]; ng = [r for r in rows if r["set"] in NEG]; k = [keep(r) for r in st]; kn = [keep(r) for r in ng]
    return {"印影つき: ページ数": len(st), "数が正解と一致": sum(a == r["true"] for a, r in zip(k, st)), "1つ以上見つけた": sum(a > 0 for a in k), "正解の合計": sum(r["true"] for r in st), "見つけた合計": sum(k), "拾えた数(ページごとに正解数まで)": sum(min(a, r["true"]) for a, r in zip(k, st)),
            "余分に見つけた数": sum(max(a - r["true"], 0) for a, r in zip(k, st)), "印影なし: ページ数": len(ng), "誤って見つけたページ": sum(a > 0 for a in kn), "誤って見つけた合計": sum(kn)}


dev = [r for r in R if r["dev"]]; test = [r for r in R if not r["dev"]]; best = None
for ts in (0.004, 0.006, 0.008, 0.01, 0.012, 0.015, 0.02):
    for tc in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        s = score(dev, ts, tc); v = s["拾えた数(ページごとに正解数まで)"] - s["余分に見つけた数"] - 2 * s["誤って見つけた合計"]   # 拾い漏れ 1 = 余分 1 = 印影なしページでの誤検出 0.5
        if best is None or v > best[0]: best = (v, ts, tc)
_, ts, tc = best; out = {"strong>=": ts, "crisp>=": tc, "dev": score(dev, ts, tc), "test": score(test, ts, tc), "ふるいなし test": score(test, 0, 0)}
C = [r for r in R if r["set"] == "C"]; kc = [sum(x["strong"] >= ts and x["crisp"] >= tc for x in r["det"]) for r in C]
out["C"] = {"ページ数": len(C), "見つけたページ": sum(a > 0 for a in kc), "見つけた合計": sum(kc), "分類器の印影あり/見つけた": {f"{f}/{g}": sum(1 for a, r in zip(kc, C) if r["flag"] == f and (a > 0) == g) for f in (True, False) for g in (True, False)}}
for k, v in out.items(): print(k, v)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
