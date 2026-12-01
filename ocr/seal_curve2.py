"""探す側のしきい値を変えた集計どうしを、同じふるい(strong)で比べる。 usage: python seal_curve2.py STATS.json [STATS.json ...]"""
import json, sys
NEG = ("cord", "sroie", "flow", "funsd")
for f in sys.argv[1:]:
    R = json.load(open(f, encoding="utf-8")); print(f)
    for part in (True, False):
        rows = [r for r in R if r["dev"] == part]; st = [r for r in rows if r["set"] == "stamp"]; ng = [r for r in rows if r["set"] in NEG]; C = [r for r in R if r["set"] == "C"]
        for ts in (0, 0.002, 0.005, 0.01):
            k = [sum(x["strong"] >= ts for x in r["det"]) for r in st]; kn = [sum(x["strong"] >= ts for x in r["det"]) for r in ng]; kc = [sum(x["strong"] >= ts for x in r["det"]) for r in C]
            print(f"  {'dev ' if part else 'test'} strong>={ts:<5} 印影つき {len(st)}: 一致 {sum(a == r['true'] for a, r in zip(k, st))} 拾えた {sum(min(a, r['true']) for a, r in zip(k, st))}/{sum(r['true'] for r in st)} 余分 {sum(max(a - r['true'], 0) for a, r in zip(k, st))} 0個 {sum(a == 0 for a in k)} | 印影なし {len(ng)}: 誤検出ページ {sum(a > 0 for a in kn)} 個数 {sum(kn)} | C: {sum(a > 0 for a in kc)} ページ {sum(kc)} 個")
