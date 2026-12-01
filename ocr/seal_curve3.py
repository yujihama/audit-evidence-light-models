"""ふるい(strong・crisp・s1)の条件を広めに並べる。条件は dev で選び、test は確かめるだけ。 usage: python seal_curve3.py STATS.json"""
import json, sys
NEG = ("cord", "sroie", "flow", "funsd"); R = json.load(open(sys.argv[1], encoding="utf-8")); C = [r for r in R if r["set"] == "C"]
for ts in (0.01, 0.015, 0.02, 0.03):
    for tc in (0, 0.2, 0.3, 0.4):
        for t1 in (0, 0.7):
            f = lambda x: x["strong"] >= ts and x["crisp"] >= tc and x["s1"] >= t1; line = f"strong>={ts:<5} crisp>={tc:<3} s1>={t1:<3}"
            for part in (True, False):
                rows = [r for r in R if r["dev"] == part]; st = [r for r in rows if r["set"] == "stamp"]; ng = [r for r in rows if r["set"] in NEG]; k = [sum(f(x) for x in r["det"]) for r in st]; kn = [sum(f(x) for x in r["det"]) for r in ng]
                line += f" | {'dev' if part else 'test'}: 拾 {sum(min(a, r['true']) for a, r in zip(k, st))}/{sum(r['true'] for r in st)} 余 {sum(max(a - r['true'], 0) for a, r in zip(k, st))} 誤 {sum(a > 0 for a in kn)}/{len(ng)}"
            kc = [sum(f(x) for x in r["det"]) for r in C]; print(line, f"| C {sum(a > 0 for a in kc)}p {sum(kc)}個")
