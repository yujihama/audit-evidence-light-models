"""検出もれに変わった語を見る: python miss.py WORK BASE NEW"""
import sys, json
SP = "/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad"; sys.path.insert(0, SP + "/wtA/ocr"); import eval_pdf as E
work = f"{SP}/ir/{sys.argv[1]}"; gt = json.load(open(f"{work}/gt.json", encoding="utf-8"))["pages"]
A = json.load(open(f"{work}/res_{sys.argv[2]}.json", encoding="utf-8")); B = json.load(open(f"{work}/res_{sys.argv[3]}.json", encoding="utf-8")); n = 0
def near(ls, u):
    x0, y0, x1, y1 = u[:4]; out = []
    for o in ls:
        xs = [p[0] for p in o["box"]]; ys = [p[1] for p in o["box"]]
        if min(xs) < x1 and max(xs) > x0 and min(ys) < y1 and max(ys) > y0: out.append((o["text"][:30], round(o.get("conf", 0), 2), o.get("reader"), [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]))
    return out
drop = {}
for pid, v in gt.items():
    la, lb = A["pages"][pid]["lines"], B["pages"][pid]["lines"]; sa = E.score_page(v["units"], la); sb = E.score_page(v["units"], lb)
    if len(la) != len(lb): drop[pid] = (len(la), len(lb), A["pages"][pid].get("dropped"), B["pages"][pid].get("dropped"))
    for u, a, b in zip(v["units"], sa, sb):
        if a["det"] and not b["det"]:
            n += 1
            if n <= 14: print(pid, repr(u[4]), "size", round(a["size"], 1), [round(t) for t in u[:4]], "\n   前:", near(la, u)[:2], "\n   後:", near(lb, u)[:2])
print("もれに変わった語", n, "| 行の数が変わったページ", len(drop)); print(list(drop.items())[:8]); print(list(A["pages"][next(iter(gt))].keys()))
