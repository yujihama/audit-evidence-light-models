"""2 つの結果の読みが同じか: python same.py WORK A B"""
import sys, json
w, a, b = sys.argv[1:4]; A = json.load(open(f"{w}/res_{a}.json", encoding="utf-8"))["pages"]; B = json.load(open(f"{w}/res_{b}.json", encoding="utf-8"))["pages"]
key = lambda p: [(o["text"], [[round(float(x), 1) for x in q] for q in o["box"]], bool(o.get("check"))) for o in p["lines"]]
same = [k for k in A if k in B and key(A[k]) == key(B[k])]; txt = [k for k in A if k in B and [o["text"] for o in A[k]["lines"]] == [o["text"] for o in B[k]["lines"]]]
print(f"{a} と {b}: ページ {len(A)} / {len(B)} | 読み・枠・要確認の印がすべて同じページ {len(same)} | 読みが同じページ {len(txt)} | 行 {sum(len(p['lines']) for p in A.values())} / {sum(len(p['lines']) for p in B.values())}")
