"""悪くなった語・良くなった語の中身を見る。usage: python wdiff.py WORK BASE NEW [N=40]"""
import sys, json, os, collections, difflib
SP = "/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad"; sys.path.insert(0, SP + "/wtA/ocr"); import eval_pdf as E
work = f"{SP}/ir/{sys.argv[1]}"; gt = json.load(open(f"{work}/gt.json", encoding="utf-8"))["pages"]; A = json.load(open(f"{work}/res_{sys.argv[2]}.json", encoding="utf-8")); B = json.load(open(f"{work}/res_{sys.argv[3]}.json", encoding="utf-8")); N = int(sys.argv[4]) if len(sys.argv) > 4 else 40
bad = []; good = []
for pid, v in gt.items():
    a = E.score_page(v["units"], A["pages"][pid]["lines"]); b = E.score_page(v["units"], B["pages"][pid]["lines"])
    for x, y in zip(a, b):
        if x["hit"] and not y["hit"]: bad.append((pid, x, y))
        if y["hit"] and not x["hit"]: good.append((pid, x, y))
def kind(x, y):
    if not y["det"]: return "検出なし"
    if len(y["T"]) < 0.5 * len(x["T"]): return "行が欠けた"
    return "字の違い"
def subs(g, T):
    """正解 g と読み T の、置き換わった字の組"""
    out = []; 
    if len(T) > len(g) * 3: return out
    sm = difflib.SequenceMatcher(None, x["T"], y["T"], autojunk=False)
    return out
for name, rows in (("悪くなった語", bad), ("良くなった語", good)):
    print(f"== {name} {len(rows)} | 種類 {dict(collections.Counter(kind(x, y) for _, x, y in rows))} | 7pt 未満 {sum(x['size'] < 7 for _, x, y in rows)} 縦 {sum(x['vert'] for _, x, y in rows)} | ページ別の上位 {collections.Counter(p for p, _, _ in rows).most_common(6)}")
    C = collections.Counter()
    for _, x, y in rows:
        sm = difflib.SequenceMatcher(None, x["T"], y["T"], autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op != "equal" and i2 - i1 <= 2 and j2 - j1 <= 2: C[(x["T"][i1:i2], y["T"][j1:j2])] += 1
    print("  読みの変わり方(前 → 後)の上位:", " ".join(f"{a or '∅'}→{b or '∅'}×{n}" for (a, b), n in C.most_common(45)))
    for pid, x, y in rows[:N]: print(f"  {pid} {x['size']:.1f}pt 正解[{x['g']}] 前[{x['T'][:40]}] 後[{y['T'][:40]}]")
