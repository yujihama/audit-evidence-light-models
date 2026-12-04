"""精度の表: BASE と比べる。usage: python acc.py WORK BASE NAME [NAME…]"""
import sys, json, os
SP = "/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad"; sys.path.insert(0, SP + "/wtA/ocr"); import eval_pdf as E
work = sys.argv[1]; work = work if "/" in work else f"{SP}/ir/{work}"; gt = json.load(open(f"{work}/gt.json", encoding="utf-8"))["pages"]; charset = set(open(SP + "/wtA/ocr/models/g3f/chars.txt", encoding="utf-8").read().rstrip("\n"))
def load(name):
    R = json.load(open(f"{work}/res_{name}.json", encoding="utf-8")); rows = []; nl = nc = nd = 0; lines = []
    for pid, v in gt.items():
        sc = E.score_page(v["units"], R["pages"][pid]["lines"])
        for r, u in zip(sc, v["units"]): r["out"] = any(c not in charset for c in E.norm(u[4], False))
        rows += sc; ls = R["pages"][pid]["lines"]; nl += len(ls); nc += sum(bool(o.get("check")) for o in ls); nd += sum(o.get("reader") == "hard" for o in ls); lines += [(pid, o["text"], bool(o.get("check"))) for o in ls]
    return R, rows, (nl, nc, nd), lines
def ag(rows): n = max(sum(r["n"] for r in rows), 1); return 100 * sum(r["n"] * r["acc"] for r in rows) / n, 100 * sum(r["hit"] for r in rows) / max(len(rows), 1), 100 * sum(not r["det"] for r in rows) / max(len(rows), 1)
base = None
for nm in sys.argv[2:]:
    R, rows, (nl, nc, nd), lines = load(nm); a = ag(rows); v = ag([r for r in rows if r["vert"]]); s = ag([r for r in rows if not r["vert"] and not r["out"] and r["size"] < 7])
    msg = f"{nm:16s} 字 {a[0]:.2f} 語 {a[1]:.2f} もれ {a[2]:.2f} | 縦 字 {v[0]:.2f} | 7pt 字 {s[0]:.2f} 語 {s[1]:.2f} もれ {s[2]:.2f} | 行 {nl} 要確認 {100 * nc / nl:.1f}% 読み直し {nd}"
    if base is None: base = (rows, lines)
    else:
        fx = [x for x, y in zip(base[0], rows) if not x["hit"] and y["hit"]]; br = [x for x, y in zip(base[0], rows) if x["hit"] and not y["hit"]]; msg += f" | 良 {len(fx)}(横 {sum(not x['vert'] for x in fx)}) 悪 {len(br)}(横 {sum(not x['vert'] for x in br)})"
        if len(lines) == len(base[1]): msg += f" | 読みの違う行 {sum(a[1] != b[1] for a, b in zip(base[1], lines))} 印の違う行 {sum(a[2] != b[2] for a, b in zip(base[1], lines))}"
    print(msg)
