"""読んだ後の規則あり(A)・なし(B)の読み取り結果を、語ごとに比べる(検証データ C)。usage(ocr/ で): python norule_diff.py results_w/norule_prev.json results_w/norule_new.json"""
import collections, json, sys
import wordeval as W
A, B = [{int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()} for f in sys.argv[1:3]]
worse = collections.defaultdict(list); better = collections.defaultdict(list); n = collections.Counter(); KANA = set("一ー口ロ力カ二ニ工エ夕タ卜ト八ハべベぺペ")


def kind(g):
    k = any(c in KANA for c in g); o = any(c in "0O" for c in g)
    return "かな・漢字のそっくりな字" if k and not o else "O と 0" if o and not k else "両方" if k and o else "その他"


for i, v in W.WORDS.items():
    if i not in A or i not in B: continue
    part = "開発用" if W.is_wdev(i) else "確認用"
    for a, b in zip(W.score_page(v["words"], A[i]), W.score_page(v["words"], B[i])):
        n[part] += 1
        if a[1] and not b[1]: worse[part].append((kind(a[6]), a[6]))
        if b[1] and not a[1]: better[part].append((kind(a[6]), a[6]))
for part in ("開発用", "確認用"):
    w, b = worse[part], better[part]; print(f"{part}: 語 {n[part]}、規則を外して読めなくなった語 {len(w)}({len(w) / n[part]:.2%})、読めるようになった語 {len(b)}")
    for name, xs in (("  読めなくなった", w), ("  読めるようになった", b)):
        c = collections.Counter(k for k, _ in xs); print(name, dict(c))
        for k in c: print("    ", k, "例:", [g for kk, g in xs if kk == k][:8])
