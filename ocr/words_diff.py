"""2 つの読み取り結果 A・B を、語の種類ごとに比べる(検証データ C)。usage(ocr/ で): python words_diff.py A.json B.json
  語の種類: 番号・英数字(英字と数字が混じる)/ 数字だけ / 英字だけ / 日本語を含む。O と 0 を含む語は別に数える。"""
import collections, json, re, sys
import wordeval as W
A, B = [{int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()} for f in sys.argv[1:3]]


def kind(g):
    if re.search(r"[ぁ-んァ-ヺ一-龥]", g): return "日本語を含む"
    a, d = bool(re.search(r"[A-Z]", g)), bool(re.search(r"\d", g))
    return "番号(英字と数字)" if a and d else "数字だけ" if d else "英字だけ" if a else "記号など"


tot = collections.Counter(); ok = collections.defaultdict(lambda: [0, 0]); worse = collections.defaultdict(list); better = collections.defaultdict(list); nl = [0, 0]
for i, v in W.WORDS.items():
    if i not in A or i not in B: continue
    nl[0] += len(A[i]); nl[1] += len(B[i])
    for a, b in zip(W.score_page(v["words"], A[i]), W.score_page(v["words"], B[i])):
        k = kind(a[6]); tot[k] += 1; ok[k][0] += a[1]; ok[k][1] += b[1]
        if a[1] and not b[1]: worse[k].append(a[6])
        if b[1] and not a[1]: better[k].append(a[6])
print(f"行の数(正解のあるページ): A {nl[0]}、B {nl[1]}")
for k in sorted(tot, key=lambda k: -tot[k]):
    print(f"{k}: 語 {tot[k]}、読めた語 A {ok[k][0] / tot[k]:.2%} → B {ok[k][1] / tot[k]:.2%}(B で読めなくなった {len(worse[k])}、読めるようになった {len(better[k])})")
    print("    読めなくなった例:", [g for g in worse[k] if len(g) <= 16][:10]); print("    読めるようになった例:", [g for g in better[k] if len(g) <= 16][:10])
o = [(a, b) for k in tot for a, b in [(sum(1 for g in worse[k] if "0" in g or "O" in g), sum(1 for g in better[k] if "0" in g or "O" in g))]]
print("うち O か 0 を含む語: 読めなくなった", sum(a for a, _ in o), "、読めるようになった", sum(b for _, b in o))
