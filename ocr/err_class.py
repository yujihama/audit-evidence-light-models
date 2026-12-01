"""残っている読み誤りを、語の種類(領域)ごとに分ける。どの領域に専門のモデルを作ると効くかを見るため。開発用の半分(wdev)だけを見る。
usage: python err_class.py RESULT.json"""
import collections, json, re, sys
from rapidfuzz.distance import Levenshtein
import wordeval as W


def kind(g):
    if re.fullmatch(r"[0-9]+", g): return "数字だけ"
    if re.fullmatch(r"[¥0-9,.\-+%()]+", g): return "金額・数値(記号つき)"
    if re.fullmatch(r"[0-9/.\-:年月日時分]+", g) and re.search(r"[/年月:]", g): return "日付・時刻"
    if re.fullmatch(r"[A-Z0-9\-_/.#]+", g): return "番号・コード(英数字と記号)" if re.search(r"[0-9]", g) and re.search(r"[A-Z]", g) else "英字だけ"
    if re.fullmatch(r"[\x20-\x7e]+", g): return "その他の英数字"
    if re.fullmatch(r"[゠-ヿー]+", g): return "カタカナだけ"
    if re.search(r"[\x21-\x7e]", g): return "日本語と英数字の混在"
    return "日本語(漢字・かな)"


res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; raw = W.evaluate(res, verbose=False, keep=True)["_raw"]["wdev"]; st = collections.defaultdict(lambda: [0, 0, 0, 0]); sub = collections.defaultdict(collections.Counter)
for x in raw:
    g, T = x[7], x[8]; k = kind(g); s = st[k]; s[0] += 1
    if x[3]: continue   # 大小区別ありで読めた
    s[1] += 1
    if not x[4]: s[2] += 1; continue   # 検出もれ
    # 一番近い部分を探して、字の入れ替わりを数える
    best = None
    for a in range(0, max(1, len(T) - len(g) + 1)):
        c = T[a:a + len(g)]; d = Levenshtein.distance(g, c)
        if best is None or d < best[0]: best = (d, c)
    if best and best[0] <= 2 and len(best[1]) == len(g):
        s[3] += 1
        for p, q in zip(g, best[1]):
            if p != q: sub[k][p + "→" + q] += 1
tot = sum(s[1] for s in st.values()); print(f"語 {sum(s[0] for s in st.values())}、読めなかった語 {tot}")
for k, s in sorted(st.items(), key=lambda kv: -kv[1][1]): print(f"  {k}: 語 {s[0]}、誤り {s[1]}({s[1] / s[0]:.2%}、誤り全体の {s[1] / tot:.1%})、うち検出もれ {s[2]}、1〜2 字の入れ替わり {s[3]} | 多い入れ替わり: " + "  ".join(f"{a} {n}" for a, n in sub[k].most_common(10)))
