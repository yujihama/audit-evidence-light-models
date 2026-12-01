"""読めなかった語の実例を出す(正解 → その場所の読み)。日本語と英数字の混在、日本語だけ、の 2 種類。開発用の半分だけ。 usage: python err_show.py RESULT.json"""
import collections, json, re, sys
import wordeval as W
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; raw = W.evaluate(res, verbose=False, keep=True)["_raw"]["wdev"]; mix = []; jp = []; cnt = collections.Counter()
for x in raw:
    g, T = x[7], x[8]
    if x[3] or not x[4] or re.fullmatch(r"[\x20-\x7e¥]+", g): continue
    (mix if re.search(r"[\x21-\x7e]", g) else jp).append((g, T[:60], W.FKEY(x[0]).split("/")[-1]))
for name, L in (("混在", mix), ("日本語", jp)):
    print("==", name, len(L)); c = collections.Counter(f for _, _, f in L); print("  ファイル別:", c.most_common(6)); c2 = collections.Counter(g for g, _, _ in L); print("  多い語:", c2.most_common(25))
    for g, T, f in L[::max(1, len(L) // 25)][:25]: print("   ", g, "→", T, "|", f)
