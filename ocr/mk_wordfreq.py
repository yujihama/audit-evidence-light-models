"""wordfreq の頻度表から wordfreq.json を作る。usage: python mk_wordfreq.py OUT.json"""
import json, sys
from wordfreq import top_n_list, get_frequency_dict
out = {}
for lang, n in (("ja", 90000), ("en", 25000)): d = get_frequency_dict(lang); out[lang] = [[w, d[w]] for w in top_n_list(lang, n)]
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False); print(len(out["ja"]), len(out["en"]))
