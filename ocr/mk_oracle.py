"""関連判定の原因切り分け用: 「OCR が完全に正しかったら」の文字を作る。対照版 D の文字層(正しい文字)を行ごとにつなぎ、D に対応のないページは完成版 OCR の結果で埋める。
usage: python mk_oracle.py FINAL_RESULT.json OUT.json   (採点専用。学習には使わない)"""
import collections, json, sys
D = {int(k): v for k, v in json.load(open("d_words.json", encoding="utf-8")).items()}; fin = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; out = {}; n = 0
for i, v in fin.items():
    d = D.get(i)
    if d and d["words"]:
        L = collections.defaultdict(list)
        for w in d["words"]: L[w[5]].append(w[4])
        out[i] = [{"text": "".join(ws)} for ws in L.values()]; n += 1
    else: out[i] = [{"text": o["text"]} for o in v]
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("ページ", len(out), "うち正しい文字に置き換えた", n)
