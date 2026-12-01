"""OCR の結果(results_w/NAME.json: ページ番号 → 行の一覧)を、関連判定の採点に使う状態ファイルの TXT に足す。これまでの比較と同じく、PDF の文字層を後ろに付ける。
usage: python add_tag.py STATE_IN.pkl STATE_OUT.pkl TAG RESULT.json [TAG RESULT.json ...]   TAG の末尾が _nl なら文字層を付けない(C の文字層はわざと誤りを混ぜてあるので、その影響を見る用)"""
import json, pickle, sys
st = pickle.load(open(sys.argv[1], "rb")); layer = st["TXT"]["layer"]
for tag, f in zip(sys.argv[3::2], sys.argv[4::2]):
    res = {int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()}; st["TXT"][tag] = {i: "\n".join(o["text"] for o in res.get(i, [])) + ("" if tag.endswith("_nl") else "\n" + layer.get(i, "")) for i in layer}; print(tag, "ページ", len(res), "字数", sum(len(v) for v in st["TXT"][tag].values()))
pickle.dump(st, open(sys.argv[2], "wb"))
