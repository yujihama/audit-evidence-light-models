"""比較用: PP-OCRv5 の結果(位置と文字)を、同じ正解(c_gt.json)で採点する。 usage: python pp_eval.py NAME PREFIX   PREFIX.*.json = {ページ: {boxes, txts}}(c_box または colab_results/pp1280)"""
import glob, json, sys
import wordeval as W
res = {}
for f in glob.glob(sys.argv[2] + ".*.json"):
    for k, v in json.load(open(f, encoding="utf-8")).items(): res[int(k)] = [{"box": b, "text": t} for b, t in zip(v["boxes"], v["txts"])]
json.dump(res, open(f"results_w/{sys.argv[1]}.json", "w", encoding="utf-8"), ensure_ascii=False); print("==", sys.argv[1], len(res), "ページ"); out = W.evaluate(res); json.dump(out, open(f"results_w/{sys.argv[1]}.score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
