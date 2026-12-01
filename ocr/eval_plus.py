"""確かめ直しの仕組み(checks.OcrPlus)を検証データ C で採点する。 usage: python eval_plus.py NAME LINE.onnx DET.onnx CHECK.onnx [dev|all] [DROP=0.9] [ACCEPT=0.6] [RECOVER=1]
  出すもの: 読めた語・検出もれ(wordeval と同じ)、正解の語と重ならない行の数(誤検知の候補)、落とした行のうち正解の語と重なっていた数(落としすぎ)、読み足した行の数と当たり。"""
import json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
name, line, det, chk = sys.argv[1:5]; part = sys.argv[5] if len(sys.argv) > 5 else "dev"; pipe = OcrPlus(line, det, chk, drop=float(sys.argv[6]) if len(sys.argv) > 6 else 0.9, accept=float(sys.argv[7]) if len(sys.argv) > 7 else 0.6, recover=(sys.argv[8] if len(sys.argv) > 8 else "1") == "1", drop_conf=float(sys.argv[9]) if len(sys.argv) > 9 else 0.7)
res = {}; nsp = ndrop = ndrop_gt = nrec = nrec_gt = nl = 0; pages = [i for i in sorted(W.WORDS) if part == "all" or W.is_wdev(i)]


def cover(boxes, words):
    """箱ごとに、面積のうち正解の語が占める割合。"""
    if not len(boxes) or not len(words): return np.zeros(len(boxes))
    Q = np.array(boxes, np.float32); L = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1); G = np.array([w[:4] for w in words], np.float32); iw = np.clip(np.minimum(L[:, None, 2], G[None, :, 2]) - np.maximum(L[:, None, 0], G[None, :, 0]), 0, None); ih = np.clip(np.minimum(L[:, None, 3], G[None, :, 3]) - np.maximum(L[:, None, 1], G[None, :, 1]), 0, None)
    return (iw * ih).sum(1) / np.maximum((L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1]), 1e-6)


for i in pages:
    info = {}; r = pipe(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE), info); res[i] = r; ws = W.WORDS[i]["words"]; c = cover([o["box"] for o in r], ws); nl += len(r); nsp += int((c < 0.05).sum()); cd = cover(info["dropped"], ws); ndrop += len(cd); ndrop_gt += int((cd >= 0.05).sum()); rec = np.array([o["src"] == "rec" for o in r], bool); nrec += int(rec.sum()); nrec_gt += int((c[rec] >= 0.05).sum()) if len(r) else 0
json.dump(res, open(f"results_w/{name}.json", "w", encoding="utf-8"), ensure_ascii=False); n = len(pages); t = pipe.t
print(f"== {name}: {n} ページ、行 {nl / n:.1f}/ページ | 検出 {1000 * t[0] / n:.0f}、切り抜き {1000 * t[1] / n:.0f}、行の確認 {1000 * t[2] / n:.0f}、読み取り {1000 * t[3] / n:.0f}、抽出漏れの確認 {1000 * t[4] / n:.0f} ms/ページ")
print(f"   正解の語と重ならない行 {nsp} | 落とした行 {ndrop}(うち正解の語と重なる = 落としすぎ {ndrop_gt})| 読み足した行 {nrec}(うち正解の語と重なる {nrec_gt})"); W.evaluate(res)
