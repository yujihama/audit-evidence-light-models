"""確かめ直しの仕組みの最終採点(検証データ C、全 425 ページを処理し、正解のあるページで採点)。 usage: python eval_plus2.py NAME LINE.onnx DET.onnx CHECK.onnx SECOND_LINE.onnx
  wordeval の指標に加え、開発用・確認用の半分ごとに: 正解の語と重ならない行、落とした行と落としすぎ、読み足した行と当たり、要確認の行の割合、読み誤りのうち要確認に入った割合、要確認でない行の誤り率。"""
import collections, glob, json, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
name, line, det, chk, sec = sys.argv[1:6]; pipe = OcrPlus(line, det, chk, second=sec); res = {}; S = collections.defaultdict(lambda: collections.Counter()); n = 0


def boxes4(bs): Q = np.array(bs, np.float32).reshape(-1, 4, 2); return np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)


def cover(L, words):
    if not len(L) or not len(words): return np.zeros(len(L))
    G = np.array([w[:4] for w in words], np.float32); iw = np.clip(np.minimum(L[:, None, 2], G[None, :, 2]) - np.maximum(L[:, None, 0], G[None, :, 0]), 0, None); ih = np.clip(np.minimum(L[:, None, 3], G[None, :, 3]) - np.maximum(L[:, None, 1], G[None, :, 1]), 0, None); return (iw * ih).sum(1) / np.maximum((L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1]), 1e-6)


for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4]); info = {}; r = pipe(cv2.imread(f, cv2.IMREAD_GRAYSCALE), info); res[i] = r; n += 1
    if i not in W.WORDS: continue
    c = S["wdev" if W.is_wdev(i) else "wtest"]; ws = [w for w in W.WORDS[i]["words"] if W.norm(w[4])]; L = boxes4([o["box"] for o in r]); cv = cover(L, ws); rec = np.array([o["src"] == "rec" for o in r], bool); chk_ = np.array([o["check"] for o in r], bool); cd = cover(boxes4(info["dropped"]), ws)
    c["行"] += len(r); c["重ならない行"] += int((cv < 0.05).sum()); c["落とした行"] += len(cd); c["落としすぎ"] += int((cd >= 0.05).sum()); c["読み足した行"] += int(rec.sum()); c["読み足しの当たり"] += int((cv[rec] >= 0.05).sum()) if len(r) else 0
    if len(r):
        T = [W.norm(o["text"]) for o in r]; ok = np.ones(len(r), bool); has = np.zeros(len(r), bool)
        for x0, y0, x1, y1, t, _ in ws:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
            if len(k) == 1: has[k[0]] = True; ok[k[0]] &= W.norm(t) in T[k[0]]
        c["照らせた行"] += int(has.sum()); c["誤りの行"] += int((has & ~ok).sum()); c["要確認"] += int((has & chk_).sum()); c["要確認に入った誤り"] += int((has & ~ok & chk_).sum()); c["要確認でない行の誤り"] += int((has & ~ok & ~chk_).sum())
json.dump(res, open(f"results_w/{name}.json", "w", encoding="utf-8"), ensure_ascii=False); t = pipe.t
print(f"== {name}: {n} ページ | 検出 {1000 * t[0] / n:.0f}、切り抜き {1000 * t[1] / n:.0f}、行の確認 {1000 * t[2] / n:.0f}、読み取り {1000 * t[3] / n:.0f}、抽出漏れの確認 {1000 * t[4] / n:.0f}、2 人目の読み {1000 * t[5] / n:.0f} ms/ページ(手元 PC)")
for part in ("wdev", "wtest"):
    c = S[part]; print(f"  {part}: 行 {c['行']} | 正解の語と重ならない行 {c['重ならない行']} | 落とした行 {c['落とした行']}(落としすぎ {c['落としすぎ']})| 読み足した行 {c['読み足した行']}(当たり {c['読み足しの当たり']})| 行の誤り率 {c['誤りの行'] / max(c['照らせた行'], 1):.2%} | 要確認の行 {c['要確認'] / max(c['照らせた行'], 1):.1%}、誤りのうち要確認に入った割合 {c['要確認に入った誤り'] / max(c['誤りの行'], 1):.1%}、要確認でない行の誤り率 {c['要確認でない行の誤り'] / max(c['照らせた行'] - c['要確認'], 1):.2%}")
out = W.evaluate(res); json.dump({"words": out, "stats": {k: dict(v) for k, v in S.items()}}, open(f"results_w/{name}.score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
