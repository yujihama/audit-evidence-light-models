"""本体(checks.OcrPlus)に「v3 で振り分けて h1 に回す」を組み込んだときの採点(検証データ C、全 425 ページを処理し、正解のあるページで採点)。eval_plus2.py と同じ指標に、h1 に回した行の割合と時間を足す。
usage: python eval_plus3.py NAME LINE.onnx DET.onnx CHECK.onnx SECOND_LINE.onnx [VER.onnx HARD_LINE.onnx [TAU]]   (VER 以降を省くと振り分けなし)"""
import collections, glob, json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
name, line, det, chk, sec = sys.argv[1:6]; route = tuple(sys.argv[6:8]) if len(sys.argv) > 7 else None; pipe = OcrPlus(line, det, chk, second=sec, route=route, tau=float(sys.argv[8]) if len(sys.argv) > 8 else 0.5, second_skip=float(os.environ["SECOND_SKIP"]) if os.environ.get("SECOND_SKIP") else None, route_skip=float(os.environ["ROUTE_SKIP"]) if os.environ.get("ROUTE_SKIP") else None); res = {}; S = collections.defaultdict(lambda: collections.Counter()); n = 0


def boxes4(bs): Q = np.array(bs, np.float32).reshape(-1, 4, 2); return np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)


def cover(L, words):
    if not len(L) or not len(words): return np.zeros(len(L))
    G = np.array([w[:4] for w in words], np.float32); iw = np.clip(np.minimum(L[:, None, 2], G[None, :, 2]) - np.maximum(L[:, None, 0], G[None, :, 0]), 0, None); ih = np.clip(np.minimum(L[:, None, 3], G[None, :, 3]) - np.maximum(L[:, None, 1], G[None, :, 1]), 0, None); return (iw * ih).sum(1) / np.maximum((L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1]), 1e-6)


for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4]); info = {}; r = pipe(cv2.imread(f, cv2.IMREAD_GRAYSCALE), info); res[i] = r; n += 1
    if i not in W.WORDS: continue
    c = S["wdev" if W.is_wdev(i) else "wtest"]; ws = [w for w in W.WORDS[i]["words"] if W.norm(w[4])]; L = boxes4([o["box"] for o in r]); chk_ = np.array([o["check"] for o in r], bool); hard = np.array([o["reader"] == "hard" for o in r], bool); c["行"] += len(r)
    if len(r):
        T = [W.norm(o["text"]) for o in r]; ok = np.ones(len(r), bool); has = np.zeros(len(r), bool)
        for x0, y0, x1, y1, t, _ in ws:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
            if len(k) == 1: has[k[0]] = True; ok[k[0]] &= W.norm(t) in T[k[0]]
        c["照らせた行"] += int(has.sum()); c["誤りの行"] += int((has & ~ok).sum()); c["h1 の行"] += int((has & hard).sum()); c["h1 の行の誤り"] += int((has & hard & ~ok).sum())
        for tag, fl in (("要確認", chk_), ("要確認か h1", chk_ | hard)): c[tag] += int((has & fl).sum()); c[tag + "に入った誤り"] += int((has & ~ok & fl).sum()); c[tag + "でない行の誤り"] += int((has & ~ok & ~fl).sum())
json.dump(res, open(f"results_w/{name}.json", "w", encoding="utf-8"), ensure_ascii=False); t = pipe.t
print(f"== {name}: {n} ページ | 検出 {1000 * t[0] / n:.0f}、切り抜き {1000 * t[1] / n:.0f}、行の確認 {1000 * t[2] / n:.0f}、読み取り {1000 * t[3] / n:.0f}、抽出漏れの確認 {1000 * t[4] / n:.0f}、2 人目の読み {1000 * t[5] / n:.0f}、振り分けと読み直し {1000 * t[6] / n:.0f}、合計 {1000 * sum(t) / n:.0f} ms/ページ(手元 PC)| h1 に回した行 {pipe.nroute[0] / max(pipe.nroute[1], 1):.1%}")
for part in ("wdev", "wtest"):
    c = S[part]; print(f"  {part}: 行 {c['行']} | 行の誤り率 {c['誤りの行'] / max(c['照らせた行'], 1):.2%} | h1 が読んだ行 {c['h1 の行']}(うち誤り {c['h1 の行の誤り']})| " + " | ".join(f"{tag}: 行の {c[tag] / max(c['照らせた行'], 1):.1%}、誤りのうち入った割合 {c[tag + 'に入った誤り'] / max(c['誤りの行'], 1):.1%}、外の行の誤り率 {c[tag + 'でない行の誤り'] / max(c['照らせた行'] - c[tag], 1):.2%}" for tag in ("要確認", "要確認か h1")))
out = W.evaluate(res); json.dump({"words": out, "stats": {k: dict(v) for k, v in S.items()}}, open(f"results_w/{name}.score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
