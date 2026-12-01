"""行ごとの自信の値が、読み誤りをどれだけ言い当てるかを測る(自信の低い行だけを LLM などに回す運用の目安)。 usage: python conf_curve.py RESULT.json [dev|test]
  行の正誤 = その行に重なる正解の語(語の面積の半分以上が行に入るもの)がすべて行の文字に含まれていれば正。正解の語と重ならない行は数えない。"""
import json, sys
import numpy as np
import wordeval as W
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; part = sys.argv[2] if len(sys.argv) > 2 else "dev"; C = []; OK = []
for i in sorted(W.WORDS):
    if i not in res or W.is_wdev(i) != (part == "dev") or not res[i]: continue
    L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in res[i]]); T = [W.norm(o["text"]) for o in res[i]]; ok = np.ones(len(L), bool); has = np.zeros(len(L), bool)
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        g = W.norm(t)
        if not g: continue
        iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
        if len(k) == 1: has[k[0]] = True; ok[k[0]] &= g in T[k[0]]
    C += [o["conf"] for o, h in zip(res[i], has) if h]; OK += ok[has].tolist()
C = np.array(C); OK = np.array(OK); print(f"{part}: 正解と照らせた行 {len(C)}、うち読み誤りのある行 {(~OK).sum()} ({(~OK).mean():.3%})")
for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
    f = C < th; print(f"  自信 {th} 未満を「要確認」にすると: 要確認の行 {f.mean():.1%}、読み誤りのうち拾える割合 {(f & ~OK).sum() / max((~OK).sum(), 1):.1%}、残りの行の誤り率 {(~OK[~f]).mean():.2%}")
