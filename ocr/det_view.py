"""自作の検出の結果を目で確かめる: 箱(赤)と、正解の語のうち「重なる行が無い」もの(青で塗る)を重ねた画像を作る。開発用の半分(wdev)のページだけ。
usage: python det_view.py RESULT.json PAGE [PAGE ...]   PAGE を省くと、検出もれの多いページを一覧で出す"""
import json, sys
import numpy as np, cv2
import wordeval as W
res = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; pages = [int(p) for p in sys.argv[2:]]
if not pages:
    rows = []
    for i, v in W.WORDS.items():
        if not W.is_wdev(i) or i not in res: continue
        sc = W.score_page(v["words"], res[i]); miss = sum(not s[3] for s in sc); bad = sum(not s[1] for s in sc); rows.append((miss, bad, len(sc), i, W.ROWS[i]["doc"][:18]))
    for r in sorted(rows, reverse=True)[:25]: print("検出もれ %d 読めず %d / 語 %d  ページ %d %s" % r)
for i in pages:
    g = cv2.imread(f"cpages/{i:04d}.jpg"); sc = W.score_page(W.WORDS[i]["words"], res[i]); ws = [w for w in W.WORDS[i]["words"] if W.norm(w[4])]
    for w, s in zip(ws, sc):
        if not s[3]: cv2.rectangle(g, (int(w[0]), int(w[1])), (int(w[2]), int(w[3])), (255, 80, 0), -1)
        elif not s[1]: cv2.rectangle(g, (int(w[0]), int(w[1])), (int(w[2]), int(w[3])), (0, 200, 255), 2)
    cv2.polylines(g, [np.round(np.array(o["box"])).astype(np.int32) for o in res[i]], True, (0, 0, 255), 1); cv2.imwrite(f"peek/dv_{i}.jpg", g); print("peek/dv_%d.jpg" % i, g.shape, "検出もれ", sum(not s[3] for s in sc), "読めず", sum(not s[1] for s in sc), "/", len(sc))
