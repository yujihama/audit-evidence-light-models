"""向きの判定の確かさを測る: 正しく読めているページ(読めた語 6 割以上。向きの判定が合っている証拠)を 0・90・180・270 度に回し、パイプラインが元の向きに戻せるかを数える。
usage: python orient_test.py LINE.onnx DET.onnx [dev|test]   向きの補正 = 反時計回りに (横倒し + 2×上下逆) × 90 度"""
import collections, json, sys
import pin
import numpy as np, cv2
import wordeval as W
from ocr_pipe import read_page, LineReader, LineDet
rd = LineReader(sys.argv[1]); D = LineDet(sys.argv[2]); part = sys.argv[3] if len(sys.argv) > 3 else "dev"; res = {int(k): v for k, v in json.load(open("results_w/final_d4_g3f.json", encoding="utf-8")).items()}; ok = collections.Counter(); n = collections.Counter(); bad = []
for i in sorted(W.WORDS):
    if W.is_wdev(i) != (part == "dev"): continue
    sc = W.score_page(W.WORDS[i]["words"], res[i])
    if sum(s[1] for s in sc) < 0.6 * len(sc): continue
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); ks = []
    for j in range(4):
        a = np.ascontiguousarray(np.rot90(g, j)); info = {}; r = read_page(a, D(a), rd, None, info); ks.append((int(info.get("side", False)) + 2 * int(info.get("up", False))) % 4 if r else None)
    for j in range(1, 4):
        n[j * 90] += 1; good = ks[j] is not None and ks[0] is not None and (ks[j] + j) % 4 == ks[0] % 4; ok[j * 90] += good
        if not good: bad.append((i, j * 90, ks, W.ROWS[i]["doc"][:14], len(res[i])))
print("向きを変えて元に戻せた割合:", {k: f"{ok[k]}/{n[k]}" for k in sorted(n)}); print("戻せなかった例:", bad[:30])
