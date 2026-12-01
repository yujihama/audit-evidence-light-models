"""段階ごとの誤検知・検知漏れの現状を数える(検証データ C、正解のあるページ)。 usage: python scorecard.py LINE.onnx DET.onnx OUT.json
  (1) 向き: 正解(対照版 D との位置合わせで分かる回転)と、パイプラインの判定(横倒し・上下逆)の対応
  (2) 文字の誤検知の候補: 出力した行のうち、正解の語と重ならない行(印影の字・FAX の印字など D に無い本物の字も含む)。自信の値ごとに数える
  (3) 文字の検知漏れ: 重なる行が無い正解の語を、種類ごと(記号だけ・1 字・2 字以上)に数える
  (4) 読み誤り: 行は重なるが読めていない語を、行の自信ごとに数える"""
import collections, json, sys
import pin
import numpy as np, cv2
import wordeval as W
from ocr_pipe import read_page, LineReader, LineDet
rd = LineReader(sys.argv[1]); D = LineDet(sys.argv[2]); ori = collections.Counter(); spur = []; miss = collections.Counter(); tot = collections.Counter(); bad_conf = []; ok_conf = []; out = {}
for i in sorted(W.WORDS):
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); info = {}; res = read_page(g, D(g), rd, None, info); th = int(round(W.WORDS[i]["fit"]["回転"] / 90)) % 4 * 90; ori[(th, info.get("side", False), info.get("up", False))] += 1
    ws = [w for w in W.WORDS[i]["words"] if W.norm(w[4])]; sc = W.score_page(W.WORDS[i]["words"], res); part = "wdev" if W.is_wdev(i) else "wtest"
    if res:
        L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in res]); G = np.array([w[:4] for w in ws], np.float32).reshape(-1, 4)
        iw = np.clip(np.minimum(L[:, None, 2], G[None, :, 2]) - np.maximum(L[:, None, 0], G[None, :, 0]), 0, None); ih = np.clip(np.minimum(L[:, None, 3], G[None, :, 3]) - np.maximum(L[:, None, 1], G[None, :, 1]), 0, None); inter = iw * ih
        cov = (inter.sum(1) / np.maximum((L[:, 2] - L[:, 0]) * (L[:, 3] - L[:, 1]), 1e-6)) if len(G) else np.zeros(len(L))   # 行の面積のうち正解の語が占める割合
        for k, o in enumerate(res):
            if cov[k] < 0.05: spur.append((part, i, o["conf"], o["text"][:30], [float(v) for v in L[k]]))
    for w, s in zip(ws, sc):
        g_ = s[6]; kind = "記号だけ" if not any(c.isalnum() for c in g_) else "1 字" if len(g_) == 1 else "2 字以上"; tot[(part, kind)] += 1
        if not s[3]: miss[(part, kind)] += 1
    out[i] = {"res": res, "info": info}
print("== (1) 向き: (正解の回転, 横倒しと判定, 上下逆と判定) → ページ数"); [print("   ", k, v) for k, v in sorted(ori.items())]
for part in ("wdev", "wtest"):
    sp = [x for x in spur if x[0] == part]; n = sum(len(out[i]["res"]) for i in out if (W.is_wdev(i)) == (part == "wdev")); print(f"== {part} (2) 正解の語と重ならない行 {len(sp)} / 出力した行 {n} | 自信ごと:", {f"{a:.1f}-": sum(a <= x[2] < a + 0.2 for x in sp) for a in (0.0, 0.2, 0.4, 0.6, 0.8)})
    print(f"   (3) 検知漏れ:", {k: f"{miss[(part, k)]}/{tot[(part, k)]}" for k in ("記号だけ", "1 字", "2 字以上")})
json.dump({"spur": spur, "ori": {str(k): v for k, v in ori.items()}}, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False); pg = collections.Counter((x[1]) for x in spur if x[0] == "wdev"); print("重ならない行の多い開発用ページ:", [(i, n, W.ROWS[i]["doc"][:12]) for i, n in pg.most_common(10)])
print("例(開発用):", [(round(x[2], 2), x[3]) for x in spur if x[0] == "wdev"][::max(1, len([x for x in spur if x[0] == "wdev"]) // 40)][:40])
