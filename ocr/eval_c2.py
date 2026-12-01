"""新しい行の確認モデル(c2)を検証データ C(開発用の半分)で確かめる。 usage: python eval_c2.py LINE.onnx DET.onnx CHECK.onnx
  (1) 向きの混在: ページの下半分だけを 180 度回した画像を作り、行ごとの向き直しあり / なしで読めた語を比べる
  (2) 手書き: 正解表で「手書き」と書かれた書類のページと、それ以外のページで、「手書き」と判定した行の割合
  (3) 文字の種類: 正解の語にかな・漢字を含む行 / 含まない行を、日本語 / 英数字と判定できた割合。「その他の言語」と誤った割合"""
import collections, sys
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
line, det, chk = sys.argv[1:4]; A = OcrPlus(line, det, chk, recover=False, drop=1.1); B = OcrPlus(line, det, chk, recover=False, drop=1.1, flip=1.1); mix = collections.Counter(); hand = collections.Counter(); sc = collections.Counter(); pages = [i for i in sorted(W.WORDS) if W.is_wdev(i)]; ja = lambda t: any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in t)
for n, i in enumerate(pages):
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); h, w = g.shape; info = {}; r = A(g, info); ws = [x for x in W.WORDS[i]["words"] if W.norm(x[4])]; isH = "手書" in W.ROWS[i]["doc"]; hand[("手書きの書類" if isH else "それ以外", "行")] += len(r); hand[("手書きの書類" if isH else "それ以外", "手書きと判定")] += sum(o["kind"] == "手書き" for o in r)
    if r and ws:
        L = np.array([[min(p[0] for p in o["box"]), min(p[1] for p in o["box"]), max(p[0] for p in o["box"]), max(p[1] for p in o["box"])] for o in r]); has = [[] for _ in r]
        for x0, y0, x1, y1, t, _ in ws:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
            if len(k) == 1: has[k[0]].append(t)
        for o, ts in zip(r, has):
            if ts: tr = "日本語" if any(ja(t) for t in ts) else "英数字"; sc[(tr, o["script"])] += 1
    if n % 3 == 0 and h > 400:   # 向きの混在の試験(3 ページに 1 枚)
        top = h // 2; g2 = g.copy(); g2[top:] = g[top:][::-1, ::-1]; ws2 = []
        for x0, y0, x1, y1, t, l in ws:
            if y1 <= top: ws2.append([x0, y0, x1, y1, t, l])
            elif y0 >= top: ws2.append([w - 1 - x1, top + (h - 1 - y1), w - 1 - x0, top + (h - 1 - y0), t, l])
        for name, P in (("行ごとの向き直しあり", A), ("なし", B)):
            s = W.score_page(ws2, P(g2, {})); mix[(name, "語")] += len(s); mix[(name, "読めた")] += sum(x[1] for x in s)
        s = W.score_page(ws, r); mix[("元の画像", "語")] += len(s); mix[("元の画像", "読めた")] += sum(x[1] for x in s)
print("(1) 下半分だけ逆さまにしたページ:", {k: f"{mix[(k, '読めた')]}/{mix[(k, '語')]} = {mix[(k, '読めた')] / max(mix[(k, '語')], 1):.4f}" for k in ("元の画像", "行ごとの向き直しあり", "なし")})
print("(2) 手書きと判定した行:", {k: f"{hand[(k, '手書きと判定')]}/{hand[(k, '行')]} = {hand[(k, '手書きと判定')] / max(hand[(k, '行')], 1):.3f}" for k in ("手書きの書類", "それ以外")})
print("(3) 文字の種類(正解 → 判定):", {f"{a}→{b}": n for (a, b), n in sorted(sc.items())})
