"""OCR の採点用の正解を作る(学習には使わない): 対照版 D の文字層(正しい文字と位置)を、同じページの C の画像に位置合わせする。
  位置合わせ = 「D の行の文字」と「C を PP-OCRv5 で読んだ行の文字」がページ内で1回ずつだけ現れて一致する組を目印にして、射影変換を RANSAC で求める。
  目印が少ない・ずれが大きいページは正解から外す(外した数は表示する)。
usage: python make_gt.py   → c_gt.json = {ページ番号: {"wh", "words": [[x0, y0, x1, y1, 文字, 行番号]], "fit": {...}}}(座標は cpages/NNNN.jpg の画素)"""
import collections, glob, json
import numpy as np, cv2
import wordeval as W
from rapidfuzz import fuzz, process
D = {int(k): v for k, v in json.load(open("d_words.json", encoding="utf-8")).items()}; boxes = {}
for f in glob.glob("c_box.*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
out = {}; drop = collections.Counter(); res = []
for i, d in sorted(D.items()):
    if not d["words"]: drop["D に文字層なし"] += 1; continue
    # 目印の候補: D の語と行(行 = 同じ行番号の語をつないだもの)
    cand = collections.defaultdict(list); lines = collections.defaultdict(list)
    for w in d["words"]: cand[W.norm(w[4])].append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)); lines[w[5]].append(w)
    for ws in lines.values():
        if len(ws) > 1: cand[W.norm("".join(w[4] for w in ws))].append(((min(w[0] for w in ws) + max(w[2] for w in ws)) / 2, (min(w[1] for w in ws) + max(w[3] for w in ws)) / 2))
    pp = collections.defaultdict(list)
    for q, t in zip(boxes[i]["boxes"], boxes[i]["txts"]): q = np.array(q); pp[W.norm(t)].append((q[:, 0].mean(), q[:, 1].mean()))
    src = []; dst = []
    for t, ps in cand.items():
        if len(t) >= 2 and len(ps) == 1 and len(pp.get(t, ())) == 1: src.append(ps[0]); dst.append(pp[t][0])
    if len(src) < 12:   # 読みにくいページ: 完全に一致する行が少ないので、「いちばん似ている相手どうし」(似ている度合い 0.6 以上)も目印にする。外れは RANSAC が落とす
        gk = [t for t, ps in cand.items() if len(t) >= 4 and len(ps) == 1]; pk = [t for t, ps in pp.items() if len(t) >= 4 and len(ps) == 1]
        if gk and pk:
            S = process.cdist(gk, pk, scorer=fuzz.ratio); bj = S.argmax(1); bi = S.argmax(0)
            for a_, j in enumerate(bj):
                if bi[j] == a_ and 60 <= S[a_, j] < 100: src.append(cand[gk[a_]][0]); dst.append(pp[pk[j]][0])
    if len(src) < 6: drop["目印が 6 個未満"] += 1; continue
    src = np.array(src, np.float32); dst = np.array(dst, np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0) if len(src) >= 12 else (None, None)
    if H is None:
        A, mask = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=8.0)
        if A is None: drop["変換が求まらない"] += 1; continue
        H = np.vstack([A, [0, 0, 1]])
    inl = mask.ravel().astype(bool); pr = cv2.perspectiveTransform(src[None], H)[0]; err = np.linalg.norm(pr - dst, axis=1)[inl]
    if inl.sum() < 6 or inl.mean() < 0.5: drop["目印の一致が少ない"] += 1; continue
    P = np.array([[[w[0], w[1]], [w[2], w[1]], [w[2], w[3]], [w[0], w[3]]] for w in d["words"]], np.float32).reshape(1, -1, 2); Q = cv2.perspectiveTransform(P, H)[0].reshape(-1, 4, 2)
    out[i] = {"wh": boxes[i]["wh"], "words": [[round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1), round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1), w[4], w[5]] for q, w in zip(Q, d["words"])], "fit": {"目印": int(len(src)), "一致": int(inl.sum()), "ずれの中央値": round(float(np.median(err)), 2), "倍率": round(float(np.sqrt(abs(np.linalg.det(H[:2, :2])))), 3), "回転": round(float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))), 1)}}
    res.append(out[i]["fit"])
json.dump(out, open("c_gt.json", "w", encoding="utf-8"), ensure_ascii=False)
print("正解にできたページ", len(out), "/ D に対応があるページ", len(D), "外した理由", dict(drop), "語", sum(len(v["words"]) for v in out.values()))
print("ずれの中央値(画素)の分布", np.percentile([r["ずれの中央値"] for r in res], [10, 50, 90, 99]).round(2).tolist(), "回転の内訳", collections.Counter(int(round(r["回転"] / 90)) * 90 for r in res), "倍率", np.percentile([r["倍率"] for r in res], [1, 50, 99]).round(3).tolist())
print("ファイル数", len({W.FKEY(i) for i in out}), "wdev ページ", sum(W.is_wdev(i) for i in out), "領域ごと", collections.Counter(W.ROWS[i]["set"] for i in out))
