"""白黒でスキャンされたページ(検証データ C のうち色で正解を作れなかった 281 ページ)の、押印の位置の正解を作る。seal_gt_gray3.py の候補 817 個を一覧画像で目で見て分けた結果をここに書いてある。
  押印 = 1 個の印影がほぼ収まっている箱(丸い認印、日付印、角印、受領印・集荷印)。 判断しない = 同じ印影を大きく / 一部だけ写した箱、複数の印影をまとめた箱、社名と住所のゴム印、「訂正」の文字スタンプ。
  それ以外(罫線、字、紙の汚れ、黒塗り)は押印でない。 検証専用(学習には使わない)。 候補はモデルの出力から作ったので、モデルが 6 回とも見落とした押印は入っていない(seal_gt_gray3.py の説明)。
usage: python seal_gt_gray_make.py GT_COLOR.json CAND3.json OUT.json"""
import glob, hashlib, json, sys
R = json.load(open(sys.argv[2])); C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; done = set(int(k) for k in json.load(open(sys.argv[1], encoding="utf-8")))
SEAL = {14, 15, 23, 35, 44, 50, 54, 55, 58, 59, 60, 65, 66, 67, 103, 104, 109, 110, 114, 116, 129, 140, 141, 151, 166, 167, 173, 174, 180, 181, 182, 186, 187,
        200, 201, 202, 215, 216, 217, 249, 261, 262, 267, 269, 270, 272, 273, 281, 282, 288, 289, 290, 291, 294, 296,
        316, 317, 323, 324, 341, 342, 343, 357, 358, 359, 360, 369, 370, 371, 377, 379, 385, 386, 389, 390, 395, 397,
        402, 403, 406, 408, 415, 424, 427, 431, 440, 446, 448, 452, 457, 472, 474, 475, 476, 485, 486, 490, 491, 492, 493,
        517, 525, 526, 529, 531, 532, 548, 549, 553, 558, 559, 565, 566, 568, 570, 574, 575, 577, 595, 596, 597,
        600, 601, 602, 614, 615, 616, 618, 627, 632, 633, 642, 650, 651, 655, 673, 682, 683, 685, 687, 698,
        714, 715, 721, 726, 727, 728, 741, 747, 751, 753, 754, 779, 780, 787, 788}
IGN = {22, 26, 45, 46, 48, 63, 68, 101, 118, 183, 211, 219, 284, 285, 286, 312, 325, 336, 337, 375, 394, 404, 437, 438, 445, 450, 451, 459, 487, 489, 518, 540, 562, 563, 572, 581, 598,
       605, 623, 624, 639, 641, 648, 653, 674, 675, 705, 707, 736, 743, 748}
assert not SEAL & IGN; pages = {}
for k, o in enumerate(R):
    if k in SEAL or k in IGN: pages.setdefault(o["page"], {"seal": [], "ignore": []})["seal" if k in SEAL else "ignore"].append(o["box"])
ndup = 0
for g in pages.values():   # 同じ印影に箱が 2 つ付いていたら、大きい方を「判断しない」に回す
    S = sorted(g["seal"], key=lambda b: (b[2] - b[0]) * (b[3] - b[1])); keep = []
    for b in S:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if any(q[0] <= cx <= q[2] and q[1] <= cy <= q[3] for q in keep) or any(b[0] <= (q[0] + q[2]) / 2 <= b[2] and b[1] <= (q[1] + q[3]) / 2 <= b[3] for q in keep): g["ignore"].append(b); ndup += 1
        else: keep.append(b)
    g["seal"] = keep
out = {}
for f in sorted(glob.glob("cpages/*.jpg")):
    i = int(f[-8:-4])
    if i in done: continue
    g = pages.get(i, {"seal": [], "ignore": []}); out[i] = {**g, "dev": int(hashlib.md5(C[i]["file"].encode()).hexdigest(), 16) % 2 == 0, "file": C[i]["file"]}
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=0); print("重なりで外した箱", ndup)
for part in (True, False): q = [v for v in out.values() if v["dev"] == part]; print("開発用" if part else "確認用", "ページ", len(q), "押印のあるページ", sum(bool(v["seal"]) for v in q), "押印", sum(len(v["seal"]) for v in q), "判断しない", sum(len(v["ignore"]) for v in q))
