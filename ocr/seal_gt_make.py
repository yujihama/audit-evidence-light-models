"""検証データ C のカラーのページについて、押印の位置の正解を作る。seal_gt_red.py が色で拾った赤いかたまりを一覧画像で目で見て、押印 / 判断しない / 押印でない に分けた結果をここに書いてある。
  押印 = 丸い認印、日付印、角印、受領印。 判断しない = 赤い大きな文字(控、速報、赤伝、作成中、(承認前)、通し番号の No. 005 など。文字スタンプとも印刷とも取れるので、拾っても拾わなくても数えない)。
  それ以外(赤い小さな注記など)は押印でない。 開発用 / 確認用 は、元のファイル名で半分に分ける。 検証専用(学習には使わない)。
usage: python seal_gt_make.py RED.json OUT.json [RED2.json]"""
import hashlib, json, sys
R = json.load(open(sys.argv[1])); C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]
IGN = {6, 7, 18, 19, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 71, 72, 86, 99, 100, 119, 121, 129, 130, 132, 165, 173, 174}
NOT = {20, 87, 118, 120, 131, 164, 175}
MERGE = [(114, 115), (186, 187)]   # 1 つの印影が 2 つに分かれて拾われたもの
drop = set()
for a, b in MERGE: A, B = R[a]["box"], R[b]["box"]; assert R[a]["page"] == R[b]["page"]; R[a]["box"] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]; drop.add(b)
pages = {}
# 2 回目(seal_gt_red2.py。薄い朱色や青の印影): 押印と判断したもの / 判断しないもの。残りは押印でない(青い見出しの文字など)
R2 = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else []
SEAL2 = {0, 8, 9, 10, 11, 14, 51, 53, 54, 55, 69, 79, 80, 81, 83, 84, 85, 91, 92, 103, 105, 112, 113, 117, 118, 123, 124, 125, 126, 137, 138, 139, 140, 141, 142, 143, 144, 145, 149, 150, 158, 159, 160, 161}
IGN2 = {1, 2, 27, 28, 29, 30, 31, 32, 52, 82, 104, 114, 147, 151, 154}
for k, o in enumerate(R2):
    if k in SEAL2 or k in IGN2: pages.setdefault(o["page"], {"seal": [], "ignore": []})["seal" if k in SEAL2 else "ignore"].append(o["box"])
for k, o in enumerate(R):
    if k in drop or k in NOT: continue
    pages.setdefault(o["page"], {"seal": [], "ignore": []})["ignore" if k in IGN else "seal"].append(o["box"])
out = {}
for i, r in enumerate(C):
    import cv2
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    if int((hsv[..., 1] > 25).sum()) < 150 and i not in pages: continue   # 白黒のページは対象外(色で正解を作れない)
    g = pages.get(i, {"seal": [], "ignore": []}); out[i] = {**g, "dev": int(hashlib.md5(r["file"].encode()).hexdigest(), 16) % 2 == 0, "file": r["file"]}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
for part in (True, False): q = [v for v in out.values() if v["dev"] == part]; print("開発用" if part else "確認用", "ページ", len(q), "押印のあるページ", sum(bool(v["seal"]) for v in q), "押印", sum(len(v["seal"]) for v in q), "判断しない", sum(len(v["ignore"]) for v in q))
