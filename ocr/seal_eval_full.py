"""押印の検出を、本体と同じ通し方(OCR の向きの判定 → ページを正しい向きに → 押印を探す)で実測する。検証データ C の全ページ(カラーの正解 + 白黒の正解)。
  ページをそのまま / 180 度 / 右に 90 度 / 左に 90 度 に回した 4 通りで、(A) 向きを直さずに探す (B) 向きを直してから探す を比べる。向きの判定が当たった割合も出す。
  IMG_DIR を渡すと、cpages の代わりにそのフォルダの同じ番号の画像(見た目を変えたページ)を使う。そのフォルダにあるページだけで採点する。
usage: python seal_eval_full.py OUT.json [IMG_DIR [SUFFIX]]   環境変数 ROTS(既定 "0,2,3,1")"""
import collections, glob, json, os, sys
import pin
import numpy as np, cv2
from checks import OcrPlus, SealPlus
GT = {}
for f in ("sealgt/gt.json", "sealgt/gt_gray.json"):
    for k, v in json.load(open(f, encoding="utf-8")).items(): GT[int(k)] = {**v, "kind": "カラー" if f.endswith("gt.json") else "白黒"}
if os.environ.get("EXCL"):   # 見た目を変えたら押印でなくなったもの(目で見て決めた [ページ, 何番目])は「判断しない」に回す
    for i, j in sorted(json.load(open(os.environ["EXCL"])), key=lambda v: -v[1]): GT[i]["ignore"] = GT[i]["ignore"] + [GT[i]["seal"][j]]; GT[i]["seal"] = GT[i]["seal"][:j] + GT[i]["seal"][j + 1:]
C = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; img_dir = sys.argv[2] if len(sys.argv) > 2 else "cpages"; suf = sys.argv[3] if len(sys.argv) > 3 else ""
P = OcrPlus("models/g3f/line_fast.onnx", "models/d4/det.onnx", "models/c2/check.onnx", second="models/g1/line_fast.onnx", route=("models/v3/ver.onnx", "models/h1/line_fast.onnx"), read_threads=2, batch_par=True); S = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"])
NAME = {0: "そのまま", 2: "180 度", 3: "右に 90 度", 1: "左に 90 度"}; R = collections.defaultdict(collections.Counter)


def rotbox(b, k, W, H):
    for _ in range(k): b = [b[1], W - b[2], b[3], W - b[0]]; W, H = H, W   # 反時計回りに 90 度
    return b


def match(dets, boxes):
    used = set(); hit = set()
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0)
        for k, d in enumerate(dets):
            a, b, c, e = d["box"]
            if k not in used and a <= cx <= c and b <= cy <= e and max(c - a, e - b) <= 3 * s: used.add(k); hit.add(j); break
    return hit, used


def score(tag, dets, seal, ign, keys):
    for nm, th in (("確実", 0.5), ("候補以上", 0.2)):
        d = [o for o in dets if o["p_seal"] >= th]; hit, used = match(d, seal); rest = [o for k, o in enumerate(d) if k not in used]; _, u2 = match(rest, ign); fp = len(rest) - len(u2)
        for key in keys: c = R[key + (tag, nm)]; c["押印"] += len(seal); c["拾えた"] += len(hit); c["余分"] += fp; c["ページ"] += 1


n = 0
for i, g in sorted(GT.items()):
    f = f"{img_dir}/{i:04d}{suf}.jpg"
    if not os.path.exists(f): continue
    im0 = cv2.imread(f, cv2.IMREAD_COLOR); H, W = im0.shape[:2]; n += 1
    if im0.shape[:2] != cv2.imread(f"cpages/{i:04d}.jpg").shape[:2]: im0 = cv2.resize(im0, cv2.imread(f"cpages/{i:04d}.jpg").shape[1::-1], interpolation=cv2.INTER_CUBIC); H, W = im0.shape[:2]
    for k in [int(v) for v in os.environ.get("ROTS", "0,2,3,1").split(",")]:
        im = np.ascontiguousarray(np.rot90(im0, k)) if k else im0; seal = [rotbox(b, k, W, H) for b in g["seal"]]; ign = [rotbox(b, k, W, H) for b in g["ignore"]]; keys = [(NAME[k], "全部"), (NAME[k], g["kind"]), (NAME[k], "確認用" if not g["dev"] else "開発用")]
        score("向きを直さない", S(im), seal, ign, keys); info = {}; P(im, info, seal=S); score("向きを直す", info["seals"], seal, ign, keys)
        true = (k + {0: 0, 90: 3, 180: 2, 270: 1}.get(int(C[i].get("rot", 0)) % 360, 0)) % 4; got = ((1 if info["side"] else 0) + (2 if info["up"] else 0)); c = R[(NAME[k], "向き")]; c["ページ"] += 1; c["当たり"] += ((got + true) % 4 == 0)   # 直す回転と元の回転を足して 0 なら正しい向きになった
print(f"ページ {n}(正解のあるページ {len(GT)})、画像 {img_dir}{suf and ' ' + suf}")
for k in NAME.values():
    if (k, "向き") not in R: continue
    c = R[(k, "向き")]; print(f"== {k}: 向きの判定が当たったページ {c['当たり']}/{c['ページ']}({c['当たり'] / c['ページ']:.1%})")
    for part in ("全部", "カラー", "白黒", "確認用"):
        for tag in ("向きを直さない", "向きを直す"):
            a, b = R[(k, part, tag, "確実")], R[(k, part, tag, "候補以上")]
            if a["ページ"]: print(f"  {part} | {tag}: 確実 {a['拾えた']}/{a['押印']}({a['拾えた'] / max(a['押印'], 1):.1%})、余分 {a['余分'] / a['ページ']:.2f} 個/ページ | 候補以上 {b['拾えた']}/{b['押印']}({b['拾えた'] / max(b['押印'], 1):.1%})、余分 {b['余分'] / b['ページ']:.2f} 個/ページ")
json.dump({"|".join(k): dict(v) for k, v in R.items()}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
