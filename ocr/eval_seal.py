"""押印の切り出しを実データで確かめる(CPU)。 usage: python eval_seal.py S1.onnx S2.onnx   (ocr フォルダで実行)
  (1) 印影つきの実ページ 100 枚(公開データ。枚数の正解つき): 見つけた数と正解の数を比べる
  (2) 印影がほぼ無いはずの実ページ(レシート・フローチャート・フォーム): 誤って見つけた数
  (3) 検証データ C: 見つけたページ数を、分類器の「印影あり」の判定と比べる(正解ではない)。確認用の一覧画像を peek/ に書く"""
import collections, hashlib, json, pickle, sys
import numpy as np, cv2
from seal_pipe import SealPipe, sheet
pipe = SealPipe(sys.argv[1], sys.argv[2]); D = "../data/hi"; res = {}


def load(s):
    L = json.load(open(f"{D}/r_{s}_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_{s}_test/jpgcache_{len(names)}.pkl", "rb")); return names, L, js


names, L, js = load("stamp"); rows = []; shots = []
for n, b in zip(names, js):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); r = pipe(im); rows.append((n, L[n]["_meta"].get("n_stamps"), len(r), int(hashlib.md5(n.encode()).hexdigest(), 16) % 2 == 0))
    if len(shots) < 10 and r: shots.append(sheet(r[:4]))
for half, flag in (("dev", True), ("test", False)):
    q = [x for x in rows if x[3] == flag]; res[f"stamp_{half}"] = {"pages": len(q), "1つ以上見つけた": sum(x[2] > 0 for x in q), "数が正解と一致": sum(x[1] == x[2] for x in q), "正解の合計": sum(x[1] for x in q), "見つけた合計": sum(x[2] for x in q), "少ない / 多い": [sum(x[2] < x[1] for x in q), sum(x[2] > x[1] for x in q)]}
    print("印影つき実ページ", half, res[f"stamp_{half}"], flush=True)
w = max(s.shape[1] for s in shots) if shots else 128; cv2.imwrite("peek/seal_real.jpg", np.concatenate([np.pad(s, ((2, 2), (0, w - s.shape[1]), (0, 0)), constant_values=128) for s in shots]) if shots else np.zeros((8, 8, 3), np.uint8))
for s in ("cord", "sroie", "flow", "funsd"):
    names, L, js = load(s); k = [len(pipe(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))) for b in js[:150]]; res[f"neg_{s}"] = {"pages": len(k), "見つけたページ": sum(x > 0 for x in k), "見つけた合計": sum(k)}; print("印影がほぼ無いはずの実ページ", s, res[f"neg_{s}"], flush=True)
RC = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]; pipe.t = [0.0, 0.0]; found = []; shots = []; kinds = collections.Counter()
for i, r in enumerate(RC):
    o = pipe(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR)); found.append(len(o)); kinds[(bool(r["stamp"]), len(o) > 0)] += 1
    if o and i % 9 == 0 and len(shots) < 14: shots.append(sheet(o[:6]))
res["C"] = {"pages": len(RC), "見つけたページ": sum(x > 0 for x in found), "見つけた合計": sum(found), "分類器の印影あり × 見つけた": {f"{a}/{b}": v for (a, b), v in kinds.items()}, "ms/page 探す": round(1000 * pipe.t[0] / len(RC), 1), "ms/page きれいにする": round(1000 * pipe.t[1] / len(RC), 1)}
print("検証データ C", res["C"]); w = max(s.shape[1] for s in shots) if shots else 128; cv2.imwrite("peek/seal_c.jpg", np.concatenate([np.pad(s, ((2, 2), (0, w - s.shape[1]), (0, 0)), constant_values=128) for s in shots]) if shots else np.zeros((8, 8, 3), np.uint8))
json.dump(res, open("seal_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("SEALEVALDONE")
