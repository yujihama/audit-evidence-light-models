"""押印の候補ごとに、切り出しモデルの出力の「濃さ・くっきりさ」を集める(誤検出をふるい落とす条件を決めるため)。
usage: python seal_stats.py S1.onnx S2.onnx OUT.json   (ocr フォルダで実行)
  実ページは検証用のみ。条件は各データの前半(dev)で決め、後半(test)で確かめる。"""
import hashlib, json, os, pickle, sys
import numpy as np, cv2
from seal_pipe import SealPipe
pipe = SealPipe(sys.argv[1], sys.argv[2], th=float(os.environ.get("TH", 0.5)), keep=0); D = "../data/hi"; rows = []


def feats(o):
    a = (255 - o["clean"][:, :, 0].astype(np.float32)) / 255.0; strong = float((a > 0.7).mean()); mid = float(((a > 0.2) & (a <= 0.7)).mean()); ys, xs = np.where(a > 0.7)
    ext = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) / a.size if len(ys) else 0.0
    return {"s1": o["score"], "strong": round(strong, 4), "mid": round(mid, 4), "crisp": round(strong / max(strong + mid, 1e-6), 4), "ext": round(ext, 3), "side": o["box"][2] - o["box"][0]}


def load(s):
    L = json.load(open(f"{D}/r_{s}_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_{s}_test/jpgcache_{len(names)}.pkl", "rb")); return names, L, js


for s in ("stamp", "cord", "sroie", "flow", "funsd"):
    names, L, js = load(s)
    for n, b in list(zip(names, js))[:150]:
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); r = pipe(im); dev = int(hashlib.md5(n.encode()).hexdigest(), 16) % 2 == 0
        rows.append({"set": s, "name": n, "dev": dev, "true": L[n]["_meta"].get("n_stamps") if s == "stamp" else 0, "det": [feats(o) for o in r]})
    print(s, len(names), flush=True)
RC = json.load(open("../ctest/c_eval.json", encoding="utf-8"))["rows"]
for i, r in enumerate(RC):
    o = pipe(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR)); rows.append({"set": "C", "name": i, "dev": i % 2 == 0, "true": None, "flag": bool(r["stamp"]), "det": [feats(x) for x in o]})
json.dump(rows, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False); print("STATSDONE", len(rows))
