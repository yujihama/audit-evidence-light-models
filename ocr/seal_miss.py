"""印影つき実ページ(dev 半分だけ)で、見つけた数が正解より少ないページを並べて見る。 usage: python seal_miss.py S1.onnx S2.onnx OUT.jpg [TH]"""
import hashlib, json, pickle, sys
import numpy as np, cv2
from seal_pipe import SealPipe
pipe = SealPipe(sys.argv[1], sys.argv[2], th=float(sys.argv[4]) if len(sys.argv) > 4 else 0.5, keep=0); D = "../data/hi"; L = json.load(open(f"{D}/r_stamp_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_stamp_test/jpgcache_{len(names)}.pkl", "rb")); tiles = []
print({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 300 else str(v)[:300]) for k, v in L[names[0]].items()})
for n, b in zip(names, js):
    if int(hashlib.md5(n.encode()).hexdigest(), 16) % 2: continue
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); r = pipe(im); t = L[n]["_meta"].get("n_stamps")
    if len(r) >= t: continue
    for o in r: x0, y0, x1, y1 = o["box"]; cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0), 6)
    s = 420 / im.shape[0]; im = cv2.resize(im, (int(im.shape[1] * s), 420), interpolation=cv2.INTER_AREA); cv2.putText(im, f"{len(r)}/{t}", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2); tiles.append(im); print(n, len(r), t, [round(o["score"], 2) for o in r])
rows = []
for i in range(0, len(tiles), 5):
    row = tiles[i:i + 5]; rows.append(np.concatenate([np.pad(x, ((0, 0), (0, 4), (0, 0)), constant_values=128) for x in row], 1))
w = max(r.shape[1] for r in rows); cv2.imwrite(sys.argv[3], np.concatenate([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0)), constant_values=128) for r in rows])); print("pages with misses", len(tiles))
