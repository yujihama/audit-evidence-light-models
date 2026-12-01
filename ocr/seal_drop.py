"""印影つき実ページ(dev 半分だけ)で、ふるいが落とした候補(印影だけにした結果がほぼ空)を並べて見る。 usage: python seal_drop.py S1.onnx S2.onnx OUT.jpg [TH=0.2]"""
import hashlib, json, pickle, sys
import numpy as np, cv2
from seal_pipe import SealPipe, sheet
pipe = SealPipe(sys.argv[1], sys.argv[2], th=float(sys.argv[4]) if len(sys.argv) > 4 else 0.2, keep=0); D = "../data/hi"; L = json.load(open(f"{D}/r_stamp_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_stamp_test/jpgcache_{len(names)}.pkl", "rb")); items = []
for n, b in zip(names, js):
    if int(hashlib.md5(n.encode()).hexdigest(), 16) % 2: continue
    items += [o for o in pipe(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)) if o["level"] == 0]
print("落とした候補", len(items)); items.sort(key=lambda o: -(o["box"][2] - o["box"][0])); items = items[:60]; rows = [sheet(items[i:i + 12]) for i in range(0, len(items), 12)]; w = max(r.shape[1] for r in rows)
cv2.imwrite(sys.argv[3], np.concatenate([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0)), constant_values=128) for r in rows]))
