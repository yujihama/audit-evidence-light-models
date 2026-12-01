"""確かめるモデルが低い確率を付けた「本物の押印」と、高い確率を付けた「押印でないもの」を一覧画像にする(確認用の半分)。 usage: python seal_low_sheet.py S3.onnx OUT_PREFIX   環境変数 LONG(既定 1320)"""
import json, os, sys
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
pipe = SealPipe("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", keep=0, long_side=int(os.environ.get("LONG", 1320))); chk = SealChecker(sys.argv[1]); lo = []; hi = []
for name in ("gt", "gt_gray"):
    GT = {int(k): v for k, v in json.load(open(f"sealgt/{name}.json", encoding="utf-8")).items() if not v["dev"]}
    for i, g in sorted(GT.items()):
        d = chk(pipe(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR))); used = set()
        for x0, y0, x1, y1 in g["seal"] + g["ignore"]:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0); m = [k for k, o in enumerate(d) if k not in used and o["box"][0] <= cx <= o["box"][2] and o["box"][1] <= cy <= o["box"][3] and max(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) <= 3 * s]
            if m:
                k = max(m, key=lambda k: d[k]["p_seal"]); used.add(k)
                if [x0, y0, x1, y1] in g["seal"]: lo.append((d[k]["p_seal"], i, d[k]["crop"]))
        hi += [(o["p_seal"], i, o["crop"]) for k, o in enumerate(d) if k not in used]
for tag, L in (("low_seal", sorted(lo, key=lambda v: v[0])[:60]), ("high_nonseal", sorted(hi, key=lambda v: -v[0])[:40])):
    ts = []
    for p, i, c in L: t = np.full((150, 134, 3), 255, np.uint8); t[18:146, 3:131] = cv2.resize(c, (128, 128), interpolation=cv2.INTER_AREA); cv2.putText(t, f"p{i} {p:.2f}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1); ts.append(t)
    ts += [np.full((150, 134, 3), 255, np.uint8)] * (-len(ts) % 10); cv2.imwrite(f"{sys.argv[2]}_{tag}.jpg", np.concatenate([np.concatenate(ts[r:r + 10], 1) for r in range(0, len(ts), 10)]))
print("押印", len(lo), "うち 0.5 未満", sum(v[0] < 0.5 for v in lo), "| 押印でない候補", len(hi), "うち 0.5 以上", sum(v[0] >= 0.5 for v in hi))
