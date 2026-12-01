"""振り分け v3 の採点を省く条件(2 人の読みが一致し、主の読み手のいちばん自信の低い字が x 以上)で、省ける行の割合と、本来 h1 に回っていた行のうち取りこぼす数を数える。
  検証データ C(等間隔の 61 ページ)と、読みにくくしたページ(採点用 200 枚)。 usage: python route_skip_check.py"""
import glob, os
import pin
import numpy as np, cv2
import checks
from checks import OcrPlus, _wn
P = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=4, second="models/g1_sp/line_body.onnx", route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), par=False)
R = P.route; s0 = R.score; ROWS = []


def sc(cs, raw, raw2, t1, t2):
    p = s0(cs, raw, raw2, t1, t2)
    for k in range(len(cs)): r = raw[k]; nb = r[0] > 0; ROWS.append((tag, float(r[1][nb].min()) if nb.any() else 0.0, _wn(t1[k]) == _wn(t2[k]), float(p[k])))
    return p


R.score = sc
for tag, files in (("検証データ C", sorted(glob.glob("cpages/*.jpg"))[::7]), ("読みにくくしたページ", [f for f in sorted(glob.glob("../imggen/editj/p*_*.jpg")) if int(os.path.basename(f)[1:5]) >= 300])):
    for f in files: P(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE))
A = np.array([(r[1], r[2], r[3]) for r in ROWS], np.float32); tags = np.array([r[0] for r in ROWS])
for tag in ("検証データ C", "読みにくくしたページ"):
    a = A[tags == tag]; routed = a[:, 2] < 0.5; print(f"== {tag}: 行 {len(a)}、h1 に回る行 {int(routed.sum())}")
    for x in (0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
        skip = (a[:, 1] > 0) & (a[:, 0] >= x); print(f"  x = {x}: 採点を省ける行 {skip.mean():.1%}、h1 に回るはずが回らなくなる行 {int((skip & routed).sum())}")
