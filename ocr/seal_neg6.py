"""見極め用の確かめるモデル(s3e)の学習用に、「印影ではないのに探すモデルが拾ったもの」を集め直す。切り抜きは 160×160。
  (a) 印影がほぼ無い種類の未ラベル実物ページ(レシート u_cord、英文契約 u_cuad、英文の各種文書 u_dln・u_rvl): 拾った候補を全部使う
  (b) 日本語などそのほかの未ラベル実物ページ(u_invjp、u_jdoc、u_ir、u_pol、u_tern、u_kat、u_nwpo、u_ptinv): 本物の印影が混じるので、今の確かめるモデル s3d が 0.3 未満と出した候補だけ使う
  どれも検証データとは別のページ。 usage: python seal_neg6.py OUT.npy"""
import glob, sys
import pin
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
P = [SealPipe("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", keep=0, long_side=L) for L in (1100, 1320)]; chk = SealChecker("models/s3d/s3.onnx"); out = []; R = "../data"
import os; EXCL = set(filter(None, os.environ.get("EXCLUDE_POOLS", "").split(",")))   # 学習から外す出どころ(例: EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc。利用条件が不明・継承つきのものを外して作り直すとき。docs/release_checklist.md)
for name, n, safe in [x for x in (("u_cord", 600, True), ("u_cuad", 295, True), ("u_dln", 900, True), ("u_rvl", 500, True), ("u_invjp", 200, False), ("u_jdoc", 570, False), ("u_ir", 400, False), ("u_pol", 250, False), ("u_tern", 400, False), ("u_kat", 120, False), ("u_nwpo", 60, False), ("u_ptinv", 120, False)) if x[0] not in EXCL]:
    k0 = len(out); drop = 0
    for f in sorted(glob.glob(f"{R}/{name}/*.jpg"))[:n]:
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if im is None: continue
        for p in P:
            for o in chk(p(im)):
                if not safe and o["p_seal"] >= 0.3: drop += 1; continue
                out.append(cv2.cvtColor(cv2.resize(o["crop"], (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    print(name, "候補", len(out) - k0, "印影かもしれないので外した", drop, flush=True)
a = np.stack(out); a = a[np.random.default_rng(0).permutation(len(a))]; np.save(sys.argv[1], a); print("NEGDONE", a.shape)
