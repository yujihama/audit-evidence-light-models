"""押印の真偽を見るモデルの学習用に、「印影ではないのに探すモデルが拾ったもの」を実物ページから集める。
  印影がほぼ無い種類の未ラベル実物ページ(レシート u_cord、英文契約 u_cuad、英文の各種文書 u_dln・u_rvl。検証データとは別のページ)で、探すモデル(S1)が拾った候補の切り抜きを保存する。
  まれに本物の印影・スタンプが混じる可能性がある(確かめていない)。 usage: python seal_neg.py S1.onnx S2.onnx OUT.npy"""
import glob, sys
import pin
import numpy as np, cv2
from seal_pipe import SealPipe
pipe = SealPipe(sys.argv[1], sys.argv[2], keep=0, long_side=1100); out = []; R = "../data"
for name, n in (("u_cord", 600), ("u_cuad", 295), ("u_dln", 900), ("u_rvl", 500)):
    k0 = len(out)
    for f in sorted(glob.glob(f"{R}/{name}/*.jpg"))[:n]:
        for o in pipe(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)): out.append(cv2.cvtColor(cv2.resize(o["crop"], (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    print(name, "候補", len(out) - k0, flush=True)
np.save(sys.argv[3], np.stack(out)); print("NEGDONE", len(out))
