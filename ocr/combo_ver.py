"""「食い違った行を先に、その中と外は v3 の点数の順」という合わせ方を、検証データ C と読みにくくしたページの両方で測る。 usage: python combo_ver.py"""
import numpy as np
from train_ver import auc, catch


def show(tag, y, dis, cmin, p):
    S = [("食い違い+自信の最小", cmin - dis), ("v3", p), ("食い違い+v3", p - dis), ("v3 と自信の最小の小さい方", np.minimum(p, cmin)), ("食い違い+(v3 と自信の小さい方)", np.minimum(p, cmin) - dis)]
    print(tag, f"行 {len(y)}、誤り {np.mean(y == 0):.2%}")
    for nm, s in S: print(f"  {nm}: AUC {auc(y, s):.4f} | " + " | ".join(f"{r:.0%} → {catch(y, s, r)[0]:.1%}(残り {catch(y, s, r)[1]:.2%})" for r in (0.05, 0.1, 0.2, 0.3)))


for part in ("dev", "test"): A = np.load(f"ver_eval_{part}.npy"); show(f"検証データ C {part}:", (A[:, 0] > 0).astype(np.float32), A[:, 3] == 0, A[:, 2], A[:, 4])
G = np.load("models/v3/gen_test.npy"); show("読みにくくしたページ(採点用):", G[:, 0], G[:, 1] > 0, G[:, 2], G[:, 3])
