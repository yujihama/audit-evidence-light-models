"""関連判定 r2(勾配ブースティング木)を、scikit-learn なしで動かす(numpy だけ)。手元 PC では scikit-learn が使えないため、Colab で木の中身を r2_trees.npz に書き出してある。
  predict(X): 特徴 [N, 46] → 関連の確率 [N]。 単体で実行すると、scikit-learn の出力(書き出し時に保存した 2000 件)と一致するかを確かめる。"""
import os
import numpy as np
T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_trees.npz"))
VAL, FEAT, THR, LEFT, RIGHT, LEAF, ML, OFF, BASE = T["value"], T["feat"], T["thr"], T["left"], T["right"], T["leaf"], T["miss_left"], T["off"], float(T["base"])


def predict(X):
    X = np.asarray(X, np.float64); n = len(X); raw = np.full(n, BASE); rows = np.arange(n)
    for t in range(len(OFF) - 1):
        o = OFF[t]; node = np.zeros(n, np.int64); act = np.ones(n, bool)
        while act.any():
            k = o + node[act]; lf = LEAF[k]; x = X[rows[act], FEAT[k]]; go_left = np.where(np.isnan(x), ML[k], x <= THR[k]); nxt = np.where(lf, node[act], np.where(go_left, LEFT[k], RIGHT[k])); node[act] = nxt; a2 = act.copy(); a2[act] = ~lf; act = a2
        raw += VAL[o + node]
    return 1.0 / (1.0 + np.exp(-raw))


if __name__ == "__main__":
    p = predict(T["X"]); print("scikit-learn の出力との差の最大", float(np.abs(p - T["p"]).max()))
