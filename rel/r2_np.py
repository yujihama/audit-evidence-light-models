"""関連判定 r2(勾配ブースティング木)を、scikit-learn なしで動かす(numpy だけ)。手元 PC では scikit-learn が使えないため、学習時に木の中身を r2_trees.npz に書き出してある。
  predict(X): 特徴 [N, F] → 関連の確率 [N]。 単体で実行すると、書き出し時に保存した検証入力との一致を確かめる。"""
import os
import numpy as np


class TreeEnsemble:
    """全木を配列化し、深さごとに全木・全行まとめて走査する高速推論器。"""

    def __init__(self, path):
        T = np.load(path)
        self.T = T
        self.val = np.asarray(T["value"], np.float64)
        self.feat = np.asarray(T["feat"], np.int32)
        self.thr = np.asarray(T["thr"], np.float64)
        self.left = np.asarray(T["left"], np.int32)
        self.right = np.asarray(T["right"], np.int32)
        self.leaf = np.asarray(T["leaf"], bool)
        self.ml = np.asarray(T["miss_left"], bool)
        self.off = np.asarray(T["off"], np.int64)
        self.base = float(T["base"])
        self.n_trees = len(self.off) - 1
        self.roots = self.off[:-1].astype(np.int32)

        # 各ノードの左右の子をグローバル添字に変換。葉は自分自身にループさせる
        g_left = np.empty_like(self.left)
        g_right = np.empty_like(self.right)
        for t in range(self.n_trees):
            s, e = int(self.off[t]), int(self.off[t + 1])
            idx = np.arange(s, e, dtype=np.int32)
            lf = self.leaf[s:e]
            g_left[s:e] = np.where(lf, idx, s + self.left[s:e])
            g_right[s:e] = np.where(lf, idx, s + self.right[s:e])
        self.g_left = g_left
        self.g_right = g_right

    def predict(self, X):
        X = np.asarray(X, np.float64)
        n = len(X)
        if n == 0:
            return np.empty(0, np.float64)
        if self.n_trees == 0:
            return np.full(n, 1.0 / (1.0 + np.exp(-self.base)), np.float64)
        has_nan = bool(np.isnan(X).any())
        node = np.tile(self.roots, (n, 1))
        rows = np.arange(n, dtype=np.int32)[:, None]
        leaf = self.leaf
        feat = self.feat
        thr = self.thr
        ml = self.ml
        g_left = self.g_left
        g_right = self.g_right
        nt = self.n_trees

        while True:
            lf = leaf[node]
            if lf.all():
                break
            # 深い木で大部分が葉に達したら、残りの (行, 木) だけ疎に走査する
            if lf.mean() > 0.75:
                flat = node.ravel()
                act = np.flatnonzero(~leaf[flat])
                r_idx = (act // nt).astype(np.int32)
                while len(act):
                    nd = flat[act]
                    x = X[r_idx, feat[nd]]
                    go_left = (x <= thr[nd]) | (ml[nd] & np.isnan(x)) if has_nan else (x <= thr[nd])
                    nxt = np.where(go_left, g_left[nd], g_right[nd])
                    flat[act] = nxt
                    keep = ~leaf[nxt]
                    act = act[keep]
                    r_idx = r_idx[keep]
                break
            x = X[rows, feat[node]]
            go_left = (x <= thr[node]) | (ml[node] & np.isnan(x)) if has_nan else (x <= thr[node])
            node = np.where(go_left, g_left[node], g_right[node])

        raw = self.base + self.val[node].sum(axis=1)
        return 1.0 / (1.0 + np.exp(-raw))


_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_trees.npz")
_MODEL = TreeEnsemble(_DEFAULT_PATH)
T = _MODEL.T
VAL, FEAT, THR, LEFT, RIGHT, LEAF, ML, OFF, BASE = _MODEL.val, _MODEL.feat, _MODEL.thr, _MODEL.left, _MODEL.right, _MODEL.leaf, _MODEL.ml, _MODEL.off, _MODEL.base


def reload_model(path=None):
    global _MODEL, T, VAL, FEAT, THR, LEFT, RIGHT, LEAF, ML, OFF, BASE
    _MODEL = TreeEnsemble(path or _DEFAULT_PATH)
    T = _MODEL.T
    VAL, FEAT, THR, LEFT, RIGHT, LEAF, ML, OFF, BASE = _MODEL.val, _MODEL.feat, _MODEL.thr, _MODEL.left, _MODEL.right, _MODEL.leaf, _MODEL.ml, _MODEL.off, _MODEL.base
    return _MODEL


def predict(X):
    return _MODEL.predict(X)


if __name__ == "__main__":
    p = predict(T["X"])
    print("scikit-learn の出力との差の最大", float(np.abs(p - T["p"]).max()))
