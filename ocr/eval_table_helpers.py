"""採点・確認用の小さな道具(画像を回したときの点の移り先、箱)"""
import numpy as np


def rot_pts(pts, k, W, H):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def bbox(q): q = np.array(q).reshape(-1, 2); return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
