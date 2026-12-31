"""Pure-NumPy classifiers (L2 Logistic Regression, Depth-3 GBDT) and exact Clopper-Pearson CIs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _betainc_cf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz's method)."""
    MAXIT = 200
    EPS = 1e-13
    FPMIN = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betainc_cf(a, b, x) / a
    return 1.0 - bt * _betainc_cf(b, a, 1.0 - x) / b


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    if k <= 0:
        lo = 0.0
    else:
        lo_a, hi_a = 0.0, k / n
        target = alpha / 2.0
        for _ in range(60):
            mid = 0.5 * (lo_a + hi_a)
            # P(X >= k) = I_p(k, n - k + 1)
            if betainc(k, n - k + 1, mid) < target:
                lo_a = mid
            else:
                hi_a = mid
        lo = 0.5 * (lo_a + hi_a)
    if k >= n:
        hi = 1.0
    else:
        lo_b, hi_b = k / n, 1.0
        target = alpha / 2.0
        for _ in range(60):
            mid = 0.5 * (lo_b + hi_b)
            # P(X <= k) = 1 - I_p(k + 1, n - k)
            if 1.0 - betainc(k + 1, n - k, mid) > target:
                lo_b = mid
            else:
                hi_b = mid
        hi = 0.5 * (lo_b + hi_b)
    return (lo, hi)


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) upper confidence bound for binomial proportion k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 1.0 - betainc(k + 1, n - k, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticModel:
    """Standardized L2-regularized logistic regression solved with Newton-IRLS."""

    def __init__(self, reg: float = 1.5, max_iter: int = 30):
        self.reg = float(reg)
        self.max_iter = max_iter
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticModel:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-4)
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        Za = np.hstack([Z, np.ones((n, 1), dtype=np.float64)])
        theta = np.zeros(d + 1, dtype=np.float64)
        R = np.eye(d + 1, dtype=np.float64) * self.reg
        R[d, d] = 1e-4
        for _ in range(self.max_iter):
            p = _sigmoid(Za @ theta)
            g = Za.T @ (p - y) + R @ theta
            w = np.maximum(p * (1.0 - p), 1e-6)
            H = (Za.T * w) @ Za + R
            step = np.linalg.solve(H, g)
            theta -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        self.w = theta[:d]
        self.b = float(theta[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return _sigmoid(Z @ self.w + self.b)


@dataclass
class _Node:
    leaf_val: float | None = None
    feat: int = -1
    thr: float = 0.0
    left: _Node | None = None
    right: _Node | None = None


class BinaryGBDT:
    """Compact depth-3 logistic GBDT in pure NumPy (exact second-order gain splitting)."""

    def __init__(self, n_trees: int = 60, max_depth: int = 3, lr: float = 0.1, l2: float = 2.0, min_leaf: int = 12):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.l2 = l2
        self.min_leaf = min_leaf
        self.init_logit = 0.0
        self.trees: list[_Node] = []

    def _build(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int) -> _Node:
        G = float(g[idx].sum())
        H = float(h[idx].sum())
        val = -G / (H + self.l2)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return _Node(leaf_val=val)
        base_score = (G * G) / (H + self.l2)
        best_gain = 1e-6
        best_f = -1
        best_thr = 0.0
        best_left = None
        best_right = None
        n_feat = X.shape[1]
        for f in range(n_feat):
            vals = X[idx, f]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 16:
                cands = np.unique(np.quantile(vals, np.linspace(0.08, 0.92, 15)))
            else:
                cands = 0.5 * (uniq[:-1] + uniq[1:])
            for thr in cands:
                ml = vals <= thr
                nl = int(ml.sum())
                if nl < self.min_leaf or (len(idx) - nl) < self.min_leaf:
                    continue
                gl = float(g[idx[ml]].sum())
                hl = float(h[idx[ml]].sum())
                gr = G - gl
                hr = H - hl
                gain = (gl * gl) / (hl + self.l2) + (gr * gr) / (hr + self.l2) - base_score
                if gain > best_gain:
                    best_gain = gain
                    best_f = f
                    best_thr = float(thr)
                    best_left = idx[ml]
                    best_right = idx[~ml]
        if best_f < 0:
            return _Node(leaf_val=val)
        return _Node(
            feat=best_f,
            thr=best_thr,
            left=self._build(X, g, h, best_left, depth + 1),
            right=self._build(X, g, h, best_right, depth + 1),
        )

    def _pred_node(self, node: _Node, X: np.ndarray, out: np.ndarray, mask: np.ndarray) -> None:
        if node.leaf_val is not None:
            out[mask] += self.lr * node.leaf_val
            return
        go_l = mask & (X[:, node.feat] <= node.thr)
        go_r = mask & ~go_l
        if go_l.any():
            self._pred_node(node.left, X, out, go_l)
        if go_r.any():
            self._pred_node(node.right, X, out, go_r)

    def fit(self, X: np.ndarray, y: np.ndarray) -> BinaryGBDT:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        p0 = float(np.clip(y.mean(), 1e-3, 1.0 - 1e-3))
        self.init_logit = math.log(p0 / (1.0 - p0))
        F = np.full(len(y), self.init_logit, dtype=np.float64)
        self.trees = []
        all_idx = np.arange(len(y), dtype=np.int32)
        all_mask = np.ones(len(y), dtype=bool)
        for _ in range(self.n_trees):
            p = _sigmoid(F)
            g = p - y
            h = np.maximum(p * (1.0 - p), 1e-4)
            node = self._build(X, g, h, all_idx, 0)
            self.trees.append(node)
            self._pred_node(node, X, F, all_mask)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        F = np.full(len(X), self.init_logit, dtype=np.float64)
        all_mask = np.ones(len(X), dtype=bool)
        for node in self.trees:
            self._pred_node(node, X, F, all_mask)
        return _sigmoid(F)
