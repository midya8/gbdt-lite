"""A CART regression tree with weighted leaves.

Split gain is the weighted SSE drop; the leaf value is the weighted mean of
its targets. Passing unit weights gives the plain regression tree; the
gradient booster passes second-derivative weights, which turns each leaf
into a Newton step.
"""
import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.value = 0.0


class RegressionTree:
    def __init__(self, max_depth=3, min_samples_leaf=10, min_improvement=1e-7):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_improvement = min_improvement
        self.root = None

    def fit(self, X, z, w=None):
        X = np.asarray(X, dtype=float)
        z = np.asarray(z, dtype=float)
        w = np.ones(len(z)) if w is None else np.asarray(w, dtype=float)
        self.root = self._grow(X, z, w, np.arange(len(z)), 0)
        return self

    def _grow(self, X, z, w, idx, depth):
        node = _Node()
        wz, wz2, sw = w[idx] @ z[idx], w[idx] @ (z[idx] ** 2), w[idx].sum()
        node.value = wz / sw
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        parent_sse = wz2 - wz * wz / sw
        best = None  # (gain, feature, threshold)
        for f in range(X.shape[1]):
            x = X[idx, f]
            order = np.argsort(x, kind="stable")
            xs, zs, ws = x[order], z[idx][order], w[idx][order]
            cw = np.cumsum(ws)
            cz = np.cumsum(ws * zs)
            cz2 = np.cumsum(ws * zs * zs)
            total_w = cw[-1]
            n = len(idx)
            # candidate cuts: after each position that keeps min_samples_leaf
            cut = np.arange(self.min_samples_leaf,
                            n - self.min_samples_leaf + 1)
            if len(cut) == 0:
                continue
            # skip cuts where the next sample shares the same feature value
            valid = xs[cut - 1] < xs[cut]
            if not valid.any():
                continue
            cut = cut[valid]
            lw, lz, lz2 = cw[cut - 1], cz[cut - 1], cz2[cut - 1]
            rw = total_w - lw
            rz = cz[-1] - lz
            rz2 = cz2[-1] - cz2[cut - 1]
            sse_l = lz2 - lz * lz / lw
            sse_r = rz2 - rz * rz / rw
            gain = parent_sse - (sse_l + sse_r)
            j = int(np.argmax(gain))
            if best is None or gain[j] > best[0]:
                thr = 0.5 * (xs[cut[j] - 1] + xs[cut[j]])
                best = (gain[j], f, thr)
        if best is None or best[0] <= self.min_improvement:
            return node
        gain, f, thr = best
        go_left = X[idx, f] <= thr
        node.feature = f
        node.threshold = thr
        node.left = self._grow(X, z, w, idx[go_left], depth + 1)
        node.right = self._grow(X, z, w, idx[~go_left], depth + 1)
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X))
        for i, row in enumerate(X):
            node = self.root
            while node.feature >= 0:
                node = node.left if row[node.feature] <= node.threshold else node.right
            out[i] = node.value
        return out
