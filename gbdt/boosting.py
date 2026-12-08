"""Gradient boosting on regression trees, Friedman's scheme.

Regression: each round fits a tree to the residuals of the current model and
adds it with a learning rate. Classification: logistic loss, with the leaf
values as Newton steps, sum(g) / (sum(h) + lambda), where g is the gradient
p - y and h the second derivative p(1-p).
"""
import numpy as np

from .tree import RegressionTree


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class GradientBoostingRegressor:
    def __init__(self, n_rounds=300, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=10, subsample=1.0):
        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample

    def fit(self, X, y, rng=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = rng if rng is not None else np.random.default_rng(0)
        self.f0 = y.mean()
        F = np.full(len(y), self.f0)
        self.trees = []
        self.train_loss = []
        for t in range(self.n_rounds):
            if self.subsample < 1.0:
                idx = rng.choice(len(y), size=int(self.subsample * len(y)),
                                 replace=False)
            else:
                idx = np.arange(len(y))
            tree = RegressionTree(self.max_depth, self.min_samples_leaf)
            tree.fit(X[idx], y[idx] - F[idx])
            F += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
            self.train_loss.append(float(np.mean((y - F) ** 2)))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.f0)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict(self, X):
        return self.decision_function(X)


class GradientBoostingClassifier:
    def __init__(self, n_rounds=300, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=10, reg_lambda=1.0, subsample=1.0):
        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.reg_lambda = reg_lambda
        self.subsample = subsample

    def fit(self, X, y, rng=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = rng if rng is not None else np.random.default_rng(0)
        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.f0 = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.f0)
        self.trees = []
        self.train_loss = []
        for t in range(self.n_rounds):
            if self.subsample < 1.0:
                idx = rng.choice(len(y), size=int(self.subsample * len(y)),
                                 replace=False)
            else:
                idx = np.arange(len(y))
            p = _sigmoid(F[idx])
            g = p - y[idx]          # gradient of the log loss
            h = p * (1 - p)         # second derivative
            z = np.where(h > 1e-12, g / h, 0.0)
            tree = RegressionTree(self.max_depth, self.min_samples_leaf)
            tree.fit(X[idx], z, w=h)
            F -= self.learning_rate * tree.predict(X)
            self.trees.append(tree)
            self.train_loss.append(float(np.mean(np.logaddexp(0, F) - y * F)))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.f0)
        for tree in self.trees:
            F -= self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
