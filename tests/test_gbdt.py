import numpy as np
import pytest

from gbdt import (GradientBoostingClassifier, GradientBoostingRegressor,
                  RegressionTree)


def test_single_split_recovers_a_step():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(400, 3))
    y = np.where(X[:, 1] < 0.4, 1.0, 5.0) + rng.normal(0, 0.05, 400)
    tree = RegressionTree(max_depth=1, min_samples_leaf=20).fit(X, y)
    assert abs(tree.root.threshold - 0.4) < 0.05
    assert tree.root.feature == 1


def test_leaf_value_is_the_weighted_mean():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    y = rng.normal(size=100)
    w = rng.uniform(0.5, 2.0, size=100)
    tree = RegressionTree(max_depth=0).fit(X, y, w=w)  # depth 0: a bare leaf
    expected = w @ y / w.sum()
    assert tree.predict(X)[0] == pytest.approx(expected)


def test_min_samples_leaf_respected():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 2))
    y = X[:, 0] * rng.normal(size=200)
    tree = RegressionTree(max_depth=4, min_samples_leaf=25).fit(X, y)
    # walk the tree: no leaf may hold fewer than 25 samples
    def walk(node, idx):
        if node.feature < 0:
            assert len(idx) >= 25
            return
        left = idx[X[idx, node.feature] <= node.threshold]
        walk(node.left, left)
        walk(node.right, idx[X[idx, node.feature] > node.threshold])
    walk(tree.root, np.arange(200))


def test_boosting_train_loss_decreases():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.2, 300)
    model = GradientBoostingRegressor(n_rounds=50, learning_rate=0.3).fit(X, y)
    losses = model.train_loss
    assert losses[-1] < losses[0]
    assert all(b <= a + 1e-9 for a, b in zip(losses, losses[1:]))


def test_regressor_beats_the_mean_baseline():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 6))
    y = (np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.4 * X[:, 3] * X[:, 4]
         + rng.normal(0, 0.3, 600))
    Xtr, Xte, ytr, yte = X[:400], X[400:], y[:400], y[400:]
    base = np.sqrt(np.mean((yte - ytr.mean()) ** 2))
    model = GradientBoostingRegressor(n_rounds=200, learning_rate=0.1).fit(Xtr, ytr)
    rmse = np.sqrt(np.mean((model.predict(Xte) - yte) ** 2))
    assert rmse < 0.8 * base


def test_classifier_beats_majority_on_moons():
    rng = np.random.default_rng(5)
    n = 500
    t = rng.uniform(0, np.pi, n // 2)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([upper, lower]) + rng.normal(0, 0.15, (n, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    perm = rng.permutation(n)
    X, y = X[perm], y[perm]
    Xtr, Xte, ytr, yte = X[:350], X[350:], y[:350], y[350:]
    model = GradientBoostingClassifier(n_rounds=100, learning_rate=0.2).fit(Xtr, ytr)
    acc = np.mean(model.predict(Xte) == yte)
    assert acc > 0.9


def test_classifier_one_round_matches_newton_leaf():
    # hand-worked: with a depth-0 tree the round-one update is the pooled
    # Newton step, -sum(g) / (sum(h) + lambda) is not used here because the
    # leaf carries no regulariser, so it is plain -sum(g)/sum(h)
    rng = np.random.default_rng(6)
    X = rng.normal(size=(80, 2))
    y = (rng.random(80) < 0.3).astype(float)
    model = GradientBoostingClassifier(n_rounds=1, learning_rate=1.0,
                                       max_depth=0).fit(X, y)
    p = y.mean()
    f0 = np.log(p / (1 - p))
    pp = np.full(80, p)
    g = pp - y
    h = pp * (1 - pp)
    expected_f = f0 - g.sum() / h.sum()
    assert model.decision_function(X)[0] == pytest.approx(expected_f, abs=1e-8)


def test_predictions_are_deterministic():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(150, 3))
    y = X[:, 0] + rng.normal(0, 0.1, 150)
    m1 = GradientBoostingRegressor(n_rounds=20).fit(X, y)
    m2 = GradientBoostingRegressor(n_rounds=20).fit(X, y)
    assert np.array_equal(m1.predict(X), m2.predict(X))
