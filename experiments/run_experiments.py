"""Runs the experiments and writes assets/results.json.

    python3 experiments/run_experiments.py            # everything
    python3 experiments/run_experiments.py 1 2        # a subset

1   regression RMSE against mean and single-tree baselines
2    the learning-rate sweep and the train/test loss curves
3    the depth sweep and the two-moons classification accuracy
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbdt import (GradientBoostingClassifier, GradientBoostingRegressor,
                  RegressionTree)

SEEDS = 20


def friedman(n, d, noise, rng):
    X = rng.uniform(0, 1, size=(n, d))
    y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1])
         + 20 * (X[:, 2] - 0.5) ** 2
         + 10 * X[:, 3]
         + 5 * X[:, 4])
    return X, y + rng.normal(0, noise, n)


def moons(n, rng, noise=0.15):
    t = rng.uniform(0, np.pi, n // 2)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([upper, lower]) + rng.normal(0, noise, (n, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    perm = rng.permutation(n)
    return X[perm], y[perm]


def exp1():
    d, noise = 10, 1.0
    base_rmse, tree_rmse, gbdt_rmse = [], [], []
    curves = None
    for s in range(SEEDS):
        rng = np.random.default_rng(1000 + s)
        X, y = friedman(1000, d, noise, rng)
        ntr = 700
        Xtr, Xte, ytr, yte = X[:ntr], X[ntr:], y[:ntr], y[ntr:]
        base_rmse.append(np.sqrt(np.mean((yte - ytr.mean()) ** 2)))
        t5 = RegressionTree(max_depth=5, min_samples_leaf=10).fit(Xtr, ytr)
        tree_rmse.append(np.sqrt(np.mean((t5.predict(Xte) - yte) ** 2)))
        model = GradientBoostingRegressor(n_rounds=300, learning_rate=0.1).fit(Xtr, ytr)
        gbdt_rmse.append(np.sqrt(np.mean((model.predict(Xte) - yte) ** 2)))
        if s == 0:
            # walk the fitted stages one at a time to get the test curve
            Ft = np.full(len(yte), model.f0)
            test_curve = []
            for tree in model.trees:
                Ft += 0.1 * tree.predict(Xte)
                test_curve.append(float(np.mean((Ft - yte) ** 2)))
            curves = {"train": model.train_loss, "test": test_curve}
    return {
        "exp1_rmse": {
            "mean baseline": float(np.mean(base_rmse)),
            "single tree (depth 5)": float(np.mean(tree_rmse)),
            "gbdt (300 rounds, lr 0.1)": float(np.mean(gbdt_rmse)),
        },
        "exp1_loss_curves": curves,
    }


def exp2():
    d, noise = 10, 1.0
    sweep = {}
    for lr in [0.5, 0.2, 0.1, 0.05]:
        rmses = []
        for s in range(SEEDS):
            rng = np.random.default_rng(2000 + s)
            X, y = friedman(1000, d, noise, rng)
            Xtr, Xte, ytr, yte = X[:700], X[700:], y[:700], y[700:]
            model = GradientBoostingRegressor(n_rounds=300, learning_rate=lr).fit(Xtr, ytr)
            rmses.append(np.sqrt(np.mean((model.predict(Xte) - yte) ** 2)))
        sweep[str(lr)] = float(np.mean(rmses))
    return {"exp2_lr_sweep": sweep}


def exp3():
    d, noise = 10, 1.0
    depth_sweep = {}
    for depth in [1, 2, 3, 4, 5, 6]:
        rmses = []
        for s in range(SEEDS):
            rng = np.random.default_rng(3000 + s)
            X, y = friedman(1000, d, noise, rng)
            Xtr, Xte, ytr, yte = X[:700], X[700:], y[:700], y[700:]
            model = GradientBoostingRegressor(n_rounds=200, learning_rate=0.1,
                                              max_depth=depth).fit(Xtr, ytr)
            rmses.append(np.sqrt(np.mean((model.predict(Xte) - yte) ** 2)))
        depth_sweep[str(depth)] = float(np.mean(rmses))
    accs, tree_accs, maj_accs = [], [], []
    for s in range(SEEDS):
        rng = np.random.default_rng(4000 + s)
        X, y = moons(800, rng)
        Xtr, Xte, ytr, yte = X[:550], X[550:], y[:550], y[550:]
        model = GradientBoostingClassifier(n_rounds=100, learning_rate=0.2).fit(Xtr, ytr)
        accs.append(np.mean(model.predict(Xte) == yte))
        t = RegressionTree(max_depth=5).fit(Xtr, ytr.astype(float))
        tree_accs.append(np.mean((t.predict(Xte) >= 0.5).astype(int) == yte))
        maj_accs.append(np.mean(ytr) >= 0.5 and np.mean(yte == 1) or np.mean(yte == 0))
    return {
        "exp3_depth_sweep": depth_sweep,
        "exp3_moons_accuracy": {
            "gbdt (100 rounds, lr 0.2)": float(np.mean(accs)),
            "single tree (depth 5)": float(np.mean(tree_accs)),
            "majority class": float(np.mean(maj_accs)),
        },
    }


def main():
    which = set(sys.argv[1:]) or {"1", "2", "3"}
    out = {}
    if os.path.exists("assets/results.json"):
        out = json.loads(Path("assets/results.json").read_text())
    if "1" in which:
        out.update(exp1())
        print("exp1 done", json.dumps({k: round(v, 3)
                                       for k, v in out["exp1_rmse"].items()}))
    if "2" in which:
        out.update(exp2())
        print("exp2 done", json.dumps({k: round(v, 3)
                                       for k, v in out["exp2_lr_sweep"].items()}))
    if "3" in which:
        out.update(exp3())
        print("exp3 done", json.dumps({k: round(v, 3)
                                       for k, v in out["exp3_moons_accuracy"].items()}),
              json.dumps({k: round(v, 3) for k, v in out["exp3_depth_sweep"].items()}))
    Path("assets").mkdir(exist_ok=True)
    Path("assets/results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
