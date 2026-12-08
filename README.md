# gbdt-lite

Gradient boosting built from scratch on plain NumPy: a CART regression tree
with weighted leaves, plus the two classic boosters on top of it (squared
loss for regression, logistic loss for classification).

The tree is the interesting part. Split gain is the weighted SSE drop,
computed in one vectorized pass over each feature's sorted values, and the
leaf value is the weighted mean of its targets. Feed it unit weights and it
is an ordinary regression tree. Feed it second-derivative weights, which is
what the classifier does, and each leaf becomes a Newton step
sum(g) / sum(h) with g = p - y and h = p(1-p). That is the same leaf update
XGBoost uses, minus the fancy engineering.

## Install and use

```bash
pip install -e .
```

```python
from gbdt import GradientBoostingRegressor, GradientBoostingClassifier

model = GradientBoostingRegressor(n_rounds=300, learning_rate=0.1, max_depth=3)
model.fit(X_train, y_train)
preds = model.predict(X_test)

clf = GradientBoostingClassifier(n_rounds=100, learning_rate=0.2)
clf.fit(X_train, y_train)
probs = clf.predict_proba(X_test)
```

Both classes expose `train_loss`, the loss after each round, so you can watch
the fit and pick a stopping point.

## Results

Experiments on a Friedman-style target (10 features, noise 1.0) and the
two-moons problem, 20 seeds each, n = 1000. Full numbers and the runner live
in `experiments/`.

| model | test RMSE |
|---|---|
| mean baseline | 4.98 |
| single tree, depth 5 | 2.94 |
| gbdt, 300 rounds, lr 0.1 | 1.49 |

Learning rate matters less than people say at this scale: 0.2, 0.1 and 0.05
all land within 0.04 RMSE of each other after 300 rounds, while 0.5 clearly
overshoots (1.76). Depth peaks at 3 (1.49) and overfits slowly past it (1.62
at depth 6). On two moons, 100 rounds at lr 0.2 reach 98.4% accuracy against
97.1% for a single depth-5 tree.

![results](assets/figure.png)

## Tests

```bash
python3 -m pytest tests/
```

Covers the split search recovering a known step, weighted leaf values,
the min-samples-leaf invariant, monotone training loss, the Newton leaf
update worked out by hand for a one-round classifier, and baselines it
should beat.

MIT license.
