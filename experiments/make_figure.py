"""Draws assets/figure.png from assets/results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.loads(Path("assets/results.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

ax = axes[0]
curves = res["exp1_loss_curves"]
ax.plot(curves["train"], label="train MSE", color="#1f77b4")
ax.plot(curves["test"], label="test MSE", color="#d62728", alpha=0.85)
ax.set_xlabel("round")
ax.set_ylabel("squared error")
ax.set_title("Loss during boosting (lr 0.1)")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
lr = res["exp2_lr_sweep"]
keys = ["0.5", "0.2", "0.1", "0.05"]
ax.plot(keys, [lr[k] for k in keys], marker="o", color="#1f77b4")
ax.set_xlabel("learning rate")
ax.set_ylabel("test RMSE")
ax.set_title("Learning rate (300 rounds, 20 seeds)")
ax.spines[["top", "right"]].set_visible(False)

ax = axes[2]
dep = res["exp3_depth_sweep"]
keys = ["1", "2", "3", "4", "5", "6"]
ax.plot(keys, [dep[k] for k in keys], marker="o", color="#2ca02c")
ax.set_xlabel("tree depth")
ax.set_ylabel("test RMSE")
ax.set_title("Tree depth (200 rounds, lr 0.1)")
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("assets/figure.png", dpi=150)
print("figure saved")
