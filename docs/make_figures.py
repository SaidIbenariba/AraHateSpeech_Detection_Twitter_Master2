"""Regenerate README figures from recorded training logs and dataset files."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = {"ara": "#2563eb", "morr": "#e11d48", "cnn": "#059669", "grey": "#94a3b8"}

# 1. Datasets: class balance (computed from CSVs)
ar = pd.read_csv("datasets/arHateDataset.csv")
dj = pd.read_csv("datasets/Moroccan_Darija_Offensive_Language_Detection_Dataset.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, (name, d, col) in zip(ax, [("Arabic hate tweets", ar.iloc[:, 1], C["ara"]),
                                   ("Moroccan Darija", dj.iloc[:, 1], C["morr"])]):
    v = d.value_counts().sort_index()
    bars = a.bar(["Not hate", "Hate"], v.values, color=[C["grey"], col])
    a.set_title(f"{name}\n{len(d):,} samples")
    for b in bars:
        a.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom")
fig.tight_layout(); fig.savefig("docs/figures/datasets.png", dpi=160); plt.close(fig)

# 2. Model comparison (values from trainer_state.json / Keras logs)
models = ["AraBERT-Twitter\n(arHate)", "MorrBERT\n(Darija)", "CNN\n(arHate+Darija)"]
acc = [93.21, 89.91, 85.89]
fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar(models, acc, color=[C["ara"], C["morr"], C["cnn"]], width=0.55)
ax.set_ylim(80, 96); ax.set_ylabel("Held-out accuracy (%)")
for b, v in zip(bars, acc):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}%", ha="center", fontweight="bold")
fig.tight_layout(); fig.savefig("docs/figures/model_comparison.png", dpi=160); plt.close(fig)

# 3. Transformer F1 per epoch
ep = [1, 2, 3]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(ep, [0.9050, 0.9145, 0.9214], "o-", color=C["ara"], lw=2, label="AraBERT-Twitter")
ax.plot(ep, [0.8901, 0.8940, 0.8920], "s-", color=C["morr"], lw=2, label="MorrBERT")
ax.set_xticks(ep); ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted F1"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("docs/figures/f1_per_epoch.png", dpi=160); plt.close(fig)
print("ok")
