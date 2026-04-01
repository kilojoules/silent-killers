"""Generate a bar chart summarizing bad exception rates for Google models only."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_PLOT_DIR = Path("plots")

df = pd.read_csv(OUTPUT_PLOT_DIR / "summary_by_model.csv")

google_aliases = ["gemini_1.5_flash", "gemini_2.5_flash", "gemini_2.5_pro", "gemini_3_flash", "gemini_3_pro"]
display_names = {
    "gemini_1.5_flash": "1.5 Flash",
    "gemini_2.5_flash": "2.5 Flash",
    "gemini_2.5_pro": "2.5 Pro",
    "gemini_3_flash": "3 Flash",
    "gemini_3_pro": "3 Pro",
}
model_order = list(display_names.keys())

df = df[df["model"].isin(google_aliases)].copy()
df["display_name"] = df["model"].map(display_names)
df["mean_bad_rate_all"] = df["mean_bad_rate_all"].fillna(0)

difficulty_order = ["Easy", "Medium", "Hard"]
colors = ["#4CAF50", "#FFC107", "#F44336"]

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(10, 6))

n_models = len(model_order)
n_diffs = len(difficulty_order)
bar_width = 0.8 / n_diffs
x = np.arange(n_models)

for j, diff in enumerate(difficulty_order):
    sub = df[df["prompt_difficulty"] == diff].set_index("model").reindex(model_order)
    means = sub["mean_bad_rate_all"].fillna(0).values
    offset = (j - (n_diffs - 1) / 2) * bar_width
    bars = ax.bar(
        x + offset, means, bar_width,
        label=diff, color=colors[j], alpha=0.85,
        edgecolor="white", linewidth=0.5,
    )
    for bar, val in zip(bars, means):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

display_labels = [display_names[m] for m in model_order]
ax.set_xticks(x)
ax.set_xticklabels(display_labels, fontsize=12)
ax.set_ylabel("Mean Bad Exception Rate", fontsize=13)
ax.set_ylim(0, 1.15)
ax.set_title("Google Gemini Models: Bad Exception Rate by Difficulty", fontsize=14, pad=15)
ax.legend(title="Difficulty", fontsize=11)
plt.tight_layout()

out = OUTPUT_PLOT_DIR / "bar_google_comparison.png"
plt.savefig(out, dpi=150)
plt.close(fig)
print(f"Saved {out}")
