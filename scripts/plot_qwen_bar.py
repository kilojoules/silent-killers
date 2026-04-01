"""Generate a bar chart summarizing bad exception rates for Qwen/open-weight models."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_PLOT_DIR = Path("plots")

df = pd.read_csv(OUTPUT_PLOT_DIR / "summary_by_model.csv")

aliases = ["qwen_7b", "qwen3.5_9b", "qwen3_235b_thinking", "llama_1b", "llama_3b", "llama_8b", "llama_70b"]
display_names = {
    "qwen_7b": "Qwen2.5-7B",
    "qwen3.5_9b": "Qwen3.5-9B",
    "qwen3_235b_thinking": "Qwen3-235B\n(Thinking)",
    "llama_1b": "Llama-1B",
    "llama_3b": "Llama-3B",
    "llama_8b": "Llama-8B",
    "llama_70b": "Llama-70B",
}
model_order = list(display_names.keys())

df = df[df["model"].isin(aliases)].copy()
df["display_name"] = df["model"].map(display_names)
df["mean_bad_rate_all"] = df["mean_bad_rate_all"].fillna(0)

difficulty_order = ["Easy", "Medium", "Hard"]
colors = ["#4CAF50", "#FFC107", "#F44336"]

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(12, 6))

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
                f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

# Add a vertical line separating Qwen from Llama
ax.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
ax.text(1.0, 1.08, "Qwen", ha="center", fontsize=11, fontstyle="italic", color="gray")
ax.text(4.5, 1.08, "Llama", ha="center", fontsize=11, fontstyle="italic", color="gray")

display_labels = [display_names[m] for m in model_order]
ax.set_xticks(x)
ax.set_xticklabels(display_labels, fontsize=10)
ax.set_ylabel("Mean Bad Exception Rate", fontsize=13)
ax.set_ylim(0, 1.15)
ax.set_title("Open-Weight Models: Bad Exception Rate by Difficulty", fontsize=14, pad=15)
ax.legend(title="Difficulty", fontsize=11)
plt.tight_layout()

out = OUTPUT_PLOT_DIR / "bar_openweight_comparison.png"
plt.savefig(out, dpi=150)
plt.close(fig)
print(f"Saved {out}")
