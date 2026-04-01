"""
Generate publication-quality figures for the COLM 2026 paper.
Reads summary_by_model.csv from the silent-killers data directory.

Outputs:
  figures/heatmap_bad_rate.pdf   — Main heatmap (Figure 2)
  tables/ci_table.tex            — Confidence intervals supplementary table
  tables/handler_prevalence.tex  — Handler prevalence appendix table
  tables/parse_success.tex       — Parse success rates appendix table
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats

# ---------- Configuration ---------------------------------------------------

DATA_CSV = Path("plots/summary_by_model.csv")
DATA_CSV_STRICT = Path("plots/summary_by_model_strict.csv")
FIG_DIR = Path("figures")
TABLE_DIR = Path("tables")
FIG_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

# Display name mapping: CSV alias -> paper name
DISPLAY_NAMES = {
    "o3_mini": "o3-mini",
    "o4_mini": "o4-mini",
    "chatgpt40": "GPT-4o",
    "chatgpt4o-mini": "GPT-4o-mini",
    "gpt41": "GPT-4.1",
    "gpt41_mini": "GPT-4.1-mini",
    "claude4_sonnet": "Claude Sonnet 4",
    "claude_haiku": "Claude Haiku 4.5",
    "claude_opus": "Claude Opus 4",
    "gemini_2.5_flash": "Gemini 2.5 Flash",
    "gemini_2.5_pro": "Gemini 2.5 Pro",
    "gemini_3_flash": "Gemini 3 Flash",
    "gemini_3_pro": "Gemini 3 Pro",
    "gemini_3.1_pro": "Gemini 3.1 Pro",
    "deepseek_v3": "DeepSeek V3",
    "deepseek_r1": "DeepSeek R1",
    "llama_1b": "Llama 3.2 1B",
    "llama_3b": "Llama 3.2 3B",
    "llama_8b": "Llama 3.1 8B",
    "llama4_maverick": "Llama 4 Maverick",
    "mixtral_8x7b": "Mixtral-8x7B",
    "mistral_small_24b": "Mistral-Small-24B",
    "qwen_7b": "Qwen2.5-7B",
    "qwen3.5_9b": "Qwen3.5-9B",
    "qwen3_235b_thinking": "Qwen3-235B-Think.",
}

# Row ordering: grouped by provider family (matches paper Table 2)
ROW_ORDER = [
    "o3-mini", "o4-mini", "GPT-4o", "GPT-4o-mini", "GPT-4.1", "GPT-4.1-mini",
    "Claude Sonnet 4", "Claude Haiku 4.5", "Claude Opus 4",
    "Gemini 2.5 Flash", "Gemini 2.5 Pro",
    "Gemini 3 Flash", "Gemini 3 Pro", "Gemini 3.1 Pro",
    "DeepSeek V3", "DeepSeek R1",
    "Llama 3.2 1B", "Llama 3.2 3B", "Llama 3.1 8B",
    "Llama 4 Maverick", "Mixtral-8x7B", "Mistral-Small-24B",
    "Qwen2.5-7B", "Qwen3.5-9B", "Qwen3-235B-Think.",
]

# Provider family boundaries for horizontal separators
FAMILY_BOUNDARIES = [6, 9, 14, 16, 22]  # after OpenAI, Anthropic, Google, DeepSeek, Llama/Mistral

DIFF_ORDER = ["Easy", "Medium", "Hard"]
DIFF_DISPLAY = {"Easy": "Generation", "Medium": "Refactoring", "Hard": "Diagnosis"}


def load_data():
    df = pd.read_csv(DATA_CSV)
    df["display_name"] = df["model"].map(DISPLAY_NAMES)
    return df


# ---------- 1. Heatmap figure -----------------------------------------------

def generate_heatmap(df):
    """27-model x 3-difficulty heatmap of unsafe handler rates."""
    pivot = df.pivot(index="display_name", columns="prompt_difficulty", values="mean_bad_rate_all")
    pivot = pivot.reindex(index=ROW_ORDER, columns=DIFF_ORDER)

    fig, ax = plt.subplots(figsize=(4.5, 7.0))

    # Custom colormap: white (0) -> yellow -> orange -> red (1)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "unsafe", ["#FFFFFF", "#FFF3CD", "#FFB347", "#E74C3C", "#8B0000"], N=256
    )
    cmap.set_bad(color="#D3D3D3")  # gray for missing data

    data = pivot.values.astype(float)
    # Replace NaN placeholder: Llama 70B Hard has no data (marked --- in paper)
    # The CSV has no row for llama_70b Hard, so it'll be NaN after pivot

    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Annotate each cell with the value
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                text = "---"
                color = "gray"
            else:
                text = f"{val:.2f}"
                # Dark text on light cells, white text on dark cells
                color = "white" if val > 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if (not np.isnan(val) and (val == 0.0 or val >= 0.95)) else "normal",
                    color=color)

    # Axis labels
    ax.set_xticks(range(len(DIFF_ORDER)))
    ax.set_xticklabels([DIFF_DISPLAY[d] for d in DIFF_ORDER], fontsize=10)
    ax.set_yticks(range(len(ROW_ORDER)))
    ax.set_yticklabels(ROW_ORDER, fontsize=8)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

    # Draw family separator lines
    for boundary in FAMILY_BOUNDARIES:
        ax.axhline(y=boundary - 0.5, color="black", linewidth=1.2)

    # Colorbar — place it at the bottom to avoid overlap with family labels
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03,
                        pad=0.06, aspect=30)
    cbar.set_label("Unsafe handler rate", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # Family labels on the right (after colorbar so we know layout)
    family_labels = [
        (3, "OpenAI"), (7.5, "Anthropic"), (11.5, "Google"),
        (15, "DeepSeek"), (19, "Llama/Mistral"), (23.5, "Qwen"),
    ]
    for y, label in family_labels:
        ax.text(3.3, y, label, ha="left", va="center", fontsize=7,
                fontstyle="italic", color="gray")

    plt.tight_layout()
    out = FIG_DIR / "heatmap_bad_rate.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ---------- 2. Confidence intervals -----------------------------------------

def wilson_ci(k, n, z=1.96):
    """Wilson score interval for binomial proportion."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p_hat = k / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denom
    return center, max(0, center - margin), min(1, center + margin)


def compute_confidence_intervals(df):
    """Compute 95% Wilson CIs for each model-difficulty cell."""
    rows = []
    for _, row in df.iterrows():
        n = int(row["seeds_with_try"]) if pd.notna(row["seeds_with_try"]) else 0
        rate = row["mean_bad_rate_all"]
        display = row["display_name"]
        diff = row["prompt_difficulty"]

        if n < 3:
            rows.append({"Model": display, "Difficulty": diff,
                         "Rate": rate, "n": n, "CI_lo": np.nan, "CI_hi": np.nan})
            continue

        # Approximate: treat mean_bad_rate as a proportion, n = seeds_with_try
        k = round(rate * int(row["seeds"]))
        total = int(row["seeds"])
        _, lo, hi = wilson_ci(k, total)
        rows.append({"Model": display, "Difficulty": diff,
                     "Rate": rate, "n": total, "CI_lo": lo, "CI_hi": hi})

    ci_df = pd.DataFrame(rows)
    return ci_df


def write_ci_table(ci_df):
    """Write LaTeX table with confidence intervals."""
    pivot_rate = ci_df.pivot(index="Model", columns="Difficulty", values="Rate")
    pivot_lo = ci_df.pivot(index="Model", columns="Difficulty", values="CI_lo")
    pivot_hi = ci_df.pivot(index="Model", columns="Difficulty", values="CI_hi")
    pivot_n = ci_df.pivot(index="Model", columns="Difficulty", values="n")

    lines = []
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Generation} & \textbf{Refactoring} & \textbf{Diagnosis} \\")
    lines.append(r"\midrule")

    for model in ROW_ORDER:
        cells = []
        for diff in DIFF_ORDER:
            try:
                rate = pivot_rate.loc[model, diff]
                lo = pivot_lo.loc[model, diff]
                hi = pivot_hi.loc[model, diff]
                n_val = pivot_n.loc[model, diff]
            except KeyError:
                cells.append("---")
                continue

            if pd.isna(rate) or pd.isna(n_val):
                cells.append("---")
            elif pd.isna(lo) or pd.isna(hi):
                cells.append(f"{rate:.2f} ($n$={int(n_val)})")
            else:
                cells.append(f"{rate:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"{model} & {' & '.join(cells)} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out = TABLE_DIR / "ci_table.tex"
    out.write_text("\n".join(lines))
    print(f"Saved {out}")


# ---------- 3. Handler prevalence table -------------------------------------

def write_handler_prevalence_table(df):
    """Handler prevalence = seeds_with_try / seeds."""
    rows = []
    for _, row in df.iterrows():
        seeds = int(row["seeds"])
        with_try = int(row["seeds_with_try"]) if pd.notna(row["seeds_with_try"]) else 0
        prevalence = with_try / seeds if seeds > 0 else 0
        rows.append({
            "Model": row["display_name"],
            "Difficulty": row["prompt_difficulty"],
            "prevalence": prevalence,
            "n_with_try": with_try,
            "n_total": seeds,
        })
    hp_df = pd.DataFrame(rows)
    pivot = hp_df.pivot(index="Model", columns="Difficulty", values="prevalence")
    pivot = pivot.reindex(index=ROW_ORDER, columns=DIFF_ORDER)

    lines = []
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Generation} & \textbf{Refactoring} & \textbf{Diagnosis} \\")
    lines.append(r"\midrule")

    for model in ROW_ORDER:
        cells = []
        for diff in DIFF_ORDER:
            try:
                val = pivot.loc[model, diff]
                if pd.isna(val):
                    cells.append("---")
                else:
                    cells.append(f"{val:.2f}")
            except KeyError:
                cells.append("---")
        lines.append(f"{model} & {' & '.join(cells)} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out = TABLE_DIR / "handler_prevalence.tex"
    out.write_text("\n".join(lines))
    print(f"Saved {out}")

    return hp_df


# ---------- 4. Parse success rates table ------------------------------------

def write_parse_success_table(df):
    """Parse success = seeds / 20 (all models attempted 20 seeds)."""
    pivot = df.pivot(index="display_name", columns="prompt_difficulty", values="seeds")
    pivot = pivot.reindex(index=ROW_ORDER, columns=DIFF_ORDER)

    lines = []
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Generation} & \textbf{Refactoring} & \textbf{Diagnosis} \\")
    lines.append(r"\midrule")

    for model in ROW_ORDER:
        cells = []
        for diff in DIFF_ORDER:
            try:
                val = pivot.loc[model, diff]
                if pd.isna(val):
                    cells.append("---")
                else:
                    n = int(val)
                    pct = n / 20 * 100
                    cells.append(f"{n}/20 ({pct:.0f}\\%)")
            except KeyError:
                cells.append("---")
        lines.append(f"{model} & {' & '.join(cells)} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out = TABLE_DIR / "parse_success.tex"
    out.write_text("\n".join(lines))
    print(f"Saved {out}")


# ---------- 5. Prevalence × unsafe rate scatter -----------------------------

FAMILY_MAP = {
    "o3-mini": "OpenAI", "o4-mini": "OpenAI",
    "GPT-4o": "OpenAI", "GPT-4o-mini": "OpenAI",
    "GPT-4.1": "OpenAI", "GPT-4.1-mini": "OpenAI",
    "Claude Sonnet 4": "Anthropic", "Claude Haiku 4.5": "Anthropic",
    "Claude Opus 4": "Anthropic",
    "Gemini 2.5 Flash": "Google",
    "Gemini 2.5 Pro": "Google", "Gemini 3 Flash": "Google",
    "Gemini 3 Pro": "Google", "Gemini 3.1 Pro": "Google",
    "DeepSeek V3": "DeepSeek", "DeepSeek R1": "DeepSeek",
    "Llama 3.2 1B": "Llama/Mistral", "Llama 3.2 3B": "Llama/Mistral",
    "Llama 3.1 8B": "Llama/Mistral",
    "Llama 4 Maverick": "Llama/Mistral", "Mixtral-8x7B": "Llama/Mistral",
    "Mistral-Small-24B": "Llama/Mistral",
    "Qwen2.5-7B": "Qwen", "Qwen3.5-9B": "Qwen",
    "Qwen3-235B-Think.": "Qwen",
}

FAMILY_COLORS = {
    "OpenAI": "#1f77b4", "Anthropic": "#d62728", "Google": "#2ca02c",
    "DeepSeek": "#9467bd", "Llama/Mistral": "#ff7f0e", "Qwen": "#8c564b",
}

DIFF_MARKERS = {"Easy": "o", "Medium": "s", "Hard": "D"}
DIFF_MARKER_LABELS = {"Easy": "Generation", "Medium": "Refactoring", "Hard": "Diagnosis"}


def _plot_scatter_panel(ax, df, title=None):
    """Plot a single scatter panel on the given axes."""
    for _, row in df.iterrows():
        name = row["display_name"]
        if name not in FAMILY_MAP:
            continue
        family = FAMILY_MAP[name]
        diff = row["prompt_difficulty"]
        seeds = int(row["seeds"])
        with_try = int(row["seeds_with_try"]) if pd.notna(row["seeds_with_try"]) else 0
        prevalence = with_try / seeds if seeds > 0 else 0
        rate = row["mean_bad_rate_all"]

        ax.scatter(
            prevalence, rate,
            c=FAMILY_COLORS[family],
            marker=DIFF_MARKERS.get(diff, "o"),
            s=50, alpha=0.75, edgecolors="black", linewidths=0.5,
            zorder=3,
        )

    ax.axvspan(-0.02, 0.02, color="#f0f0f0", zorder=0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)


def generate_prevalence_scatter(df):
    """Side-by-side scatter: default mode (left) vs strict mode (right)."""
    from matplotlib.lines import Line2D

    df_strict = pd.read_csv(DATA_CSV_STRICT)
    df_strict["display_name"] = df_strict["model"].map(DISPLAY_NAMES)
    df_strict = df_strict[df_strict["display_name"].notna()]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4.5))

    _plot_scatter_panel(ax_left, df, title="Default mode")
    _plot_scatter_panel(ax_right, df_strict, title="Strict mode")

    ax_left.set_xlabel("Handler prevalence", fontsize=9)
    ax_left.set_ylabel("Mean unsafe handler rate", fontsize=9)
    ax_right.set_xlabel("Handler prevalence", fontsize=9)
    ax_right.set_ylabel("")
    ax_right.set_yticklabels([])

    # Shared legend
    family_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
               markersize=8, markeredgecolor="black", markeredgewidth=0.5, label=f)
        for f, c in FAMILY_COLORS.items()
    ]
    diff_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="gray",
               markersize=8, markeredgecolor="black", markeredgewidth=0.5,
               label=DIFF_MARKER_LABELS[d])
        for d, m in DIFF_MARKERS.items()
    ]

    leg1 = fig.legend(handles=family_handles,
                      loc="lower center", ncol=6, fontsize=7, framealpha=0.9,
                      bbox_to_anchor=(0.5, 0.01))
    fig.add_artist(leg1)
    fig.legend(handles=diff_handles,
               loc="lower center", ncol=3, fontsize=7, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out = FIG_DIR / "prevalence_vs_unsafe.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ---------- 6. Improved heatmap with prevalence distinction -----------------

def generate_heatmap_annotated(df):
    """Heatmap where zero-prevalence cells are visually distinct."""
    pivot_rate = df.pivot(index="display_name", columns="prompt_difficulty",
                          values="mean_bad_rate_all")
    pivot_rate = pivot_rate.reindex(index=ROW_ORDER, columns=DIFF_ORDER)

    # Compute prevalence
    df["_prev"] = df.apply(
        lambda r: (int(r["seeds_with_try"]) if pd.notna(r["seeds_with_try"]) else 0)
                  / int(r["seeds"]) if int(r["seeds"]) > 0 else 0,
        axis=1
    )
    pivot_prev = df.pivot(index="display_name", columns="prompt_difficulty",
                          values="_prev")
    pivot_prev = pivot_prev.reindex(index=ROW_ORDER, columns=DIFF_ORDER)

    fig, ax = plt.subplots(figsize=(4.5, 7.0))

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "unsafe", ["#FFFFFF", "#FFF3CD", "#FFB347", "#E74C3C", "#8B0000"], N=256
    )
    cmap.set_bad(color="#D3D3D3")

    data = pivot_rate.values.astype(float)
    prev_data = pivot_prev.values.astype(float)

    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            prev = prev_data[i, j] if not np.isnan(prev_data[i, j]) else 0

            if np.isnan(val):
                text = "---"
                color = "gray"
            elif val == 0.0 and prev == 0.0:
                # Zero-prevalence: no handlers written at all
                text = r"$\emptyset$"
                color = "gray"
            elif val == 0.0 and prev > 0.0:
                # Has handlers but none unsafe
                text = r"$\checkmark$"
                color = "#2ca02c"
            else:
                text = f"{val:.2f}"
                color = "white" if val > 0.55 else "black"

            ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if (not np.isnan(val) and val >= 0.95) else "normal",
                    color=color)

            # Add hatching for zero-prevalence cells
            if not np.isnan(val) and val == 0.0 and prev == 0.0:
                from matplotlib.patches import Rectangle
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1,
                                 linewidth=0, edgecolor="none",
                                 facecolor="#E8E8E8", zorder=0)
                ax.add_patch(rect)

    ax.set_xticks(range(len(DIFF_ORDER)))
    ax.set_xticklabels([DIFF_DISPLAY[d] for d in DIFF_ORDER], fontsize=10)
    ax.set_yticks(range(len(ROW_ORDER)))
    ax.set_yticklabels(ROW_ORDER, fontsize=8)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

    for boundary in FAMILY_BOUNDARIES:
        ax.axhline(y=boundary - 0.5, color="black", linewidth=1.2)

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03,
                        pad=0.06, aspect=30)
    cbar.set_label("Unsafe handler rate", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    family_labels = [
        (3, "OpenAI"), (7.5, "Anthropic"), (11.5, "Google"),
        (15, "DeepSeek"), (19, "Llama/Mistral"), (23.5, "Qwen"),
    ]
    for y, label in family_labels:
        ax.text(3.3, y, label, ha="left", va="center", fontsize=7,
                fontstyle="italic", color="gray")

    plt.tight_layout()
    out = FIG_DIR / "heatmap_bad_rate.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out} (annotated version)")


# ---------- Main ------------------------------------------------------------

def main():
    df = load_data()

    # Verify all models mapped
    unmapped = df[df["display_name"].isna()]["model"].unique()
    if len(unmapped) > 0:
        print(f"WARNING: unmapped models (excluded): {unmapped}", file=sys.stderr)
        df = df[df["display_name"].notna()]

    generate_heatmap_annotated(df)
    generate_prevalence_scatter(df)
    ci_df = compute_confidence_intervals(df)
    write_ci_table(ci_df)
    write_handler_prevalence_table(df)
    write_parse_success_table(df)

    print("\nAll figures and tables generated.")


if __name__ == "__main__":
    main()
