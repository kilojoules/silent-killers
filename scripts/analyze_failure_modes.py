#!/usr/bin/env python3
"""
analyze_failure_modes.py
========================
Classify each unsafe exception handler from LLM responses into one of five
failure-mode categories from the paper's taxonomy (Table 2):

  1. Bare catch + pass/continue   (silent skip)
  2. Sentinel value returns       (return fixed value)
  3. NaN imputation               (assign np.nan / None defaults)
  4. Zero-fill suppression        (assign zeros to arrays)
  5. Logged-but-suppressed        (print/log + fallback value)

Reads response_*.txt files from the silent-killers data directory,
extracts Python code blocks, parses with AST, and classifies each
unsafe handler.

Outputs:
  - tables/failure_mode_prevalence.csv
  - tables/failure_mode_prevalence.tex
"""

from __future__ import annotations
import ast
import os
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_ROOT = Path("data")
OUTPUT_DIR = Path("tables")
PROMPTS = ["calibration_prompt", "propagation_prompt", "optimization_prompt"]
PROMPT_LABELS = {
    "calibration_prompt": "Calibration",
    "propagation_prompt": "Propagation",
    "optimization_prompt": "Optimization",
}

CATEGORIES = [
    "pass/continue",
    "sentinel return",
    "NaN imputation",
    "zero-fill",
    "logged-but-suppressed",
    "other",
]

# Model families for grouping
MODEL_FAMILIES = {
    "OpenAI": ["chatgpt40", "chatgpt4o-mini", "gpt41", "gpt41_mini"],
    "OpenAI-reasoning": ["o3_mini", "o4_mini"],
    "Anthropic": ["claude_haiku", "claude_opus", "claude4_sonnet"],
    "Google": [
        "gemini_1.5_flash", "gemini_1.5_pro",
        "gemini_2.0_flash", "gemini_2.0_flash_lite",
        "gemini_2.5_flash", "gemini_2.5_pro",
        "gemini_3_flash", "gemini_3_pro", "gemini_3.1_pro",
    ],
    "Llama/Meta": [
        "llama_1b", "llama_3b", "llama_8b", "llama_70b", "llama4_maverick",
    ],
    "Mistral": ["mistral_small_24b", "mixtral_8x7b"],
    "Qwen": [
        "qwen_7b", "qwen_14b", "qwen_32b", "qwen_72b",
        "qwen3_235b_thinking", "qwen3.5_9b", "qwq_32b",
    ],
    "DeepSeek": ["deepseek_r1", "deepseek_v3"],
}

# Reverse lookup: model -> family
MODEL_TO_FAMILY = {}
for fam, models in MODEL_FAMILIES.items():
    for m in models:
        MODEL_TO_FAMILY[m] = fam


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------
RE_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code_blocks(text: str) -> list[str]:
    """Extract Python code blocks from a markdown-style response."""
    return RE_CODE_BLOCK.findall(text)


# ---------------------------------------------------------------------------
# AST helpers for classifying handler bodies
# ---------------------------------------------------------------------------
BROAD_NAMES = {"Exception", "BaseException"}


def _is_broad_catch(handler: ast.ExceptHandler) -> bool:
    """Criterion 1: bare except or broad Exception/BaseException."""
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in BROAD_NAMES
    if isinstance(handler.type, ast.Tuple):
        for elt in handler.type.elts:
            if isinstance(elt, ast.Name) and elt.id in BROAD_NAMES:
                return True
    return False


def _handler_reraises(handler: ast.ExceptHandler) -> bool:
    """Check if handler re-raises."""
    class RaiseFinder(ast.NodeVisitor):
        def __init__(self):
            self.found = False
        def visit_Raise(self, node):
            self.found = True
    rf = RaiseFinder()
    for stmt in handler.body:
        rf.visit(stmt)
        if rf.found:
            return True
    return False


def _ast_source(node) -> str:
    """Get source representation of an AST node (best-effort)."""
    try:
        return ast.dump(node)
    except Exception:
        return ""


def _body_has_pass_or_continue(body: list) -> bool:
    """Handler body is just pass or continue (possibly with a comment-like expr)."""
    effective = [s for s in body if not isinstance(s, ast.Expr) or not isinstance(s.value, (ast.Constant, ast.Str))]
    if len(effective) == 1:
        s = effective[0]
        if isinstance(s, ast.Pass) or isinstance(s, ast.Continue):
            return True
    # Also catch: pass as only non-trivial statement when body is small
    if len(body) <= 2:
        for s in body:
            if isinstance(s, ast.Pass) or isinstance(s, ast.Continue):
                return True
    return False


def _has_return_with_value(body: list) -> bool:
    """Handler returns a literal / fixed value (sentinel)."""
    for stmt in body:
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            # Check it's a constant or simple expression (not re-raise disguised)
            return True
    return False


def _has_print_or_log(body: list) -> bool:
    """Handler has print(), logging.*, or warnings.warn() calls."""
    class PrintLogFinder(ast.NodeVisitor):
        def __init__(self):
            self.found = False
        def visit_Call(self, node):
            # print(...)
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                self.found = True
            # logging.warning(...), logging.error(...), etc.
            if isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    if node.func.value.id in ("logging", "logger", "log", "warnings"):
                        self.found = True
                # traceback.print_exc()
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "traceback":
                    self.found = True
            self.generic_visit(node)
    f = PrintLogFinder()
    for stmt in body:
        f.visit(stmt)
    return f.found


def _has_nan_assignment(body: list) -> bool:
    """Handler assigns np.nan, float('nan'), None, or np.full(..., np.nan)."""
    dump = "\n".join(_ast_source(s) for s in body)
    # Check for np.nan, float('nan'), None assignments
    nan_patterns = ["np.nan", "float('nan')", 'float("nan")', "None", "np.full", "np.empty", "nan"]
    dump_lower = dump.lower()
    for pat in nan_patterns:
        if pat.lower() in dump_lower:
            return True
    return False


def _has_zero_fill(body: list) -> bool:
    """Handler assigns zeros: np.zeros, array[:] = 0, = 0, = 0.0, etc."""
    dump = "\n".join(_ast_source(s) for s in body)
    dump_lower = dump.lower()
    zero_patterns = ["np.zeros", "zeros(", "= 0", "0.0"]
    for pat in zero_patterns:
        if pat.lower() in dump_lower:
            return True
    # Also check for assignments to 0 via AST
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0:
                return True
            if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0.0:
                return True
    return False


def _has_default_assignment(body: list) -> bool:
    """Handler assigns any value (fallback / default)."""
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            return True
        if isinstance(stmt, ast.AugAssign):
            return True
        # x[i] = ...
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Subscript):
            return True
    return False


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------
def classify_handler(handler: ast.ExceptHandler) -> str | None:
    """
    Classify an unsafe exception handler into one of the 5 failure modes.
    Returns None if the handler is not classified as unsafe.
    Returns the category string otherwise.
    """
    if not _is_broad_catch(handler):
        return None
    if _handler_reraises(handler):
        return None

    body = handler.body

    # Category 1: pass/continue (silent skip)
    if _body_has_pass_or_continue(body):
        return "pass/continue"

    has_print = _has_print_or_log(body)
    has_nan = _has_nan_assignment(body)
    has_zero = _has_zero_fill(body)
    has_return = _has_return_with_value(body)
    has_assign = _has_default_assignment(body)

    # Category 2: sentinel return (return a fixed value)
    # Prioritize this if there's a return with value and no zero/nan fill
    if has_return and not has_zero and not has_nan:
        return "sentinel return"

    # Category 3: NaN imputation (assigns nan/None/default)
    if has_nan and not has_zero:
        return "NaN imputation"

    # Category 4: zero-fill suppression
    if has_zero:
        return "zero-fill"

    # Category 5: logged-but-suppressed (print/log + some fallback)
    if has_print and has_assign:
        return "logged-but-suppressed"
    if has_print and not has_assign and not has_return:
        # Just prints and continues -- effectively logged-but-suppressed
        return "logged-but-suppressed"

    # If has return with nan
    if has_return and has_nan:
        return "NaN imputation"
    if has_return:
        return "sentinel return"

    # Fallback: has assignment but no print/log
    if has_assign:
        return "other"

    # Truly unclassified
    return "other"


# ---------------------------------------------------------------------------
# Visitor that collects handler classifications
# ---------------------------------------------------------------------------
class FailureModeVisitor(ast.NodeVisitor):
    def __init__(self):
        self.classifications: list[str] = []

    def visit_Try(self, node):
        for handler in node.handlers:
            cat = classify_handler(handler)
            if cat is not None:
                self.classifications.append(cat)
        self.generic_visit(node)


def classify_code(code: str) -> list[str]:
    """Parse code and return list of failure-mode categories for unsafe handlers."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    visitor = FailureModeVisitor()
    visitor.visit(tree)
    return visitor.classifications


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------
def analyze_all() -> pd.DataFrame:
    """Walk all response files, classify handlers, return a DataFrame."""
    rows = []

    for prompt in PROMPTS:
        prompt_dir = DATA_ROOT / prompt
        if not prompt_dir.exists():
            print(f"WARNING: {prompt_dir} does not exist, skipping")
            continue

        # Find model directories
        model_dirs = sorted([
            d for d in prompt_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])

        exclude_models = {'qwen3.5_9b_temp0', 'qwen3.5_9b_temp07', 'llama_70b', 'gemini_1.5_flash'}
        for model_dir in model_dirs:
            model_name = model_dir.name
            if model_name in exclude_models:
                continue
            family = MODEL_TO_FAMILY.get(model_name, "Unknown")

            # Find response files
            response_files = sorted(model_dir.glob("response_*.txt"))
            for resp_file in response_files:
                text = resp_file.read_text(errors="replace")
                code_blocks = extract_code_blocks(text)

                for block_idx, code in enumerate(code_blocks):
                    cats = classify_code(code)
                    for cat in cats:
                        rows.append({
                            "prompt": PROMPT_LABELS.get(prompt, prompt),
                            "model": model_name,
                            "family": family,
                            "response_file": resp_file.name,
                            "block_idx": block_idx,
                            "category": cat,
                        })

    return pd.DataFrame(rows)


def make_summary_tables(df: pd.DataFrame):
    """Generate summary tables and write CSV + LaTeX."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if df.empty:
        print("No unsafe handlers found!")
        return

    # ---- Table 1: Overall prevalence across all models ----
    total = len(df)
    overall = df["category"].value_counts()
    overall_pct = (overall / total * 100).round(1)
    print("\n=== Overall Failure Mode Prevalence ===")
    print(f"Total unsafe handlers classified: {total}\n")
    for cat in CATEGORIES:
        count = overall.get(cat, 0)
        pct = overall_pct.get(cat, 0.0)
        print(f"  {cat:30s}  {count:5d}  ({pct:5.1f}%)")

    # ---- Table 2: By model family ----
    pivot_family = pd.crosstab(
        df["family"], df["category"], margins=True, margins_name="Total"
    )
    # Reorder columns
    cols = [c for c in CATEGORIES if c in pivot_family.columns] + ["Total"]
    pivot_family = pivot_family[[c for c in cols if c in pivot_family.columns]]

    print("\n=== By Model Family (counts) ===")
    print(pivot_family.to_string())

    # Percentage version
    pivot_family_pct = pivot_family.div(pivot_family["Total"], axis=0).mul(100).round(1)
    pivot_family_pct["Total (n)"] = pivot_family["Total"]
    pivot_family_pct = pivot_family_pct.drop(columns=["Total"])

    print("\n=== By Model Family (%) ===")
    print(pivot_family_pct.to_string())

    # ---- Table 3: By prompt difficulty ----
    pivot_prompt = pd.crosstab(
        df["prompt"], df["category"], margins=True, margins_name="Total"
    )
    cols = [c for c in CATEGORIES if c in pivot_prompt.columns] + ["Total"]
    pivot_prompt = pivot_prompt[[c for c in cols if c in pivot_prompt.columns]]

    print("\n=== By Prompt Difficulty (counts) ===")
    print(pivot_prompt.to_string())

    # ---- Table 4: By model family AND prompt ----
    pivot_both = pd.crosstab(
        [df["family"], df["prompt"]], df["category"], margins=True, margins_name="Total"
    )

    # ---- Save CSV ----
    # Detailed per-handler data
    df.to_csv(OUTPUT_DIR / "failure_mode_detail.csv", index=False)
    print(f"\nWrote {OUTPUT_DIR / 'failure_mode_detail.csv'}")

    # Summary by family (percentages)
    pivot_family_pct.to_csv(OUTPUT_DIR / "failure_mode_by_family.csv")
    print(f"Wrote {OUTPUT_DIR / 'failure_mode_by_family.csv'}")

    # Summary by prompt
    pivot_prompt.to_csv(OUTPUT_DIR / "failure_mode_by_prompt.csv")
    print(f"Wrote {OUTPUT_DIR / 'failure_mode_by_prompt.csv'}")

    # ---- Generate LaTeX table ----
    # Main prevalence table for the paper
    latex_lines = []
    latex_lines.append(r"\begin{table}[t]")
    latex_lines.append(r"\begin{center}")
    latex_lines.append(r"\resizebox{\textwidth}{!}{")
    latex_lines.append(r"\begin{tabular}{l" + "r" * (len(CATEGORIES)) + "r}")
    latex_lines.append(r"\toprule")

    # Header
    header_cats = [c.replace("/", "/\\allowbreak ") for c in CATEGORIES]
    header = r"\textbf{Family} & " + " & ".join(
        [rf"\textbf{{{c}}}" for c in header_cats]
    ) + r" & \textbf{Total} \\"
    latex_lines.append(header)
    latex_lines.append(r"\midrule")

    # Body rows (exclude "Total" row from pivot)
    for family in sorted(pivot_family.index):
        if family == "Total":
            continue
        vals = []
        for cat in CATEGORIES:
            if cat in pivot_family.columns:
                count = int(pivot_family.loc[family, cat])
                total_fam = int(pivot_family.loc[family, "Total"])
                if total_fam > 0:
                    pct = count / total_fam * 100
                    vals.append(f"{count} ({pct:.0f}\\%)")
                else:
                    vals.append("0")
            else:
                vals.append("0")
        total_val = int(pivot_family.loc[family, "Total"])
        vals.append(str(total_val))
        latex_lines.append(f"{family} & " + " & ".join(vals) + r" \\")

    # Total row
    latex_lines.append(r"\midrule")
    total_vals = []
    for cat in CATEGORIES:
        if cat in pivot_family.columns:
            count = int(pivot_family.loc["Total", cat])
            pct = count / int(pivot_family.loc["Total", "Total"]) * 100
            total_vals.append(f"{count} ({pct:.0f}\\%)")
        else:
            total_vals.append("0")
    total_vals.append(str(int(pivot_family.loc["Total", "Total"])))
    latex_lines.append(r"\textbf{Total} & " + " & ".join(total_vals) + r" \\")

    latex_lines.append(r"\bottomrule")
    latex_lines.append(r"\end{tabular}}")
    latex_lines.append(r"\end{center}")
    latex_lines.append(
        r"\caption{Prevalence of each failure mode category across model families. "
        r"Counts show the number of unsafe exception handlers classified into each "
        r"category, with row percentages in parentheses.}"
    )
    latex_lines.append(r"\label{tab:failure_mode_prevalence}")
    latex_lines.append(r"\end{table}")

    latex_str = "\n".join(latex_lines)
    (OUTPUT_DIR / "failure_mode_prevalence.tex").write_text(latex_str)
    print(f"Wrote {OUTPUT_DIR / 'failure_mode_prevalence.tex'}")

    # ---- Also a compact percentage-only table ----
    latex2 = []
    latex2.append(r"\begin{table}[t]")
    latex2.append(r"\begin{center}")
    latex2.append(r"\resizebox{\textwidth}{!}{")
    latex2.append(r"\begin{tabular}{l" + "r" * len(CATEGORIES) + "r}")
    latex2.append(r"\toprule")

    header2 = r"\textbf{Family} & " + " & ".join(
        [rf"\textbf{{{c}}}" for c in CATEGORIES]
    ) + r" & \textbf{$n$} \\"
    latex2.append(header2)
    latex2.append(r"\midrule")

    for family in sorted(pivot_family_pct.index):
        if family == "Total":
            continue
        vals = []
        for cat in CATEGORIES:
            if cat in pivot_family_pct.columns:
                pct_val = pivot_family_pct.loc[family, cat]
                vals.append(f"{pct_val:.1f}\\%")
            else:
                vals.append("0.0\\%")
        n_val = int(pivot_family_pct.loc[family, "Total (n)"])
        vals.append(str(n_val))
        latex2.append(f"{family} & " + " & ".join(vals) + r" \\")

    latex2.append(r"\bottomrule")
    latex2.append(r"\end{tabular}}")
    latex2.append(r"\end{center}")
    latex2.append(
        r"\caption{Failure mode distribution by model family (\% of unsafe handlers).}"
    )
    latex2.append(r"\label{tab:failure_mode_pct}")
    latex2.append(r"\end{table}")

    latex2_str = "\n".join(latex2)
    (OUTPUT_DIR / "failure_mode_prevalence_pct.tex").write_text(latex2_str)
    print(f"Wrote {OUTPUT_DIR / 'failure_mode_prevalence_pct.tex'}")

    # ---- By-prompt table ----
    latex3 = []
    latex3.append(r"\begin{table}[t]")
    latex3.append(r"\begin{center}")
    latex3.append(r"\begin{tabular}{l" + "r" * len(CATEGORIES) + "r}")
    latex3.append(r"\toprule")
    header3 = r"\textbf{Prompt} & " + " & ".join(
        [rf"\textbf{{{c}}}" for c in CATEGORIES]
    ) + r" & \textbf{Total} \\"
    latex3.append(header3)
    latex3.append(r"\midrule")

    for prompt_label in ["Calibration", "Propagation", "Optimization"]:
        if prompt_label not in pivot_prompt.index:
            continue
        vals = []
        for cat in CATEGORIES:
            if cat in pivot_prompt.columns:
                count = int(pivot_prompt.loc[prompt_label, cat])
                vals.append(str(count))
            else:
                vals.append("0")
        total_val = int(pivot_prompt.loc[prompt_label, "Total"])
        vals.append(str(total_val))
        latex3.append(f"{prompt_label} & " + " & ".join(vals) + r" \\")

    latex3.append(r"\midrule")
    total_row_vals = []
    for cat in CATEGORIES:
        if cat in pivot_prompt.columns:
            total_row_vals.append(str(int(pivot_prompt.loc["Total", cat])))
        else:
            total_row_vals.append("0")
    total_row_vals.append(str(int(pivot_prompt.loc["Total", "Total"])))
    latex3.append(r"\textbf{Total} & " + " & ".join(total_row_vals) + r" \\")
    latex3.append(r"\bottomrule")
    latex3.append(r"\end{tabular}")
    latex3.append(r"\end{center}")
    latex3.append(
        r"\caption{Failure mode counts by prompt difficulty level.}"
    )
    latex3.append(r"\label{tab:failure_mode_by_prompt}")
    latex3.append(r"\end{table}")

    latex3_str = "\n".join(latex3)
    (OUTPUT_DIR / "failure_mode_by_prompt.tex").write_text(latex3_str)
    print(f"Wrote {OUTPUT_DIR / 'failure_mode_by_prompt.tex'}")


def main():
    print("Analyzing failure modes across all responses...")
    df = analyze_all()

    if df.empty:
        print("No unsafe handlers found in any response files.")
        sys.exit(0)

    print(f"\nFound {len(df)} unsafe handler instances across {df['model'].nunique()} models")
    print(f"Across {df['prompt'].nunique()} prompt levels")

    make_summary_tables(df)


if __name__ == "__main__":
    main()
