# Silent Killers
### Error Suppression in LLM-Generated Code for Scientific Computing

> Supplementary material for COLM 2026 submission.
> This repository contains all data, analysis scripts, and the
> open-source auditing tool needed to reproduce every figure, table,
> and statistic reported in the paper.

---

## Repository layout

```
repo-root/
├─ src/silent_killers/
│    ├─ metrics_definitions.py     # AST visitors & code metrics
│    ├─ llm_api.py                 # LLM provider interfaces
│    └─ cli/audit.py               # CLI entry point
│
├─ scripts/
│    ├─ run_experiments.py         # Step 1: call LLM APIs, save responses
│    ├─ process_files.py           # Step 2: parse responses → per-file CSVs
│    ├─ post_processing.py         # Step 3: aggregate CSVs → summary tables & plots
│    ├─ generate_figures.py        # Step 4: paper figures (heatmap, scatter) & LaTeX tables
│    └─ analyze_failure_modes.py   # Step 5: failure-mode taxonomy (Table 5/6)
│
├─ data/
│    ├─ propagation_prompt/        # Generation task (Easy) — 25 model subdirs
│    ├─ calibration_prompt/        # Refactoring task (Medium)
│    ├─ optimization_prompt/       # Diagnosis task (Hard)
│    ├─ propagation_prompt_ablation/   # Prompt ablation (§4.4)
│    ├─ optimization_prompt_ablation/  # Prompt ablation (§4.4)
│    └─ biopython_prompt/          # Cross-domain generalization (§4.6)
│
├─ plots/                          # Generated summary plots & CSVs
├─ figures/                        # Paper-ready PDF figures (after Step 4)
├─ tables/                         # Paper-ready LaTeX tables (after Steps 4–5)
├─ models.yaml                     # Model configurations
└─ tests/
```

---

## Quick start: install the auditing tool

```bash
pip install silent-killers

# Audit a file for unsafe exception handling
silent-killers-audit your_file.py

# Strict mode: flag ANY handler without re-raise
silent-killers-audit --strict your_file.py
```

---

## Reproducing the paper results

All results can be reproduced from the raw LLM response files included
in `data/`. The full pipeline has five steps; steps 2–5 require only
the data already in this repository (no API keys needed).

### Prerequisites

```bash
git clone https://github.com/anonymous/silent-killers.git
cd silent-killers
pip install -e ".[dev]"
pip install scipy seaborn    # for figure generation
```

### Step 1: Collect LLM responses (optional — data already included)

> Requires API keys in `.env` for each provider. All 1,500 responses
> (25 models × 3 tasks × 20 seeds) are already saved in `data/`.

```bash
# Run all models on all prompts (20 seeds each)
python scripts/run_experiments.py --seeds 20

# Or a single model
python scripts/run_experiments.py --model-alias claude4_sonnet --seeds 20
```

### Step 2: Parse responses into per-file metrics

Extracts Python code blocks from each response and computes AST-based
metrics (exception handler counts, unsafe handler classification).

```bash
# Default mode (broad catch + no re-raise)
for d in data/propagation_prompt data/calibration_prompt data/optimization_prompt; do
    python scripts/process_files.py --base-dir "$d"
done

# Strict mode (any handler without re-raise)
for d in data/propagation_prompt data/calibration_prompt data/optimization_prompt; do
    python scripts/process_files.py --base-dir "$d" --strict
done
```

Outputs: `data/*/llm_code_metrics.csv` and `data/*/llm_response_metrics.csv`

### Step 3: Aggregate into summary tables and exploratory plots

```bash
python scripts/post_processing.py --root data
```

Outputs:
- `plots/summary_by_model.csv` — per-model, per-difficulty aggregates (Table 3 source)
- `plots/summary_by_difficulty.csv` — marginal difficulty-level summaries
- `plots/grid_*.png`, `plots/boxplot_*.png`, `plots/bar_*.png` — exploratory plots

### Step 4: Generate paper figures and LaTeX tables

```bash
python scripts/generate_figures.py
```

Outputs:
- `figures/heatmap_bad_rate.pdf` — Main results heatmap (Figure 1 in paper)
- `figures/prevalence_vs_unsafe.pdf` — Handler prevalence vs. unsafe rate scatter (Figure 1)
- `tables/ci_table.tex` — Wilson confidence intervals (Table 3)
- `tables/handler_prevalence.tex` — Handler prevalence (Table 7)
- `tables/parse_success.tex` — Parse success rates (Table 8)

### Step 5: Failure-mode taxonomy analysis

```bash
python scripts/analyze_failure_modes.py
```

Outputs:
- `tables/failure_mode_prevalence.tex` — Failure modes by family (Table 6)
- `tables/failure_mode_by_prompt.tex` — Failure modes by task
- `tables/failure_mode_detail.csv` — Per-handler classification detail

---

## Prompt ablation and robustness experiments

### Prompt ablation (§4.4)

The `_ablation` directories contain responses from prompts with an
explicit re-raise instruction appended. Process them the same way:

```bash
for d in data/propagation_prompt_ablation data/optimization_prompt_ablation; do
    python scripts/process_files.py --base-dir "$d"
done
```

### Temperature control (§4.6)

Qwen3.5-9B was run at T=0 and T=0.7 (10 seeds each). The data is in
`data/*/qwen3.5_9b_temp0/` and `data/*/qwen3.5_9b_temp07/`.

### Cross-domain generalization (§4.6)

BioPython task responses (4 models, 10 seeds) are in `data/biopython_prompt/`.

---

## Model configurations

All model aliases, API provider mappings, and configuration are in
`models.yaml`. Provider implementations are in `src/silent_killers/llm_api.py`.

| Category | Models | Count |
|----------|--------|-------|
| OpenAI (non-reasoning) | GPT-4o, GPT-4o-mini, GPT-4.1, GPT-4.1-mini | 4 |
| OpenAI (reasoning) | o3-mini, o4-mini | 2 |
| Anthropic | Claude Sonnet 4, Haiku 4.5, Opus 4 | 3 |
| Google | Gemini 2.5 Flash/Pro, 3 Flash/Pro, 3.1 Pro | 5 |
| DeepSeek | V3, R1 | 2 |
| Open-weight (Llama/Mistral) | Llama 1B/3B/8B/4-Maverick, Mixtral-8x7B, Mistral-Small-24B | 6 |
| Open-weight (Qwen) | Qwen2.5-7B, Qwen3.5-9B, Qwen3-235B-Thinking | 3 |

---

## Auditing tool details

### Default vs. strict mode

- **Default mode** — flags (a) bare `except:` and (b) broad catches
  (`except Exception` / `except BaseException`) without `raise`.
- **Strict mode** (`--strict`) — flags *any* handler without `raise`,
  regardless of exception type.

The paper uses default mode for the primary analysis and shows strict
mode results in Figure 1 (right panel).

### Pre-commit hook

```yaml
- repo: https://github.com/anonymous/silent-killers
  rev: v0.1.7
  hooks:
    - id: silent-killers-audit          # default mode
    - id: silent-killers-audit-strict   # strict mode
```

### Library usage

```python
from silent_killers.metrics_definitions import code_metrics

code = "try:\n    1/0\nexcept Exception:\n    pass"
for m in code_metrics(code, strict=True):
    print(m.name, m.value)
```

---

## Running tests

```bash
pytest
```

---

## License

MIT License. See `LICENSE`.

```bibtex
@misc{Anonymous2025SilentKillers,
  title  = {Silent Killers: Error Suppression in LLM-Generated Code
            for Scientific Computing},
  author = {Anonymous},
  year   = {2025},
  url    = {https://github.com/anonymous/silent-killers}
}
```
