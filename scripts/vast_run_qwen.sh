#!/usr/bin/env bash
# vast_run_qwen.sh — runs the Silent Killers Qwen + QwQ benchmark on Vast AI
#
# Executed ON the remote GPU instance. Runs models sequentially to manage VRAM.
# Small models (7B, 14B) run without quantization; larger ones use 4-bit.
set -euo pipefail

echo "=== Silent Killers Qwen Benchmark ==="
echo "Started: $(date)"

# --- Setup ---
export HF_TOKEN="${HF_TOKEN}"
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq && apt-get install -y -qq git > /dev/null 2>&1

pip install -q torch transformers accelerate bitsandbytes \
    pandas numpy matplotlib pyyaml python-dotenv

cd /workspace
git clone https://x-access-token:${GH_TOKEN}@github.com/kilojoules/silent-killers.git
cd silent-killers
pip install -e . -q

# --- Run experiments for each model sequentially ---
for model_alias in qwen_7b qwen_14b qwen_32b qwen_72b qwq_32b; do
    echo ""
    echo "=== Running ${model_alias} ==="
    python scripts/run_experiments.py \
        --models-config models_qwen.yaml \
        --model-alias "${model_alias}" \
        --seeds 20 || echo "WARNING: ${model_alias} failed, continuing..."
done

# --- Process metrics ---
echo ""
echo "=== Processing metrics ==="
for prompt_dir in data/calibration_prompt data/propagation_prompt data/optimization_prompt; do
    echo "Processing $prompt_dir ..."
    python scripts/process_files.py --base-dir "$prompt_dir" --strict
done

# --- Print summary ---
echo ""
echo "=== Results Summary ==="
python -c "
import csv
from pathlib import Path

for prompt_dir in ['calibration_prompt', 'propagation_prompt', 'optimization_prompt']:
    csv_path = Path('data') / prompt_dir / 'llm_code_metrics.csv'
    if not csv_path.exists():
        print(f'{prompt_dir}: no metrics file')
        continue
    print(f'\n--- {prompt_dir} ---')
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    qwen_rows = [r for r in rows if r['model'].startswith('qwen_') or r['model'].startswith('qwq_')]
    for model in ['qwen_7b', 'qwen_14b', 'qwen_32b', 'qwen_72b', 'qwq_32b']:
        model_rows = [r for r in qwen_rows if r['model'] == model]
        if not model_rows:
            print(f'  {model}: no data')
            continue
        n = len(model_rows)
        bad_rates = [float(r.get('bad_exception_rate', 0)) for r in model_rows]
        mean_bad = sum(bad_rates) / len(bad_rates) if bad_rates else 0
        print(f'  {model}: {n} responses, mean_bad_rate={mean_bad:.2f}')
"

echo ""
echo "=== Done ==="
echo "Finished: $(date)"
