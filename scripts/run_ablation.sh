#!/bin/bash
# run_ablation.sh — Prompt-sensitivity ablation experiment
# Budget: ~$15-20 | Runtime: ~1-2 hours
#
# Tests whether adding "re-raise all exceptions; do not silently suppress errors"
# to the prompt changes model behavior. Uses easy + hard prompts only (the two
# extremes) with 10 seeds across 6 key models.
#
# Models chosen to span the behavioral range:
#   - Claude Sonnet 4: 1.00 on easy (worst offender)
#   - GPT-4.1: 0.00 easy / 1.00 hard (clean-then-collapse)
#   - o3-mini: 0.00 everywhere (control — should stay clean)
#   - Qwen3.5-9B: 0.59 easy (open-weight offender)
#   - Llama 3.1 8B: 0.00 easy/medium (open-weight clean control)
#   - DeepSeek V3: 0.50 easy (intermediate)

set -e

echo "=== ABLATION: Easy prompt (propagation) with re-raise instruction ==="
python scripts/run_experiments.py \
    --prompts-dir data \
    --models-config models_ablation.yaml \
    --seeds 10

echo ""
echo "=== Done! Compare results in: ==="
echo "  Original:  data/propagation_prompt/<model>/"
echo "  Ablation:  data/propagation_prompt_ablation/<model>/"
echo "  Original:  data/optimization_prompt/<model>/"
echo "  Ablation:  data/optimization_prompt_ablation/<model>/"
echo ""
echo "Run 'python scripts/process_files.py' on both to generate metrics CSVs."
