#!/bin/bash
# run_targeted_seeds.sh — Extra seeds for models with widest CIs
# Budget: ~$20 | Runtime: ~2-4 hours
#
# Runs seeds 21-40 for 8 models where the current 20-seed CIs are widest
# and the contrasts matter most for claims in the paper.
#
# The run_experiments.py script skips existing response files, so running
# with --seeds 40 will only generate the missing seeds 21-40.

set -e

echo "=== TARGETED SEEDS: 20 extra seeds for 8 ambiguous-CI models ==="
python scripts/run_experiments.py \
    --models-config models_targeted_seeds.yaml \
    --seeds 40

echo ""
echo "=== Done! Re-run process_files.py to update metrics CSVs ==="
