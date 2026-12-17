#!/bin/bash
# Reproduce V17 stimulus responses on held-out fish MF71 (expected: median r = 0.685, mean rate ~10 Hz).
# Usage: bash run_eval_v17.sh [NSEED=6]
set -e; cd "$(dirname "$0")"; . config/v17.env
EVAL=1 NSEED=${1:-6} python -W ignore scripts/warp/snn_curves_ret.py v17_eval 0 | grep -E "EVAL|Error"
echo "saved: $VZ_WORK/warp/retina_v17/v17_eval_eval.json"
