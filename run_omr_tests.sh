#!/bin/bash
# OMR tests 1-5 on V17 (swim vigor, turn direction, pretectum coding, one-eye, lesions).
# Usage: bash run_omr_tests.sh box     -> V17 with its own learned stimulus input
#        bash run_omr_tests.sh a88W    -> V17 driven by the trained retina (experimental)
set -e; cd "$(dirname "$0")"; . config/v17.env
SRC=${1:-box}
python -W ignore scripts/warp/make_retina_current.py $SRC
RETCUR=$VZ_WORK/warp/retina_v17/cur_$SRC.npz PART=all OTAG=omr_$SRC python -W ignore scripts/warp/v17_omr_tests.py | grep -E "RESULT|Error"
echo "saved: $VZ_WORK/warp/a89/omr_${SRC}_result.json"
