#!/usr/bin/env bash
# The whole protocol v2 on ONE GPU (e.g. a rented RTX 4090 or A100): the stages of pipeline.py, in the same
# order and with the same rules as kaggle_run.py (a finished run of the current code is skipped, a finished run
# of other code is moved to results/stale/ and run again, no training before the selection is complete).
# Stop it at any time and start it again: it continues where it stopped.
#
#   export PANDERM_CKPT=/path/outside/this/repository/panderm_bb_data6_checkpoint-499.pth
#   bash run_all.sh [data/HAM10000] [data/ISIC2019] [data/PH2] [data/Derm7pt]
#
# The four folders are checked against datasets.json before anything runs. PYTHON=<interpreter> chooses the
# interpreter (default: python). Results: results/ ; the files to commit: results_release/ (see the README).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
HAM=${1:-data/HAM10000}
ISIC=${2:-data/ISIC2019}
PH2=${3:-data/PH2}
D7=${4:-data/Derm7pt}
: "${PANDERM_CKPT:?set PANDERM_CKPT to the local PanDerm_Base checkpoint (README 3.1); it is never downloaded or copied}"

STAGES="test select diffusion full budget seeds sensitivity analyze"
for stage in $STAGES; do
  "$PY" pipeline.py --stage "$stage" --gpus 1 --ham-dir "$HAM" --isic2019-dir "$ISIC" --ph2-dir "$PH2" \
      --derm7pt-dir "$D7" --cache-dir cache --results results
done
echo "All stages complete. results_release/ is ready: git add results_release && git commit && git tag v2-results"
