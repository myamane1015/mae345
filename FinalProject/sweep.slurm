#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Submitted by sweep.py as an array job: one array task = one line of the
# sweep file. sweep.py passes SWEEP_FILE, SWEEP_TAG and the log path.
set -euo pipefail
cd ~/mae345_il/FinalProject

# user-site holds opencv-python-headless; torch hub cache must be writable
export PYTHONNOUSERSITE=0
export TORCH_HOME=$HOME/.cache/torch
export HF_HOME=/n/fs/omnidata/utilities/cache/huggingface
PY=/n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python

line=$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$SWEEP_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
name=$(echo "$line" | awk '{print $1}')
flags=$(echo "$line" | cut -s -d' ' -f2- | xargs)
echo "run $name: $flags (array task $SLURM_ARRAY_TASK_ID, node $(hostname))"
$PY -c "import torch; print('device:', torch.cuda.get_device_name(0))"
# shellcheck disable=SC2086
exec $PY train_policy.py --num-workers 8 $flags --out "results/$SWEEP_TAG/$name.pt"
