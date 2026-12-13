#!/bin/bash
#SBATCH --job-name=mae345-il
#SBATCH --partition=all
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out

# Usage: sbatch [--job-name=...] train_il.slurm <train_policy.py args...>
set -euo pipefail
cd ~/mae345_il/FinalProject

# user-site holds opencv-python-headless; torch hub cache must be writable
export PYTHONNOUSERSITE=0
export TORCH_HOME=$HOME/.cache/torch
export HF_HOME=/n/fs/omnidata/utilities/cache/huggingface

PY=/n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python
$PY -c "import torch; print('device:', torch.cuda.get_device_name(0))"
exec $PY train_policy.py --num-workers 8 "$@"
