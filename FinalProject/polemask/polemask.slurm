#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=polemask
# Usage:
#   sbatch polemask.slurm pilot --out DIR [model flags]
#   sbatch --array=0-15%20 polemask.slurm shard --num-shards 16 [model flags]
#   sbatch --gres=none polemask.slurm merge --num-shards 16
set -euo pipefail
cd ~/mae345_il/FinalProject/polemask

# compute nodes are offline: weights were fetched to our own HF_HOME on the login node
export PYTHONNOUSERSITE=0
export HF_HOME=/n/fs/omnidata/jb7936/mae345_polemask/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python

cmd=$1; shift
extra=()
if [ "$cmd" = shard ]; then extra=(--shard "$SLURM_ARRAY_TASK_ID"); fi
echo "node $(hostname) cmd $cmd ${extra[*]} $*"
exec $PY polemask.py "$cmd" "${extra[@]}" "$@"
