#!/usr/bin/env bash
# The whole loop from new demos to a model on the drone, run from this Mac:
#
#   ./il.sh import                      # imitation_data/trial_* -> il_dataset/trial_<next>
#   ./il.sh push                        # code + new demos to Neuronic, extend the image cache
#   ./il.sh train <tag> [sweep file]    # one GPU per variant (default sweeps/default.txt)
#   ./il.sh status <tag>                # per-run progress
#   ./il.sh results <tag>               # leaderboard + which checkpoints to fly
#   ./il.sh fetch <tag>                 # copy the picks here and dry-run each one
#   ./il.sh flights                     # physical eval: every flight, grouped by model
#
# Needs the shared ssh connection to Neuronic: run `ssh -fN neuronic` once
# (password + Duo) if a command says it can't connect.
set -euo pipefail
cd "$(dirname "$0")"

REMOTE=neuronic
REMOTE_DIR=mae345_il/FinalProject
PY="${PY:-/opt/homebrew/Caskroom/miniforge/base/envs/mae345-il/bin/python}"
CODE=(policy.py train_policy.py dataloader.py obs_cache.py feat_cache.py defm_encoder.py
      evaluate_policy.py recolor_eval.py sweep.py sweep.slurm train_il.slurm)

die() { echo "il.sh: $*" >&2; exit 1; }
remote() { ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_DIR && $*"; }
check_link() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" true 2>/dev/null ||
    die "can't reach $REMOTE; run \`ssh -fN $REMOTE\` (password + Duo) and retry"
}

cmd_import() {
  # Copy each new demo after the existing ones, as the course README does,
  # and remember where it came from so it is never imported twice.
  local manifest=il_dataset/IMPORTED.txt
  touch "$manifest"
  local next
  next=$(find il_dataset -maxdepth 1 -name 'trial_*' | sed 's/.*trial_//' | sort -n | tail -1)
  next=$((10#${next:-0} + 1))
  local n=0
  for d in imitation_data/trial_*; do
    [ -d "$d" ] || continue
    local id
    id="$(basename "$d") $(stat -f %m "$d/data_log.json" 2>/dev/null || echo missing)"
    grep -qxF "$id" "$manifest" && continue
    [ -f "$d/data_log.json" ] && [ -f "$d/metadata.json" ] && [ -d "$d/images" ] ||
      die "$d is incomplete (needs data_log.json, metadata.json, images/)"
    local dest
    dest=$(printf 'il_dataset/trial_%02d' "$next")
    cp -R "$d" "$dest"
    echo "$id" >> "$manifest"
    echo "  $d -> $dest"
    next=$((next + 1)); n=$((n + 1))
  done
  echo "Imported $n new demo(s). Next: ./il.sh push"
}

cmd_push() {
  check_link
  # Sweeps read il_dataset/ live, so changing it under a queued or running sweep
  # makes its runs read a different dataset (and crash). Wait for them to finish.
  if ssh -o BatchMode=yes "$REMOTE" 'squeue --me -h -o %j' | grep -q '^sw-'; then
    die "a sweep is queued or running on $REMOTE; push after it finishes (./il.sh status <tag>)"
  fi
  echo "== code"
  rsync -a -e "ssh -o BatchMode=yes" "${CODE[@]}" sweeps "$REMOTE:$REMOTE_DIR/"
  echo "== demos (logs for all trials)"
  rsync -a --exclude IMPORTED.txt --exclude images/ -e "ssh -o BatchMode=yes" il_dataset/ "$REMOTE:$REMOTE_DIR/il_dataset/"
  echo "== images for trials not yet cached, in chunks so home quota never has to hold all of them"
  local cached pending=() t n
  cached=$(remote "python3 -c \"import json,glob; print(' '.join(sorted({k.split('/')[0] for f in glob.glob('cache_il/il_dataset_crop*/index.json') for k in json.load(open(f))})))\"")
  for t in il_dataset/trial_*; do
    [ -d "$t/images" ] || continue
    n=$((10#${t##*_}))
    [[ " $cached " == *" $n "* ]] && continue
    pending+=("$t")
  done
  local i=0
  while [ "$i" -lt "${#pending[@]}" ]; do
    local chunk=("${pending[@]:i:6}")
    for t in "${chunk[@]}"; do
      remote "mkdir -p $REMOTE_DIR/$t"
      rsync -a -e "ssh -o BatchMode=yes" "$t/images" "$REMOTE:$REMOTE_DIR/$t/"
    done
    echo "== caching ${#chunk[@]} trial(s)"
    remote "srun --partition=all --cpus-per-task=8 --mem=16G --time=00:45:00 --job-name=il-cache \
            bash -c 'PYTHONNOUSERSITE=0 /n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python obs_cache.py --append'"
    remote "rm -rf $(printf '%s ' "${chunk[@]/%/\/images}")"
    i=$((i + 6))
  done
  [ "${#pending[@]}" = 0 ] && echo "image cache already has every trial"
  remote "df -h ~ | tail -1 | awk '{print \"home quota: \" \$4 \" free\"}'"
}

cmd_train() {
  local tag=${1:?usage: il.sh train <tag> [sweep file]} file=${2:-sweeps/default.txt}
  [ -f "$file" ] || die "no sweep file $file"
  check_link
  rsync -a -e "ssh -o BatchMode=yes" "${CODE[@]}" sweeps "$REMOTE:$REMOTE_DIR/"
  rsync -a -e "ssh -o BatchMode=yes" "$file" "$REMOTE:$REMOTE_DIR/$file"
  remote "PYTHONNOUSERSITE=0 /n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python sweep.py submit $file --tag $tag"
  echo "Watch with: ./il.sh status $tag"
}

cmd_status()  { check_link; remote "PYTHONNOUSERSITE=0 /n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python sweep.py status --tag ${1:?usage: il.sh status <tag>}"; }

cmd_results() {
  local tag=${1:?usage: il.sh results <tag>}
  check_link
  remote "PYTHONNOUSERSITE=0 /n/fs/irom-yanbo/miniconda3/envs/cos568/bin/python sweep.py collect --tag $tag"
}

cmd_fetch() {
  local tag=${1:?usage: il.sh fetch <tag>}
  check_link
  mkdir -p "results/$tag"
  rsync -a -e "ssh -o BatchMode=yes" "$REMOTE:$REMOTE_DIR/results/$tag/leaderboard.md" \
        "$REMOTE:$REMOTE_DIR/results/$tag/leaderboard.json" "results/$tag/" ||
    die "no leaderboard yet; run ./il.sh results $tag first"
  local picks
  picks=$("$PY" -c "import json; print('\n'.join(json.load(open('results/$tag/leaderboard.json'))['picks']))")
  for p in $picks; do
    rsync -a -e "ssh -o BatchMode=yes" "$REMOTE:$REMOTE_DIR/$p" "$REMOTE:$REMOTE_DIR/${p%.pt}.history.json" "results/$tag/"
    echo "== $p"
    "$PY" fly_policy.py --dry-run --model "results/$tag/$(basename "$p")" 2>&1 | tail -1
  done
  echo
  echo "Fly each with: python fly_policy.py --model results/$tag/<name>.pt"
  echo "Then compare them with: ./il.sh flights"
}

cmd_flights() { "$PY" compare_flights.py "$@"; }

case "${1:-}" in
  import|push|train|status|results|fetch|flights) c=$1; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
