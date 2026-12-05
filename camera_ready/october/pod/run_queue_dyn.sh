#!/usr/bin/env bash
# Dynamic queue: every slot claims the next unclaimed model (atomic mkdir), so extra slots
# can join later by running the same command again with the same job file.
#   bash run_queue_dyn.sh /workspace/kit/jobs_wave2.txt <slots>
source /workspace/kit/common.sh
JOBS=$1; S=${2:-1}; NG=$(nvidia-smi -L | wc -l); CL=$W/logs/claims; mkdir -p $CL
mapfile -t L < <(grep -v '^[[:space:]]*#' "$JOBS" | awk 'NF{print $1}')
echo "[dynqueue] +$S slot(s) on $(basename $JOBS)  $(date +%H:%M)"
for s in $(seq 0 $((S-1))); do
  ( for m in "${L[@]}"; do
      mkdir $CL/$m 2>/dev/null || continue
      CUDA_VISIBLE_DEVICES=$((s % NG)) bash $KIT/run_model.sh "$m" > $W/logs/job_${m}.log 2>&1 \
        && echo "[ok]   $m  $(date +%H:%M)" || { echo "[FAIL] $m  $(date +%H:%M)"; echo "$m" >> $W/logs/FAILED.txt; }
    done ) &
done
wait
echo "[dynqueue] slot group done $(date +%H:%M)"
