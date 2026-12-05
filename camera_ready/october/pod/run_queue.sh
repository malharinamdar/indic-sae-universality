#!/usr/bin/env bash
# Run a job list (one model name per line, # comments ok) in S parallel slots; slot s uses
# GPU s % (number of GPUs), so several slots can share one GPU (the jobs are mostly
# CPU / disk bound). A failed job is logged and skipped.
#   bash run_queue.sh jobs_wave1.txt 3
source /workspace/kit/common.sh
JOBS=$1; S=${2:-3}; NG=$(nvidia-smi -L | wc -l)
mapfile -t L < <(grep -v '^[[:space:]]*#' "$JOBS" | awk 'NF{print $1}')
echo "[queue] ${#L[@]} jobs, $S slots on $NG GPU(s)  $(date)"
for s in $(seq 0 $((S-1))); do
  ( for ((i=s; i<${#L[@]}; i+=S)); do
      m=${L[$i]}; g=$((s % NG))
      CUDA_VISIBLE_DEVICES=$g bash $KIT/run_model.sh "$m" > $W/logs/job_${m}.log 2>&1 \
        && echo "[ok]   $m  $(date +%H:%M)" || { echo "[FAIL] $m  $(date +%H:%M)"; echo "$m" >> $W/logs/FAILED.txt; }
    done ) &
done
wait
echo "[queue] finished $JOBS  $(date)"
