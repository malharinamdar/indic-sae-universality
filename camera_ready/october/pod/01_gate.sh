#!/usr/bin/env bash
# Validation gate (~10-15 min). Every line must say PASS before wave 1.
#   bash /workspace/kit/01_gate.sh 2>&1 | tee /workspace/logs/gate.log
set -uo pipefail
source /workspace/kit/common.sh
cd $CODE
python validate.py v1
G=$SAE_CKPT_DIR/fused_gate
NG=$(nvidia-smi -L | wc -l)
CUDA_VISIBLE_DEVICES=0 python probe_fused.py --corpus-model hindi_54M   --shuffle-seed 101 --models hindi_54M random_hindi     --out-dir $G > $W/logs/gate_hi.log 2>&1 &
CUDA_VISIBLE_DEVICES=$((1 % NG)) python probe_fused.py --corpus-model marathi_54M --shuffle-seed 202 --models marathi_54M random_marathi --out-dir $G > $W/logs/gate_mr.log 2>&1 &
CUDA_VISIBLE_DEVICES=$((2 % NG)) python probe_fused.py --corpus-model bengali_54M --shuffle-seed 303 --models bengali_54M random_bengali --out-dir $G > $W/logs/gate_bn.log 2>&1 &
wait
tail -n 3 $W/logs/gate_hi.log $W/logs/gate_mr.log $W/logs/gate_bn.log
python validate.py fused $G
