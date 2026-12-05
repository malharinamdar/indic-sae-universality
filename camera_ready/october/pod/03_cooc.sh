#!/usr/bin/env bash
# Count-model (no network) concept RSMs for all five corpora; CPU only, 2 at a time
# (small pods have ~9 vCPU), ~5-10 min each.
source /workspace/kit/common.sh
cd $CODE
run() { CUDA_VISIBLE_DEVICES= python corpus_cooc.py --corpus-model $1 --shuffle-seed $2 \
          --out-dir $SAE_CKPT_DIR/cooc > $W/logs/cooc_$1.log 2>&1; }
run hindi_54M 101 & run marathi_54M 202 & wait
run bengali_54M 303 & run hindi_tr 111 & wait
run bengali_tr 313
tail -n 1 $W/logs/cooc_*.log
