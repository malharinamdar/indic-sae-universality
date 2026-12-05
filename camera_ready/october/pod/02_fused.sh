#!/usr/bin/env bash
# All-layer x 3-pooling probes for every model on every corpus (+ layer-3 SAE pooling for
# models whose SAE exists). Run after a SAE wave finishes.
#   bash /workspace/kit/02_fused.sh wave1     (then later)   bash /workspace/kit/02_fused.sh wave2
set -uo pipefail
source /workspace/kit/common.sh
cd $CODE
F=$SAE_CKPT_DIR/fused
WAVE=${1:-wave1}
arch() { for a in l6e64 l12e512 l7e1024; do echo -n "$1_$a random_$1_${a}_a random_$1_${a}_b random_$1_${a}_c "; done; }
if [ "$WAVE" = wave1 ]; then
  D="c d e nga"
  for L in hindi marathi bengali; do
    eval "M_$L=\"${L}_54M random_$L random_${L}_b $(for d in $D; do echo -n "random_${L}_$d "; done)$(arch $L)\""
  done
  M_hindi="$M_hindi hindi_tr"; M_bengali="$M_bengali bengali_tr"     # cross-probe: TR model on 4o text
  M_hitr="hindi_tr random_hindi_tr_a random_hindi_tr_b random_hindi_tr_c random_hindi_tr_nga hindi_54M random_hindi"
  M_bntr="bengali_tr random_bengali_tr_a random_bengali_tr_b random_bengali_tr_c random_bengali_tr_nga bengali_54M random_bengali"
else
  D="f g h i j ngb ngc"
  for L in hindi marathi bengali; do eval "M_$L=\"$(for d in $D; do echo -n "random_${L}_$d "; done)\""; done
  M_hitr=""; M_bntr=""
fi
NG=$(nvidia-smi -L | wc -l)
run() { [ -n "$4" ] && CUDA_VISIBLE_DEVICES=$(($1 % NG)) python probe_fused.py --corpus-model $2 --shuffle-seed $3 \
        --models $4 --out-dir $F --sae-dir $SAE_CKPT_DIR --skip-existing > $W/logs/fused_${WAVE}_$2.log 2>&1; }
run 0 hindi_54M 101 "$M_hindi" & run 1 marathi_54M 202 "$M_marathi" & run 2 bengali_54M 303 "$M_bengali" & wait
run 0 hindi_tr 111 "$M_hitr" & run 1 bengali_tr 313 "$M_bntr" & wait
grep -h "\[fused\]" $W/logs/fused_${WAVE}_*.log | tail -n 60
