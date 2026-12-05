#!/usr/bin/env bash
# Full SAE pipeline for ONE model, identical to the released protocol:
# 25M-token shuffled extraction at layer 3 -> BatchTopK Matryoshka SAE (defaults, seed 0)
# -> concept_probe SAE + raw at min-occ = fixed-occ = 60 -> keep meta + SAE, drop memmap.
#   bash run_model.sh <model>
set -euo pipefail
source /workspace/kit/common.sh
M=$1; SH=$(shuffle_seed "$M"); A=$ARTIFACT_DIR/real/${M}_layer3
cd $CODE
if [ -f $SAE_CKPT_DIR/concept_sig_${M}.npz ] && [ -f $SAE_CKPT_DIR/concept_sig_${M}_raw.npz ]; then
  echo "[skip] $M done"; exit 0; fi
echo "[run_model] $M  shuffle-seed $SH  $(date)"
if [ -f $A/meta.json ]; then      # extraction already finished (meta.json is written last)
  echo "[run_model] reusing finished extraction in $A"
else
  python extract_real.py --model "$M" --layer 3 --target-tokens 25000000 \
         --shuffle-stories --shuffle-seed "$SH" --hf-cache $HF_CACHE
fi
python train_batchtopk.py --acts $A --out $SAE_CKPT_DIR/${M}_layer3_batchtopk.pt \
       2>&1 | tee $W/logs/sae_${M}.log
python concept_probe.py --model "$M" --acts $A --sae $SAE_CKPT_DIR/${M}_layer3_batchtopk.pt \
       --tag "$M" --min-occ 60 --fixed-occ 60
python concept_probe.py --model "$M" --acts $A --raw --tag "${M}_raw" --min-occ 60 --fixed-occ 60
cp $A/meta.json $SAE_CKPT_DIR/meta_${M}.json
rm -rf $A
echo "[run_model] $M done $(date)"
