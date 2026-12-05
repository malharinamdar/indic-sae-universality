#!/usr/bin/env bash
# Create every random-init checkpoint in random_plan.txt (skips existing files), 8 at a time on CPU.
source /workspace/kit/common.sh
cd $CODE
grep -v '^#' $KIT/random_plan.txt | awk 'NF==4' | while read -r name like seed init; do
  [ -f $CKPT_DIR/$name.pt ] || echo "$name $like $seed $init"; done |
  xargs -P 8 -L 1 sh -c 'CUDA_VISIBLE_DEVICES= python make_random_model.py --like "$1" --seed "$2" --init "$3" --out "$CKPT_DIR/$0.pt" >/dev/null && echo "made $0"'
ls $CKPT_DIR/random_*.pt | wc -l
