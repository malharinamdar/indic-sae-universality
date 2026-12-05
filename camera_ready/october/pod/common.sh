# Sourced by every pod script.
export W=/workspace
export CODE=$W/code
export KIT=$W/kit
export CKPT_DIR=$W/checkpoints
export ARTIFACT_DIR=/root/activations   # local container disk (3x faster than the /workspace network volume); temporary memmaps only
export SAE_CKPT_DIR=$W/outputs
export HF_CACHE=$W/cache
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p $W/logs $CKPT_DIR $ARTIFACT_DIR $SAE_CKPT_DIR $HF_CACHE

# Per-corpus shuffle seed: trained model and every floor on a corpus share it (paired
# design); it differs across corpora. 4o-mini corpora keep the released seeds.
shuffle_seed() {
  case "$1" in
    *_tr|*_tr_*) case "$1" in *hindi*) echo 111;; *bengali*) echo 313;; esac;;
    *hindi*) echo 101;; *marathi*) echo 202;; *bengali*) echo 303;;
  esac
}
