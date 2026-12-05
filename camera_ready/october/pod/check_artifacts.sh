#!/usr/bin/env bash
# Strict completion check: a finished queue is not trusted on its own. For every model in
# the given job lists, the SAE signature, raw signature, meta (with the expected shuffle seed
# and n = 25M) and SAE checkpoint must exist. Prints MISSING lines and a final verdict.
#   bash check_artifacts.sh jobs_wave1.txt [jobs_wave2.txt ...]
source /workspace/kit/common.sh
bad=0; n=0
for f in "$@"; do
  for m in $(grep -v '^[[:space:]]*#' "$KIT/$f" | awk 'NF{print $1}'); do
    n=$((n+1))
    for p in concept_sig_${m}.npz concept_sig_${m}_raw.npz meta_${m}.json ${m}_layer3_batchtopk.pt; do
      [ -s $SAE_CKPT_DIR/$p ] || { echo "MISSING $p"; bad=$((bad+1)); }
    done
    [ -s $SAE_CKPT_DIR/meta_${m}.json ] && python - "$SAE_CKPT_DIR/meta_${m}.json" "$(shuffle_seed $m)" "$m" <<'PY' || bad=$((bad+1))
import json, sys
m = json.load(open(sys.argv[1])); want = int(sys.argv[2])
ok = m["shuffle_seed"] == want and m["n"] == 25_000_000 and m["model"] == sys.argv[3]
if not ok:
    print(f"BAD META {sys.argv[3]}: shuffle_seed={m['shuffle_seed']} (want {want}) n={m['n']} model={m['model']}")
sys.exit(0 if ok else 1)
PY
  done
done
echo "[check] $n models, $bad problems -> $([ $bad = 0 ] && echo ALL PRESENT || echo INCOMPLETE)"
