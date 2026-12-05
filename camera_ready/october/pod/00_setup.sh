#!/usr/bin/env bash
# One-time pod setup: code, dependencies, checkpoints, corpora, random checkpoints.
#   bash /workspace/kit/00_setup.sh 2>&1 | tee /workspace/logs/setup.log
set -euo pipefail
source /workspace/kit/common.sh
if [ ! -d "$CODE" ]; then
    git clone -q https://github.com/malharinamdar/indic-sae-universality.git "$CODE"
    git -C "$CODE" checkout --quiet --detach 628ccf5258dee29a0e252be683246afa79ce8be6
fi
cp $KIT/config.py $KIT/extract_real.py $KIT/make_random_model.py $KIT/stream.py \
   $KIT/probe_fused.py $KIT/corpus_cooc.py $KIT/validate.py $CODE/
# Keep the template's torch + numpy (never -U them: torch 2.4 breaks).
pip install -q "transformers==4.46.3" huggingface_hub hf_transfer scipy pyarrow protobuf sentencepiece
python - <<'PY'
import torch, numpy
print("torch", torch.__version__, "numpy", numpy.__version__, "cuda", torch.cuda.is_available(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
cap = torch.cuda.get_device_capability(0)
assert cap[0] < 12, f"sm_{cap[0]}{cap[1]} (Blackwell) breaks torch 2.4 -- use 4090/A40/A100/H100"
PY
nproc; free -g | head -2; df -h /workspace | tail -1
python $KIT/download.py
bash $KIT/make_randoms.sh
echo "[setup] done $(date)"
