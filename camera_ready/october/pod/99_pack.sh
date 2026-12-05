#!/usr/bin/env bash
# Bundle everything small enough to analyse on the Mac (signatures, fused probes, count
# models, metas, logs). SAE .pt files go in a separate tarball (archive for camera-ready).
source /workspace/kit/common.sh
cd $SAE_CKPT_DIR
tar czf $W/srw_results.tgz concept_sig_*.npz meta_*.json fused cooc fused_gate -C $W logs 2>/dev/null
tar czf $W/srw_saes.tgz *_layer3_batchtopk.pt 2>/dev/null
ls -lh $W/srw_results.tgz $W/srw_saes.tgz
