# Runbook: full pipeline

These are the exact commands behind the paper, in order. Run them from the repository root. Steps 2–4 need a GPU (about 8 hours in total on one A40). Step 5 runs on a CPU in about 30 minutes.

**Resources.** Each corpus is a single 5–6 GB `train.json` that is parsed in memory, so allow 40–60 GB of RAM. Each activation memmap (25M tokens × 512, fp16) takes about 26 GB of disk, and only one is needed at a time.

**Two rules.** Breaking either one invalidates a run.

1. Use the occurrence settings `--min-occ 60 --fixed-occ 60` everywhere. Every concept is then averaged over exactly 60 occurrences (Appendix C.1).
2. Each language's trained and untrained models share one story-sampling seed (`--shuffle-seed`), so they see the same story sample: Hindi 101, Marathi 202, Bengali 303. The seeds must differ across languages. Marathi and Bengali both have exactly 2,000,000 stories, so a shared seed would give the same permutation.

## Step 0: Environment and checkpoints

```bash
export CKPT_DIR=/path/to/checkpoints      # model checkpoints (trained + untrained)
export ARTIFACT_DIR=/path/to/activations  # activation memmaps, deleted after each model
export SAE_CKPT_DIR=/path/to/outputs      # SAEs, concept signatures, JSON outputs
export HF_CACHE=/path/to/hf_cache         # corpus downloads (~5-6 GB per language)
mkdir -p $SAE_CKPT_DIR/logs $ARTIFACT_DIR/eval
pip install -r requirements.txt

python -m tools.download_checkpoints            # 3 trained 54M models, SHA-256 checked
```

## Step 1: Untrained models (floors)

```bash
# floor A
python -m tools.make_random_model --like hindi_54M --seed 1 --out $CKPT_DIR/random_hindi.pt
python -m tools.make_random_model --like hindi_54M --seed 2 --out $CKPT_DIR/random_marathi.pt
python -m tools.make_random_model --like hindi_54M --seed 3 --out $CKPT_DIR/random_bengali.pt
# floor B (independent initialization seeds, same story-sampling seeds)
python -m tools.make_random_model --like hindi_54M --seed 4 --out $CKPT_DIR/random_hindi_b.pt
python -m tools.make_random_model --like hindi_54M --seed 5 --out $CKPT_DIR/random_bengali_b.pt
python -m tools.make_random_model --like hindi_54M --seed 6 --out $CKPT_DIR/random_marathi_b.pt
```

Check that the untrained models are independent. The cosine between flattened weight vectors should be close to 0. Our models give at most 0.0143, or 0.0023 without the layer-norm weights, which all start at one (`results/logs/v1_seed_independence.txt`).

```bash
python - <<'PY'
import torch, itertools
from src import config as C
vs = {}
for m in ["random_hindi","random_marathi","random_bengali","random_hindi_b","random_bengali_b"]:
    sd = torch.load(C.CHECKPOINTS[m], map_location="cpu", weights_only=False)["model"]
    v = torch.cat([p.flatten() for p in sd.values()]).float()
    vs[m] = v / v.norm()
for a, b in itertools.combinations(vs, 2):
    print(f"{a:16s} vs {b:16s}: cos = {float(vs[a] @ vs[b]):+.6f}")
PY
```

## Steps 2–4: Per-language blocks

Each model goes through the same sequence: extract activations, train the SAE, compute concept signatures, then delete the memmap. Do everything that reads the memmap first: probes with and without the SAE, the second ceiling, the hierarchy evaluation and the evaluation slice. A deleted memmap can only be recovered by extracting it again.

### Step 2: Hindi (story-sampling seed 101)

```bash
# trained model
python -m tools.extract_real --model hindi_54M --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 101 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/hindi_54M_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_hindi.log
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/hindi_54M_layer3 --seed 1 \
       --out $SAE_CKPT_DIR/hindi_54M_layer3_batchtopk_seed1.pt \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_hindi_seed1.log
python -m tools.concept_probe --model hindi_54M --acts $ARTIFACT_DIR/real/hindi_54M_layer3 \
       --min-occ 60 --fixed-occ 60
# ceiling: second SAE seed; second ceiling: also a different occurrence sample
python -m tools.concept_probe --model hindi_54M --acts $ARTIFACT_DIR/real/hindi_54M_layer3 \
       --sae $SAE_CKPT_DIR/hindi_54M_layer3_batchtopk_seed1.pt --tag hindi_seed1 \
       --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model hindi_54M --acts $ARTIFACT_DIR/real/hindi_54M_layer3 \
       --sae $SAE_CKPT_DIR/hindi_54M_layer3_batchtopk_seed1.pt --tag hindi_seed1_occ1 \
       --min-occ 60 --fixed-occ 60 --occ-seed 1
# signatures without the SAE (Appendix B.1)
python -m tools.concept_probe --model hindi_54M --acts $ARTIFACT_DIR/real/hindi_54M_layer3 \
       --raw --tag hindi_raw --min-occ 60 --fixed-occ 60
# Matryoshka diagnostics (Figure 2)
python -m tools.hierarchy_eval --sae $SAE_CKPT_DIR/hindi_54M_layer3_batchtopk.pt \
       --acts $ARTIFACT_DIR/real/hindi_54M_layer3 --out $SAE_CKPT_DIR/hier_hindi.json
python -m tools.save_eval_slice --src $ARTIFACT_DIR/real/hindi_54M_layer3 \
       --out $ARTIFACT_DIR/eval/hindi_54M_layer3_eval2M
cp $ARTIFACT_DIR/real/hindi_54M_layer3/meta.json $SAE_CKPT_DIR/meta_hindi_54M.json
rm -rf $ARTIFACT_DIR/real/hindi_54M_layer3

# floor A
python -m tools.extract_real --model random_hindi --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 101 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_hindi_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_hindi.log
python -m tools.concept_probe --model random_hindi --acts $ARTIFACT_DIR/real/random_hindi_layer3 \
       --tag random_hindi --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model random_hindi --acts $ARTIFACT_DIR/real/random_hindi_layer3 \
       --raw --tag random_hindi_raw --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_hindi_layer3/meta.json $SAE_CKPT_DIR/meta_random_hindi.json
rm -rf $ARTIFACT_DIR/real/random_hindi_layer3

# floor B
python -m tools.extract_real --model random_hindi_b --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 101 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_hindi_b_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_hindi_b.log
python -m tools.concept_probe --model random_hindi_b --acts $ARTIFACT_DIR/real/random_hindi_b_layer3 \
       --tag random_hindi_b --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_hindi_b_layer3/meta.json $SAE_CKPT_DIR/meta_random_hindi_b.json
rm -rf $ARTIFACT_DIR/real/random_hindi_b_layer3
```

### Step 3: Marathi (story-sampling seed 202)

```bash
# trained model
python -m tools.extract_real --model marathi_54M --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 202 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/marathi_54M_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_marathi.log
python -m tools.concept_probe --model marathi_54M --acts $ARTIFACT_DIR/real/marathi_54M_layer3 \
       --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model marathi_54M --acts $ARTIFACT_DIR/real/marathi_54M_layer3 \
       --raw --tag marathi_raw --min-occ 60 --fixed-occ 60
python -m tools.hierarchy_eval --sae $SAE_CKPT_DIR/marathi_54M_layer3_batchtopk.pt \
       --acts $ARTIFACT_DIR/real/marathi_54M_layer3 --out $SAE_CKPT_DIR/hier_marathi.json
python -m tools.save_eval_slice --src $ARTIFACT_DIR/real/marathi_54M_layer3 \
       --out $ARTIFACT_DIR/eval/marathi_54M_layer3_eval2M
cp $ARTIFACT_DIR/real/marathi_54M_layer3/meta.json $SAE_CKPT_DIR/meta_marathi_54M.json
rm -rf $ARTIFACT_DIR/real/marathi_54M_layer3

# floor A
python -m tools.extract_real --model random_marathi --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 202 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_marathi_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_marathi.log
python -m tools.concept_probe --model random_marathi --acts $ARTIFACT_DIR/real/random_marathi_layer3 \
       --tag random_marathi --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model random_marathi --acts $ARTIFACT_DIR/real/random_marathi_layer3 \
       --raw --tag random_marathi_raw --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_marathi_layer3/meta.json $SAE_CKPT_DIR/meta_random_marathi.json
rm -rf $ARTIFACT_DIR/real/random_marathi_layer3

# floor B
python -m tools.extract_real --model random_marathi_b --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 202 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_marathi_b_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_marathi_b.log
python -m tools.concept_probe --model random_marathi_b --acts $ARTIFACT_DIR/real/random_marathi_b_layer3 \
       --tag random_marathi_b --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_marathi_b_layer3/meta.json $SAE_CKPT_DIR/meta_random_marathi_b.json
rm -rf $ARTIFACT_DIR/real/random_marathi_b_layer3
```

### Step 4: Bengali (story-sampling seed 303)

```bash
# trained model
python -m tools.extract_real --model bengali_54M --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 303 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/bengali_54M_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_bengali.log
python -m tools.concept_probe --model bengali_54M --acts $ARTIFACT_DIR/real/bengali_54M_layer3 \
       --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model bengali_54M --acts $ARTIFACT_DIR/real/bengali_54M_layer3 \
       --raw --tag bengali_raw --min-occ 60 --fixed-occ 60
python -m tools.hierarchy_eval --sae $SAE_CKPT_DIR/bengali_54M_layer3_batchtopk.pt \
       --acts $ARTIFACT_DIR/real/bengali_54M_layer3 --out $SAE_CKPT_DIR/hier_bengali.json
python -m tools.save_eval_slice --src $ARTIFACT_DIR/real/bengali_54M_layer3 \
       --out $ARTIFACT_DIR/eval/bengali_54M_layer3_eval2M
cp $ARTIFACT_DIR/real/bengali_54M_layer3/meta.json $SAE_CKPT_DIR/meta_bengali_54M.json
rm -rf $ARTIFACT_DIR/real/bengali_54M_layer3

# floor A
python -m tools.extract_real --model random_bengali --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 303 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_bengali_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_bengali.log
python -m tools.concept_probe --model random_bengali --acts $ARTIFACT_DIR/real/random_bengali_layer3 \
       --tag random_bengali --min-occ 60 --fixed-occ 60
python -m tools.concept_probe --model random_bengali --acts $ARTIFACT_DIR/real/random_bengali_layer3 \
       --raw --tag random_bengali_raw --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_bengali_layer3/meta.json $SAE_CKPT_DIR/meta_random_bengali.json
rm -rf $ARTIFACT_DIR/real/random_bengali_layer3

# floor B
python -m tools.extract_real --model random_bengali_b --layer 3 --target-tokens 25000000 \
       --shuffle-stories --shuffle-seed 303 --hf-cache $HF_CACHE
python -m tools.train_batchtopk --acts $ARTIFACT_DIR/real/random_bengali_b_layer3 \
       2>&1 | tee $SAE_CKPT_DIR/logs/sae_random_bengali_b.log
python -m tools.concept_probe --model random_bengali_b --acts $ARTIFACT_DIR/real/random_bengali_b_layer3 \
       --tag random_bengali_b --min-occ 60 --fixed-occ 60
cp $ARTIFACT_DIR/real/random_bengali_b_layer3/meta.json $SAE_CKPT_DIR/meta_random_bengali_b.json
rm -rf $ARTIFACT_DIR/real/random_bengali_b_layer3
```

**SAE health.** Each training log ends with a health block:

```bash
grep -A5 "HEALTH" $SAE_CKPT_DIR/logs/sae_*.log
```

Expected values: trained models reach about 78–80% FVE with no dead features, and untrained models reach about 99.9% FVE with about 73% dead features (Appendix A.2). The printed PASS/FAIL comes from a fixed 85% FVE gate that was set before training. FAIL on these runs is expected and does not indicate an error.

## Step 5: Statistics

```bash
bash scripts/reproduce_stats.sh $SAE_CKPT_DIR reproduced
```

This pairs the Bengali nouns with their translations (`src/signatures.py`) and runs every RSA, permutation and bootstrap test from the new signatures and the comparison with the first-slice baseline (Appendix A.1). It then reports how each output differs from the stored values in `results/`. The individual commands are listed in [`scripts/reproduce_stats.sh`](scripts/reproduce_stats.sh).

Figure 2 (Matryoshka diagnostics) needs `matplotlib`:

```bash
python -m tools.hierarchy_eval --plot $SAE_CKPT_DIR/hier_hindi.json $SAE_CKPT_DIR/hier_marathi.json \
       $SAE_CKPT_DIR/hier_bengali.json --pdf $SAE_CKPT_DIR/figures/hierarchy.pdf
```

## Step 6: Checks

```bash
# each meta_*.json records the sampling seed and the source checkpoint's SHA-256;
# for the trained models the hash must equal the one in download_checkpoints.py
python - <<'PY'
import glob, json, os
from tools.download_checkpoints import CHECKPOINTS
for f in sorted(glob.glob(os.path.join(os.environ["SAE_CKPT_DIR"], "meta_*.json"))):
    m = json.load(open(f))
    want = CHECKPOINTS.get(m["model"], (None, None, None))[2]
    check = "" if want is None else ("ok" if m["ckpt_sha256"] == want else "MISMATCH")
    print(f"{m['model']:18s} shuffle_seed={m['shuffle_seed']}  {m['ckpt_sha256'][:16]}...  {check}")
PY

# layer-3 extraction vs. an independent NNsight implementation (pip install nnsight)
python -m tools.nnsight_check

# first-slice vs. rest-of-corpus sampling check (Appendix A.1)
# (pip install scikit-learn sentence-transformers)
python -m tools.corpus_audit --langs hindi marathi bengali --hf-cache $HF_CACHE
```

`tools/matching.py` is the earlier token-profile matching method discussed in Appendix C.2. It needs the Hindi and Marathi activation memmaps and SAEs at the same time, so keep both memmaps if you want to run it.
