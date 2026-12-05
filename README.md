# Real or Illusory? Stress-Testing Sparse-Feature Universality and the Matryoshka Hierarchy in Monolingual Indic Small Language Models

**December alignment correction.** The historical table below uses a positional join across unequal Marathi and Bengali noun lists. Use the [alignment correction and revised analyses](camera_ready/README.md) for comparisons involving Bengali. The original snapshot remains reproducible at commit 628ccf5. [Checkpoint and signature release](https://huggingface.co/malharinamdar/indic-sae-universality).

*UniReps 2026: 4th Workshop on Unifying Representations in Neural Models - NeurIPS Satellite event, Paris*

Code, seeds and stored outputs for the paper.

## Overview

We test two sparse autoencoder (SAE) claims, cross-model feature universality and the coarse-to-fine hierarchy of Matryoshka SAEs, on three 54M-parameter models. Each was trained from scratch on synthetic Hindi, Marathi or Bengali children's stories ([Regional-TinyStories](https://aclanthology.org/2025.findings-ijcnlp.142/)). The models are compared with Representational Similarity Analysis (RSA) over a shared set of nouns. Each trained pair is compared against two reference points:

- a **floor**: the same pipeline run on untrained, randomly initialized models;
- a **ceiling**: two SAE seeds trained on the same model.

What we find:

- Untrained models already reach ρ = 0.33–0.46, and every pair passes the standard label-permutation test (p = 2×10⁻⁴).
- Measured against the floor with Bonferroni correction (m = 3), no pair is significant on its full concept set.
- Restricting Marathi–Bengali to the 129 concepts used for the Hindi pairs gives Δρ = 0.23–0.25, which is significant against both floor draws at m = 3.
- The Matryoshka hierarchy shows up in reconstruction and firing rates but not in decoder geometry.

## Main result (Table 1)

| Comparison | \|C\| | ρ trained | ρ floor | Δρ | 95% CI | 98.33% CI | Output in `results/` |
|---|--:|--:|--:|--:|:-:|:-:|---|
| Hindi–Marathi | 129 | 0.549 | 0.459 | 0.090 | [−0.046, 0.226] | [−0.077, 0.265] | `rsa_diff_H-M.json` |
| Hindi–Bengali | 129 | 0.500 | 0.328 | 0.173 | [0.006, 0.334] | [−0.029, 0.372] | `rsa_diff_H-B.json` |
| Marathi–Bengali | 199 | 0.431 | 0.384 | 0.047 | [−0.073, 0.170] | [−0.101, 0.198] | `rsa_diff_M-B.json` |
| Hindi–Bengali, floor B | 129 | 0.500 | 0.344 | 0.157 | [−0.007, 0.317] | [−0.045, 0.353] | `rsa_diff_H-B_floorB.json` |
| Marathi–Bengali (129), floor A | 129 | 0.499 | 0.246 | **0.253** | **[0.082, 0.412]** | **[0.047, 0.455]** | `rsa_diff_M-B_common.json` |
| Marathi–Bengali (129), floor B | 129 | 0.499 | 0.271 | **0.228** | **[0.058, 0.388]** | **[0.025, 0.426]** | `rsa_diff_M-B_common_floorB.json` |

Ceiling: two SAE seeds on the Hindi model give ρ = 0.939 (`rsa_ceiling_H.json`), and 0.934 when the occurrence samples also differ (`rsa_ceiling_H_honest.json`).

## Repository layout

| File | Purpose | Paper |
|---|---|---|
| `config.py`, `slm.py` | paths; nanoGPT-style model and checkpoint loading | §2 |
| `download_checkpoints.py` | fetch the three trained checkpoints and verify their SHA-256 | §2 |
| `make_random_model.py` | seeded untrained models for the floors | §2 |
| `extract_real.py` | layer-3 residual-stream extraction from a random story sample | §2, B.2 |
| `sae.py`, `train_batchtopk.py` | BatchTopK Matryoshka SAE (4,096 features, k = 32) | §2, B.4 |
| `concept_probe.py` | equal-count concept signatures; `--raw` skips the SAE | §2, D.1 |
| `rsa_match.py` | RSA with a 5,000-shuffle label-permutation test | §2, §3 |
| `rsa_diff.py` | paired bootstrap of Δρ = ρ_trained − ρ_floor with Bonferroni CIs | Table 1 |
| `hierarchy_eval.py` | Matryoshka diagnostics; `--plot` draws Figure 2 | §3, C |
| `diagnostic_sims.py` | zero-signal simulations | E.1, E.2 |
| `matching.py` | token-profile feature matching (the earlier method) | E.2 |
| `corpus_audit.py`, `compare_runs.py` | sampling check; first-slice vs. random-sample runs | B.2, B.3 |
| `nnsight_check.py` | NNsight cross-check of the extraction | J |
| `save_eval_slice.py`, `featutil.py` | activation slices for later evaluation; SAE loading | |
| `reproduce_stats.sh` | regenerate all statistics and check them against `results/` | |
| `lexicons/` | Marathi and Bengali word lists, hand-made Hindi mapping table | §2, B.4 |
| `results/` | concept signatures, RSA / bootstrap / hierarchy JSON, run metadata, SAE logs, Figure 2 | |
| [`RUNBOOK.md`](RUNBOOK.md) | the full GPU pipeline, step by step | |

## Installation

```bash
git clone https://github.com/malharinamdar/indic-sae-universality.git
cd indic-sae-universality
pip install -r requirements.txt
```

Run every command from the repository root.

## Reproducing the statistics (CPU)

The stored concept signatures are enough to regenerate Table 1, the floors, the ceiling, the permutation tests, Appendix D and the sampling comparison in Appendix B.3. This needs only `numpy` and `scipy` and takes about 40 minutes:

```bash
bash reproduce_stats.sh
```

Outputs are written to `reproduced/`, compared file by file with `results/`, and Table 1 is printed at the end. Expect agreement to within 1e-5; the paper's provenance audit found differences below 5×10⁻⁶.

The zero-signal simulations in Appendix E take about 10 seconds:

```bash
python diagnostic_sims.py
```

## Running the full pipeline (GPU)

The trained models and corpora are the public [Regional-TinyStories](https://huggingface.co/TinyStories-Regional) releases (Patil et al., 2025). Download the three 54M checkpoints with:

```bash
export CKPT_DIR=checkpoints
python download_checkpoints.py
```

SAE checkpoints are not stored in this repository; they retrain from the pinned seeds. [`RUNBOOK.md`](RUNBOOK.md) lists every command, in order. The full run takes about 8 GPU-hours on one A40.

## Citation

```bibtex
@inproceedings{inamdar2026real,
  title     = {Real or Illusory? Stress-Testing Sparse-Feature Universality and the Matryoshka Hierarchy in Monolingual Indic Small Language Models},
  author    = {Inamdar, Malhar},
  booktitle = {UniReps: 4th Workshop on Unifying Representations in Neural Models},
  year      = {2026}
}
```

## License

[MIT](LICENSE)
