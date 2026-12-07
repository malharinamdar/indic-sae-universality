# Real or Illusory? Stress-Testing Sparse-Feature Universality and the Matryoshka Hierarchy in Monolingual Indic Small Language Models

[Malhar Inamdar](https://github.com/malharinamdar), Pune Institute of Computer Technology (PICT)

[![Workshop](https://img.shields.io/badge/UniReps-2026-4b44ce)](https://unireps.org)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/malharinamdar/indic-sae-universality)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Accepted at** the 4th Workshop on Unifying Representations in Neural Models (UniReps 2026), NeurIPS satellite event, Paris. Extended Abstract Track.

## Abstract

Untrained language models can pass the standard test for cross-model representational convergence. We show this on three 54M-parameter models trained from scratch on synthetic Hindi, Marathi, and Bengali children's stories, where we test two sparse autoencoder (SAE) claims: cross-model feature universality and the coarse-to-fine hierarchy of Matryoshka SAEs. Models are compared with Representational Similarity Analysis (RSA) over a shared set of nouns. For every pair we also build a *floor*, by running untrained, randomly initialized models through the same pipeline, and a *ceiling*, from two SAE seeds on one model (ρ = 0.93). The floors are already ρ = 0.39–0.48, and each of them passes the usual label-permutation test. Measured against the floor, with a second floor seed and Bonferroni correction, only Hindi–Bengali (no shared script) is significant on its full concept set, with Δρ = 0.21–0.22 against both floor seeds. A planned control that restricts Marathi–Bengali to the 128 concepts used for Hindi–Bengali gives Δρ = 0.17–0.19, significant only before correction. The Matryoshka hierarchy is visible in reconstruction and firing rates but not in decoder geometry. Code, seeds, and outputs are released.

## Installation

```bash
git clone https://github.com/malharinamdar/indic-sae-universality.git
cd indic-sae-universality
conda create -n indic-sae python=3.11 -y
conda activate indic-sae
python -m pip install -r requirements.txt
```

All commands are run from the repository root. The statistics need only a CPU with `numpy` and `scipy`. The full pipeline takes about 8 hours on one NVIDIA A40 GPU.

## Models and data

| Resource | Source |
| --- | --- |
| 54M Hindi, Marathi and Bengali models, and their training stories | [Regional-TinyStories](https://huggingface.co/TinyStories-Regional) ([Patil et al., 2025](https://aclanthology.org/2025.findings-ijcnlp.142/)) |
| Model checkpoints and SAE weights in `safetensors` format | [Hugging Face](https://huggingface.co/malharinamdar/indic-sae-universality) |
| Word lists and the Hindi translation table | `lexicons/` |
| Concept signatures and all reported statistics | `results/` |

Most SAEs on Hugging Face come from a later run with the same setup, so they are not the exact SAEs behind the stored signatures.

## Reproducing the results

The stored concept signatures are enough to regenerate every RSA, permutation and bootstrap result in the paper:

```bash
bash scripts/reproduce_stats.sh
```

The outputs are written to `reproduced/` and compared with `results/`. This takes about 30 minutes on a laptop CPU.

### Do trained models agree more than untrained ones?

**Trained pairs against their floors** (Table 1). Intervals come from 10,000 paired bootstrap resamples, at 95% and Bonferroni-corrected for the three pairs (98.33%). Bold marks significance after correction.

| Comparison | Concepts | ρ trained | ρ floor | Δρ | 95% CI | 98.33% CI |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| Hindi–Marathi | 129 | 0.549 | 0.459 | 0.090 | [−0.046, 0.226] | [−0.077, 0.265] |
| Hindi–Bengali, floor A | 128 | 0.592 | 0.386 | **0.206** | [0.054, 0.355] | **[0.024, 0.386]** |
| Hindi–Bengali, floor B | 128 | 0.592 | 0.372 | **0.220** | [0.071, 0.363] | **[0.041, 0.395]** |
| Marathi–Bengali | 198 | 0.449 | 0.478 | −0.029 | [−0.150, 0.093] | [−0.181, 0.123] |
| Marathi–Bengali, same 128 concepts, floor A | 128 | 0.525 | 0.338 | 0.187 | [0.024, 0.345] | [−0.011, 0.377] |
| Marathi–Bengali, same 128 concepts, floor B | 128 | 0.525 | 0.353 | 0.171 | [0.011, 0.328] | [−0.022, 0.365] |

**All comparisons on one axis** (Figure 1):

```bash
python -m plots.plot_comparisons --results results --out assets/comparisons.png
```

<p align="center">
  <img src="assets/comparisons.png" width="75%" alt="RSA of trained pairs, untrained floors and the ceiling">
</p>
<p align="center"><em>RSA between trained models (circles), between untrained models (triangles, floors A and B), and the ceiling from two SAE seeds on the Hindi model (dashed).</em></p>

### Does the Matryoshka hierarchy hold?

**Matryoshka diagnostics** (Figure 2):

```bash
python -m tools.hierarchy_eval \
    --plot results/hier_hindi.json results/hier_marathi.json results/hier_bengali.json \
    --pdf assets/hierarchy.png
```

<p align="center">
  <img src="assets/hierarchy.png" width="100%" alt="Matryoshka diagnostics for Hindi, Marathi and Bengali">
</p>
<p align="center"><em>(a) Variance explained by the first m features. (b) Mean firing frequency per prefix band. (c) Mean |cos| between decoder directions, within and between bands.</em></p>

### Can the measurement itself create similarity?

**Simulations with no learned signal** (Appendix C):

```bash
python -m tools.diagnostic_sims
```

## Running the full pipeline

The pipeline has four steps. [`RUNBOOK.md`](RUNBOOK.md) lists every command and seed.

1. **Models.** Download the trained checkpoints and create the untrained models (`download_checkpoints`, `make_random_model`).
2. **Activations and SAEs.** Extract layer-3 activations and train one BatchTopK Matryoshka SAE per model (`extract_real`, `train_batchtopk`).
3. **Concept signatures.** Average the SAE activations of each noun over exactly 60 occurrences (`concept_probe`).
4. **Comparison.** Compute RSA and test each trained pair against its floor (`rsa_match`, `rsa_diff`).

**Bengali noun alignment.** The Bengali noun list has one extra entry at position 173. `src/signatures.py` drops it and pairs every later noun with its translation, as described in Appendix A. The version submitted for review paired nouns by list position. Those outputs are kept in `results/positional/` because the sampling comparison in Appendix A.1 uses them.

## Repository structure

```text
src/        shared code: model, SAE, paths, signature loading
tools/      pipeline steps, statistics and checks
plots/      Figure 1
scripts/    reproduce_stats.sh
lexicons/   noun lists and the Hindi translation table
results/    concept signatures, statistics, run metadata and training logs
assets/     figures shown in this README
```

## Acknowledgments

The language models and corpora come from [Regional-TinyStories](https://huggingface.co/TinyStories-Regional). We thank the authors for open-sourcing their code, data and models. The model code follows [nanoGPT](https://github.com/karpathy/nanoGPT), and the SAEs follow [BatchTopK](https://arxiv.org/abs/2412.06410) and [Matryoshka SAEs](https://arxiv.org/abs/2503.17547).

## Citation

```bibtex
@inproceedings{inamdar2026real,
  title     = {Real or Illusory? Stress-Testing Sparse-Feature Universality and the Matryoshka Hierarchy in Monolingual Indic Small Language Models},
  author    = {Malhar Inamdar},
  booktitle = {4th Workshop on Unifying Representations in Neural Models (UniReps)},
  year      = {2026}
}
```
