"""Central configuration: paths, device, defaults.

SRW follow-up (2026-10-19) version: same paths and defaults as the released config,
plus model names for the extra floor draws, the translated-corpus (different generator)
models, and the TinyStories-Regional size/depth variants. Every new name contains its
corpus language, so lang_of() keeps working.
"""
import os

CKPT_DIR = os.environ.get("CKPT_DIR", "./checkpoints")
LANGS = ("hindi", "marathi", "bengali")

CHECKPOINTS = {
    "hindi_54M":    os.path.join(CKPT_DIR, "ckpt_sarvam_54M_hindi.pt"),
    "marathi_54M":  os.path.join(CKPT_DIR, "ckpt_sarvam_54M_marathi.pt"),
    "bengali_54M":  os.path.join(CKPT_DIR, "ckpt_sarvam_54M_bengali.pt"),
    "hindi_157M":   os.path.join(CKPT_DIR, "hindi_157M.pt"),
    "marathi_157M": os.path.join(CKPT_DIR, "marathi_157M.pt"),
    "random_hindi":   os.path.join(CKPT_DIR, "random_hindi.pt"),
    "random_marathi": os.path.join(CKPT_DIR, "random_marathi.pt"),
    "random_bengali": os.path.join(CKPT_DIR, "random_bengali.pt"),
    "random_hindi_b":   os.path.join(CKPT_DIR, "random_hindi_b.pt"),
    "random_marathi_b": os.path.join(CKPT_DIR, "random_marathi_b.pt"),
    "random_bengali_b": os.path.join(CKPT_DIR, "random_bengali_b.pt"),
}

# --- SRW follow-up models ---------------------------------------------------------
# Extra PyTorch-default-init floor draws (same init scheme as draws a/b).
FLOOR_DRAWS = ("c", "d", "e", "f", "g", "h", "i", "j")
# nanoGPT-init floors (N(0,0.02) + scaled c_proj = the trained models' real step-0 init).
NG_DRAWS = ("nga", "ngb", "ngc")
# Translated original-TinyStories models (GPT-3.5/4 English stories -> Google Translate):
# same architecture + tokenizer as the 54M models, different generator.
TR_LANGS = ("hindi", "bengali")
TR_DRAWS = ("a", "b", "c")
# TinyStories-Regional size/depth variants available for all three languages.
ARCHS = ("l6e64", "l12e512", "l7e1024")
ARCH_DRAWS = ("a", "b", "c")

for L in LANGS:
    for d in FLOOR_DRAWS + NG_DRAWS:
        CHECKPOINTS[f"random_{L}_{d}"] = os.path.join(CKPT_DIR, f"random_{L}_{d}.pt")
    for a in ARCHS:
        CHECKPOINTS[f"{L}_{a}"] = os.path.join(CKPT_DIR, f"{L}_{a}.pt")
        for d in ARCH_DRAWS:
            CHECKPOINTS[f"random_{L}_{a}_{d}"] = os.path.join(CKPT_DIR, f"random_{L}_{a}_{d}.pt")
for L in TR_LANGS:
    CHECKPOINTS[f"{L}_tr"] = os.path.join(CKPT_DIR, f"ckpt_sarvam_54M_{L}_tr.pt")
    for d in TR_DRAWS + ("nga",):
        CHECKPOINTS[f"random_{L}_tr_{d}"] = os.path.join(CKPT_DIR, f"random_{L}_tr_{d}.pt")

TOKENIZER_NAME = "sarvamai/sarvam-1"

PROJECT_DIR    = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR   = os.environ.get("ARTIFACT_DIR", os.path.join(PROJECT_DIR, "artifacts"))
SAE_CKPT_DIR   = os.environ.get("SAE_CKPT_DIR", os.path.join(PROJECT_DIR, "checkpoints_sae"))
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs(SAE_CKPT_DIR, exist_ok=True)


try:
    import torch

    def get_device():
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    DEVICE = get_device()
except ModuleNotFoundError:
    DEVICE = "cpu"

DEFAULT_LAYER = 3

GEN_NUM_SEQUENCES = 96
GEN_LENGTH        = 256
GEN_TEMPERATURE   = 1.0
GEN_TOP_K         = 50

SAE_EXPANSION  = 8
SAE_L1_COEFF   = 4e-3
SAE_LR         = 4e-4
SAE_STEPS      = 4000
SAE_BATCH      = 2048

MATRYOSHKA_PREFIX_FRACS = [1/16, 1/8, 1/4, 1/2, 1.0]

SEED = 0
