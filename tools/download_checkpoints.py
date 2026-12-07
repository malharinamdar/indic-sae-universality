"""Download the three trained 54M Regional-TinyStories checkpoints (Patil et
al., 2025) into CKPT_DIR under the names config.py expects, and check each
file's SHA-256 against the hash recorded in results/meta_<model>.json.

  CKPT_DIR=checkpoints python -m tools.download_checkpoints
"""
import hashlib
import os

from huggingface_hub import hf_hub_download

from src import config as C

# config name -> (Hugging Face model repo, file, SHA-256)
CHECKPOINTS = {
    "hindi_54M": ("TinyStories-Regional/hindi-generated_4o-mini_2M",
                  "ckpt_sarvam_54M_val=0.518_[2M]_[l=6, h=8, e=512].pt",
                  "9190d9d994cb7fd8ce5213ea1cbe4faed2536a61391e5418c5f561f85b26e52f"),
    "marathi_54M": ("TinyStories-Regional/marathi-generated_4o-mini_2M",
                    "ckpt_sarvam_54M_val=0.645_[2M]_[l=6, h=8, e=512].pt",
                    "db69c68abeee9a75e110579eec9927471ed0409adb4a8ab7067a674e2ead5f20"),
    "bengali_54M": ("TinyStories-Regional/beng-generated_4o-mini_2M",
                    "ckpt_sarvam_54M_val=0.569_[2M]_[l=6, h=8, e=512].pt",
                    "cb968cc38e0f49e291c7ed767b2860dff1dfc39b176a52a0aedce674615fc8cb"),
}


def sha256_of(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo, filename, sha256, dest):
    if os.path.exists(dest) and sha256_of(dest) == sha256:
        print(f"[ckpt] {os.path.basename(dest)}: present, SHA-256 ok")
        return
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    path = hf_hub_download(repo, filename, local_dir=os.path.dirname(dest) or ".")
    os.replace(path, dest)
    got = sha256_of(dest)
    if got != sha256:
        raise SystemExit(f"[ckpt] {dest}: SHA-256 {got} does not match expected {sha256}")
    print(f"[ckpt] {os.path.basename(dest)}: downloaded from {repo}, SHA-256 ok")


def main():
    for name, (repo, filename, sha256) in CHECKPOINTS.items():
        fetch(repo, filename, sha256, C.CHECKPOINTS[name])


if __name__ == "__main__":
    main()
