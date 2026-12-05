"""Download every checkpoint and corpus the follow-up needs into /workspace, verifying the
three released 54M checkpoints against the sha256 recorded in the paper's meta files."""
import hashlib
import os
import shutil

from huggingface_hub import hf_hub_download

CK = os.environ.get("CKPT_DIR", "/workspace/checkpoints")
CACHE = os.environ.get("HF_CACHE", "/workspace/cache")
O = "TinyStories-Regional/"
MODELS = {  # local name -> (repo, file, expected sha256 or None)
    "ckpt_sarvam_54M_hindi.pt": (O + "hindi-generated_4o-mini_2M", "ckpt_sarvam_54M_val=0.518_[2M]_[l=6, h=8, e=512].pt",
                                 "9190d9d994cb7fd8ce5213ea1cbe4faed2536a61391e5418c5f561f85b26e52f"),
    "ckpt_sarvam_54M_marathi.pt": (O + "marathi-generated_4o-mini_2M", "ckpt_sarvam_54M_val=0.645_[2M]_[l=6, h=8, e=512].pt",
                                   "db69c68abeee9a75e110579eec9927471ed0409adb4a8ab7067a674e2ead5f20"),
    "ckpt_sarvam_54M_bengali.pt": (O + "beng-generated_4o-mini_2M", "ckpt_sarvam_54M_val=0.569_[2M]_[l=6, h=8, e=512].pt",
                                   "cb968cc38e0f49e291c7ed767b2860dff1dfc39b176a52a0aedce674615fc8cb"),
    "ckpt_sarvam_54M_hindi_tr.pt": (O + "translation-comparison",
                                    "trained_on-orig-tiny_stories-translated/hindi/ckpt_sarvam_54M_val=1.3849_[1.9M]_[l=6, h=8, e=512].pt",
                                    "8e992dcf54023e0f9eeacb328115b80e9a27a0165d39c1109cac3d9b6c5aaa1d"),
    "ckpt_sarvam_54M_bengali_tr.pt": (O + "translation-comparison",
                                      "trained_on-orig-tiny_stories-translated/beng/ckpt_sarvam_54M_val=1.4939_[1.8M]_[l=6, h=8, e=512].pt", None),
    "hindi_l7e1024.pt": (O + "hindi-generated_4o-mini_2M", "ckpt_sarvam_157M_val=0.513_[2M]_[l=7, h=8, e=1024].pt", None),
    "marathi_l7e1024.pt": (O + "marathi-generated_4o-mini_2M", "ckpt_sarvam_157M_val=0.619_[2M]_[l=7, h=8, e=1024].pt", None),
    "bengali_l7e1024.pt": (O + "beng-generated_4o-mini_2M", "ckpt_sarvam_157M_val=0.557_[2M]_[l=7, h=8, e=1024].pt", None),
    "hindi_l12e512.pt": (O + "hindi-generated_4o-mini_2M", "ckpt_sarvam_73M_val=0.519_[2M]_[l=12_ h=8, e=512].pt", None),
    "marathi_l12e512.pt": (O + "marathi-generated_4o-mini_2M", "ckpt_sarvam_73M_val=0.603_[2M]_[l=12, h=8, e=512].pt", None),
    "bengali_l12e512.pt": (O + "beng-generated_4o-mini_2M", "ckpt_sarvam_73M_val=0.544_[2M]_[l=12, h=8, e=512].pt", None),
    "hindi_l6e64.pt": (O + "hindi-generated_4o-mini_2M", "ckpt_sarvam_4.65M_val=1.182_[2M]_[l=6, h=8, e=64].pt", None),
    "marathi_l6e64.pt": (O + "marathi-generated_4o-mini_2M", "ckpt_sarvam_4.65M_val=1.351_[2M]_[l=6, h=8, e=64].pt", None),
    "bengali_l6e64.pt": (O + "beng-generated_4o-mini_2M", "ckpt_sarvam_4.65M_val=1.245_[2M]_[l=6, h=8, e=64].pt", None),
}
CORPORA = [(O + "hindi-generated_4o-mini_2M", "train.json"),
           (O + "marathi-generated_4o-mini_2M", "train.json"),
           (O + "beng-generated_4o-mini_2M", "train.json"),
           (O + "hindi-translated_googletrans_2M", "orig-tiny_stories-translated/data.json"),
           (O + "beng-translated_googletrans_1.8M", "orig-tiny_stories-translated/data.json")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(CK, exist_ok=True)
    for repo, fn in CORPORA:
        p = hf_hub_download(repo, fn, repo_type="dataset", cache_dir=CACHE)
        print(f"[corpus] {repo}/{fn} -> {os.path.getsize(p)/1e9:.2f} GB")
    bad = []
    for name, (repo, fn, want) in MODELS.items():
        dst = os.path.join(CK, name)
        if not os.path.exists(dst):
            p = hf_hub_download(repo, fn, cache_dir=CACHE)
            try:
                os.link(os.path.realpath(p), dst)      # same volume: no second copy
            except OSError:
                shutil.copyfile(p, dst)
        got = sha(dst)
        ok = (want is None) or (got == want)
        print(f"[ckpt] {name:32s} sha256 {got[:16]}... {'OK' if want and ok else ('(no ref)' if want is None else 'MISMATCH')}")
        if not ok:
            bad.append(name)
    if bad:
        raise SystemExit(f"sha256 MISMATCH for {bad} -- stop and investigate")
    print("[download] all done")


if __name__ == "__main__":
    main()
