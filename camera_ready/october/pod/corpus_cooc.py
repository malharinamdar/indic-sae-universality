"""Model-free count model of each corpus, for the shared-generator (H2) analysis.

For every concept, count the subword tokens within +-W positions of its occurrences in the
same 25M-row sample the probes use (the concept's own subwords excluded), turn the counts
into PPMI vectors over the vocabulary (context-distribution smoothing alpha=0.75, Levy et
al. 2015), and save the concept x concept cosine RSMs (plain and concept-centered).
Two occurrence sets: probe60 = exactly the 60 occurrences the model probe pools;
all = every occurrence up to concept_probe's cap of 5000.

Cross-language RSA of these RSMs measures how much concept structure two CORPORA share with
no model in the loop; comparing 4o-mini pairs with translated-TinyStories pairs separates
structure the generator wrote into every corpus from structure any children's-story corpus has.

  python corpus_cooc.py --corpus-model hindi_54M --shuffle-seed 101 --out-dir $SAE_CKPT_DIR/cooc
"""
import argparse
import os

import numpy as np
from transformers import AutoTokenizer

import config as C
from concept_probe import find_occurrences
from extract_real import dataset_of
from stream import build_stream, corpus_lang, select_occurrences


def ppmi_rows(counts, unigram, alpha=0.75):
    pc = unigram.astype(np.float64) ** alpha
    pc /= pc.sum()
    out = np.zeros(counts.shape, dtype=np.float32)
    for i, row in enumerate(counts):
        tot = row.sum()
        if tot == 0:
            continue
        nz = row > 0
        pmi = np.log((row[nz] / tot) / np.maximum(pc[nz], 1e-30))
        out[i, nz] = np.maximum(pmi, 0)
    return out


def cos_rsm(X, center=False):
    X = X.astype(np.float64)
    if center:
        X = X - X.mean(0, keepdims=True)
    s = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return (s @ s.T).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-model", required=True)
    ap.add_argument("--shuffle-seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-cache", default="/workspace/cache")
    ap.add_argument("--window", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lang = corpus_lang(args.corpus_model)
    ctag = f"{os.path.basename(dataset_of(args.corpus_model)).split('_')[0]}-s{args.shuffle_seed}"
    tok = AutoTokenizer.from_pretrained(C.TOKENIZER_NAME)
    _, toks, _ = build_stream(args.corpus_model, args.shuffle_seed, args.hf_cache, tok)
    occ = select_occurrences(toks, tok, lang)
    V = int(max(toks.max() + 1, tok.vocab_size))
    unigram = np.bincount(toks, minlength=V)
    W, N = args.window, len(toks)

    res = {}
    for name in ("probe60", "all"):
        counts = np.zeros((len(occ), V), dtype=np.float64)
        for i, o in enumerate(occ):
            if name == "probe60":
                starts = o["pos"]
            else:
                seq = np.array(tok(o["word"], add_special_tokens=False)["input_ids"], dtype=np.int64)
                starts, _ = find_occurrences(toks, seq)
            L = o["L"]
            offs = np.concatenate([np.arange(-W, 0), np.arange(L, L + W)])
            idx = (starts[:, None] + offs[None, :]).reshape(-1)
            idx = idx[(idx >= 0) & (idx < N)]
            counts[i] = np.bincount(toks[idx], minlength=V)
        P = ppmi_rows(counts, unigram)
        res[f"rsm_{name}"] = cos_rsm(P)
        res[f"rsm_{name}_centered"] = cos_rsm(P, center=True)
        res[f"n_ctx_{name}"] = counts.sum(1)
    out = os.path.join(args.out_dir, f"cooc_{ctag}.npz")
    np.savez(out, concept_ids=np.array([o["id"] for o in occ]), lang=lang, corpus_tag=ctag,
             window=W, L=np.array([o["L"] for o in occ]), n_total=np.array([o["n_total"] for o in occ]),
             **res)
    print(f"[cooc] {ctag}: {len(occ)} concepts, window +-{W} -> {out}")


if __name__ == "__main__":
    main()
