"""Fused concept probe: one corpus sample, many models, every layer, three poolings.

Rebuilds extract_real's token stream (stream.py), selects concept occurrences exactly as
concept_probe does, runs each model only on the windows that hold a selected occurrence,
and mean-pools the residual stream at every layer:
  layer -1 = embedding output (wte + wpe), layer i = after block i (residual_at_layer(i)).
Poolings per concept:
  all   = every subword row of every selected occurrence (= concept_probe --raw)
  last  = the last subword of each occurrence (every concept pools exactly fixed_occ rows)
  first = the first subword of each occurrence
Activations are rounded to fp16 before pooling, as the memmap pipeline stores them. The
global standardization scalar is omitted (cosine, centered-cosine and rank RSA are all
invariant to it). If --sae-dir holds <model>_layer3_batchtopk.pt, layer-3 SAE codes are
pooled too (all/last), using the scale stored in the SAE file.

  python probe_fused.py --corpus-model hindi_54M --shuffle-seed 101 \
      --models hindi_54M random_hindi random_hindi_b ... --out-dir $SAE_CKPT_DIR/fused
Output: <out-dir>/fused_<model>__<corpus-tag>.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import config as C
from slm import load_slm
from stream import build_stream, corpus_lang, select_occurrences
from extract_real import dataset_of


@torch.no_grad()
def all_layers(model, idx):
    tr = model.transformer
    pos = torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device)
    x = tr.drop(tr.wte(idx) + tr.wpe(pos))
    outs = [x]
    for block in tr.h:
        x = block(x)
        outs.append(x)
    return torch.stack(outs, 0)  # (n_layer+1, B, T, d)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-model", required=True,
                    help="a model name whose corpus to read (sets language + 4o/translated)")
    ap.add_argument("--shuffle-seed", type=int, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-cache", default="/workspace/cache")
    ap.add_argument("--sae-dir", default=None)
    ap.add_argument("--target-tokens", type=int, default=25_000_000)
    ap.add_argument("--min-occ", type=int, default=60)
    ap.add_argument("--fixed-occ", type=int, default=60)
    ap.add_argument("--occ-seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lang = corpus_lang(args.corpus_model)
    ctag = f"{os.path.basename(dataset_of(args.corpus_model)).split('_')[0]}-s{args.shuffle_seed}"
    tok = AutoTokenizer.from_pretrained(C.TOKENIZER_NAME)
    t0 = time.time()
    windows, toks, n_st = build_stream(args.corpus_model, args.shuffle_seed, args.hf_cache, tok,
                                       target=args.target_tokens)
    print(f"[fused] {ctag}: {len(windows):,} windows from {n_st:,} stories, "
          f"{len(toks):,} rows ({time.time()-t0:.0f}s)", flush=True)
    occ = select_occurrences(toks, tok, lang, min_occ=args.min_occ, fixed_occ=args.fixed_occ,
                             occ_seed=args.occ_seed)
    print(f"[fused] {len(occ)} concepts kept (>= {args.min_occ} occ, equalized to "
          f"{args.fixed_occ})", flush=True)
    json.dump({"corpus_tag": ctag, "dataset": dataset_of(args.corpus_model), "lang": lang,
               "shuffle_seed": args.shuffle_seed, "n_rows": int(len(toks)),
               "n_windows": int(len(windows)), "n_stories_used": n_st,
               "concepts": [{"id": int(o["id"]), "word": o["word"], "L": int(o["L"]),
                             "n_total": int(o["n_total"])} for o in occ]},
              open(os.path.join(args.out_dir, f"occ_{ctag}.json"), "w"), ensure_ascii=False)

    per = windows.shape[1] - 1
    need = np.unique(np.concatenate([o["rows"] for o in occ]))
    row_ix = {int(r): k for k, r in enumerate(need)}
    win_of, pos_of = need // per, need % per + 1
    wins = np.unique(win_of)
    print(f"[fused] {len(need):,} rows in {len(wins):,} windows to run per model", flush=True)

    for m in args.models:
        out = os.path.join(args.out_dir, f"fused_{m}__{ctag}.npz")
        if args.skip_existing and os.path.exists(out):
            print(f"[fused] skip {m} (exists)")
            continue
        t1 = time.time()
        model, cfg = load_slm(C.CHECKPOINTS[m], device=C.DEVICE)
        assert cfg.block_size >= windows.shape[1], "block_size smaller than the 512 window"
        nL, d = cfg.n_layer + 1, cfg.n_embd
        R = np.zeros((len(need), nL, d), dtype=np.float32)
        for b in range(0, len(wins), args.batch):
            wb = wins[b:b + args.batch]
            x = torch.from_numpy(windows[wb]).long().to(C.DEVICE)
            A = all_layers(model, x)  # (nL, B, T, d) on device
            sel = np.flatnonzero(np.isin(win_of, wb))
            bi = torch.from_numpy(np.searchsorted(wb, win_of[sel])).to(C.DEVICE)
            pi = torch.from_numpy(pos_of[sel]).to(C.DEVICE)
            R[sel] = A[:, bi, pi, :].half().float().cpu().numpy().transpose(1, 0, 2)
        ids = np.array([o["id"] for o in occ], dtype=np.int64)

        def pool(rowsets):
            return np.stack([R[[row_ix[int(r)] for r in rs]].mean(0) for rs in rowsets], 1)

        last_rows = [(o["pos"] + o["L"] - 1)[(o["pos"] + o["L"] - 1) < len(toks)] for o in occ]
        first_rows = [o["pos"] for o in occ]
        sig_all = pool([o["rows"] for o in occ])     # (nL, n_c, d)
        sig_last = pool(last_rows)
        sig_first = pool(first_rows)
        extra = {}
        sae_path = os.path.join(args.sae_dir or "", f"{m}_layer3_batchtopk.pt")
        if args.sae_dir and os.path.exists(sae_path):
            from featutil import load_sae
            sae, blob = load_sae(sae_path, C.DEVICE)
            Z = sae.encode(torch.from_numpy(R[:, 4, :]).to(C.DEVICE) * blob["scale"]).cpu().numpy()
            extra["sae_all"] = np.stack([Z[[row_ix[int(r)] for r in o["rows"]]].mean(0) for o in occ])
            extra["sae_last"] = np.stack([Z[[row_ix[int(r)] for r in rs]].mean(0) for rs in last_rows])
            extra["sae_scale"] = np.float64(blob["scale"])
        np.savez(out, concept_ids=ids, layers=np.arange(-1, cfg.n_layer),
                 sig_all=sig_all.astype(np.float32), sig_last=sig_last.astype(np.float32),
                 sig_first=sig_first.astype(np.float32),
                 n_occ_used=np.array([len(o["pos"]) for o in occ]),
                 L=np.array([o["L"] for o in occ]), n_total=np.array([o["n_total"] for o in occ]),
                 model=m, corpus_tag=ctag, lang=lang, n_layer=cfg.n_layer, d_model=d, **extra)
        print(f"[fused] {m}: {nL} layers x {len(occ)} concepts{' + SAE' if extra else ''} "
              f"-> {out} ({time.time()-t1:.0f}s)", flush=True)
        del model, R
        if C.DEVICE == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
