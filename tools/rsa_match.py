"""RSA between two models' concept signatures: Spearman correlation of the
concept x concept cosine-similarity matrices on the concept intersection,
with a concept-label permutation null.

  python -m tools.rsa_match --a concept_sig_marathi.npz --b concept_sig_bengali.npz --label M-B
"""
import argparse
import os

import numpy as np
from scipy.stats import spearmanr

from src import config as C
from src.signatures import load_signatures


def sim_matrix(sig):
    s = sig / (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-8)
    return s @ s.T


def upper(m):
    return m[np.triu_indices_from(m, k=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label", default="pair")
    ap.add_argument("--perms", type=int, default=5000)
    ap.add_argument("--exclude-with", nargs="*", default=[],
                    help="drop the concepts shared by all of these signature files "
                         "(e.g. the Hindi pair's set, leaving the other 70 concepts)")
    ap.add_argument("--positional", action="store_true",
                    help="skip the Bengali alignment (Appendix A.1 comparison only)")
    args = ap.parse_args()

    load = lambda p: load_signatures(p, positional=args.positional)
    (ida, sa), (idb, sb) = load(args.a), load(args.b)
    common = sorted(set(ida) & set(idb))
    if args.exclude_with:
        drop = set.intersection(*[set(load(f)[0]) for f in args.exclude_with])
        common = [c for c in common if c not in drop]
    if len(common) < 10:
        print(f"[rsa] only {len(common)} shared concepts — too few to test.")
        return
    sa = sa[[ida.index(c) for c in common]]
    sb = sb[[idb.index(c) for c in common]]

    Ma, Mb = sim_matrix(sa), sim_matrix(sb)
    ua = upper(Ma)
    rho = spearmanr(ua, upper(Mb)).correlation

    rng = np.random.default_rng(0)
    n = len(common)
    null = np.empty(args.perms)
    for k in range(args.perms):
        perm = rng.permutation(n)
        null[k] = spearmanr(ua, upper(Mb[np.ix_(perm, perm)])).correlation
    p = (1 + int(np.sum(null >= rho))) / (1 + args.perms)

    print("=" * 56)
    print(f"RSA ({args.label}):  shared concepts = {n}")
    print(f"  Spearman rho      = {rho:.3f}")
    print(f"  permutation-null  = {null.mean():.3f} ± {null.std():.3f}")
    print(f"  p-value           = {p:.4f}")
    print(f"  VERDICT: {'SIGNIFICANT convergence' if p < 0.05 else 'NO significant convergence'}")
    print("=" * 56)

    out = os.path.join(C.SAE_CKPT_DIR, f"rsa_{args.label}.json")
    import json
    rec = {"label": args.label, "n_concepts": n, "rho": float(rho),
           "null_mean": float(null.mean()), "null_sd": float(null.std()), "p": p}
    if args.exclude_with:
        rec["exclude_with"] = args.exclude_with
    json.dump(rec, open(out, "w"), indent=2)
    print(f"[rsa] saved -> {out}")


if __name__ == "__main__":
    main()
