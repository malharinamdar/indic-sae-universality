"""CPU-only answers to reviewer T8L9 Q2 (what differs between the 129 and 70 concept
subsets) and Q3 (do dead random-SAE features break floor vs trained comparability),
plus a direct test of the floor mechanism (subword token count -> shared mean direction).

  python local_q2_q3_mechanism.py <repo_dir> <out_json>

<repo_dir> = blackboxnlp-anon-repo (needs results/*.npz and lexicons/).
Needs numpy, scipy, transformers (tokenizer only; sarvamai/sarvam-1 in the HF cache).
"""
import json
import os
import sys

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

REPO, OUT = sys.argv[1], sys.argv[2]
RES = os.path.join(REPO, "results")


def load(tag):
    z = np.load(os.path.join(RES, f"concept_sig_{tag}.npz"), allow_pickle=True)
    return list(z["concept_ids"]), z["signatures"].astype(np.float64)


def concepts():
    lex = os.path.join(REPO, "lexicons")
    mr = json.load(open(os.path.join(lex, "marathi_prompt-elements.json")))["nouns"]
    bn = json.load(open(os.path.join(lex, "bangla_prompt-elements.json")))["nouns"]
    hi = json.load(open(os.path.join(lex, "hindi_lex_map.json")))
    return {i: {"marathi": mr[i], "bengali": bn[i], "hindi": hi.get(mr[i])}
            for i in range(min(len(mr), len(bn)))}


def cos_rsm(X, center=False):
    if center:
        X = X - X.mean(0, keepdims=True)
    s = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return s @ s.T


def upper(M):
    return M[np.triu_indices(len(M), k=1)]


def rsa(A, B, center=False):
    return spearmanr(upper(cos_rsm(A, center)), upper(cos_rsm(B, center))).correlation


def partial_rsa(A, B, nuis_a, nuis_b, center=False):
    """Spearman RSA between A and B after regressing (ranked) nuisance RDM vectors
    out of each side; nuis_* are lists of n x n matrices built for that side's language."""
    ya, yb = rankdata(upper(cos_rsm(A, center))), rankdata(upper(cos_rsm(B, center)))

    def resid(y, Ns):
        X = np.column_stack([np.ones_like(y)] + [rankdata(upper(N)) for N in Ns])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta

    ra, rb = resid(ya, nuis_a), resid(yb, nuis_b)
    return float(np.corrcoef(ra, rb)[0, 1])


def hub(X):
    mu = X.mean(0)
    return (X @ mu) / (np.linalg.norm(X, axis=1) * np.linalg.norm(mu) + 1e-12)


def beng_to_deva(s):
    # Bengali and Devanagari Unicode blocks share the ISCII layout: same offset per letter.
    return "".join(chr(ord(c) - 0x80) if 0x0980 <= ord(c) <= 0x09FF else c for c in s)


def norm_edit_sim(a, b):
    m, n = len(a), len(b)
    d = np.arange(n + 1)
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return 1 - d[n] / max(m, n, 1)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("sarvamai/sarvam-1")
    C = concepts()
    ntok = lambda w: len(tok(w, add_special_tokens=False)["input_ids"]) if w else np.nan

    sig = {t: load(t) for t in ["hindi", "marathi", "bengali", "random_hindi", "random_marathi",
                                "random_bengali", "random_hindi_b", "random_marathi_b",
                                "random_bengali_b", "marathi_raw", "bengali_raw",
                                "random_marathi_raw", "random_bengali_raw"]}

    mb_tags = ["marathi", "bengali", "random_marathi", "random_bengali",
               "random_marathi_b", "random_bengali_b"]
    full = sorted(set.intersection(*[set(sig[t][0]) for t in mb_tags]))
    h129 = set(sig["hindi"][0]) & set(sig["random_hindi"][0])
    s129 = [c for c in full if c in h129]
    s70 = [c for c in full if c not in h129]
    unmapped = [c for c in s70 if C[c]["hindi"] is None]

    def get(tag, ids):
        cid, S = sig[tag]
        return S[[cid.index(c) for c in ids]]

    # ---------- Q2: descriptive statistics, 129 vs 70 ----------
    feats = {}
    for c in full:
        w = C[c]
        feats[c] = {
            "mr_chars": len(w["marathi"]), "bn_chars": len(w["bengali"]),
            "mr_tokens": ntok(w["marathi"]), "bn_tokens": ntok(w["bengali"]),
            "mr_bn_translit_sim": norm_edit_sim(w["marathi"], beng_to_deva(w["bengali"])),
            "mr_bn_same_token_count": int(ntok(w["marathi"]) == ntok(w["bengali"])),
        }
    for tag in ["random_marathi", "random_bengali", "marathi", "bengali"]:
        h = hub(get(tag, full))
        for c, v in zip(full, h):
            feats[c][f"hub_{tag}"] = float(v)

    q2 = {"n_full": len(full), "n_129": len(s129), "n_70": len(s70),
          "n_70_unmapped": len(unmapped), "n_70_mapped_below_threshold": len(s70) - len(unmapped),
          "features": {}}
    for k in feats[full[0]]:
        a = np.array([feats[c][k] for c in s129], float)
        b = np.array([feats[c][k] for c in s70], float)
        p = mannwhitneyu(a, b).pvalue
        q2["features"][k] = {"mean_129": a.mean(), "mean_70": b.mean(),
                             "median_129": float(np.median(a)), "median_70": float(np.median(b)),
                             "mannwhitney_p": float(p)}
    # Holm correction over the descriptive family (these tests are exploratory)
    ks = list(q2["features"]); ps = np.array([q2["features"][k]["mannwhitney_p"] for k in ks])
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    for k, a in zip(ks, adj):
        q2["features"][k]["holm_p"] = float(a)
    # cross-language agreement of the per-concept quantities, per subset
    q2["cross_lang_spearman"] = {}
    for name, ids in [("129", s129), ("70", s70), ("full", full)]:
        row = {}
        for k1, k2 in [("mr_tokens", "bn_tokens"), ("mr_chars", "bn_chars"),
                       ("hub_random_marathi", "hub_random_bengali"), ("hub_marathi", "hub_bengali")]:
            row[f"{k1}~{k2}"] = spearmanr([feats[c][k1] for c in ids],
                                          [feats[c][k2] for c in ids]).correlation
        q2["cross_lang_spearman"][name] = row

    # ---------- floor mechanism: does token count explain the uncentered floor? ----------
    def tokcount_rdms(ids, lang_key):
        L = np.array([feats[c][lang_key] for c in ids], float)
        return [L[:, None] + L[None, :], np.abs(L[:, None] - L[None, :])]

    mech = {}
    for name, ids in [("full", full), ("129", s129), ("70", s70)]:
        Nm, Nb = tokcount_rdms(ids, "mr_tokens"), tokcount_rdms(ids, "bn_tokens")
        row = {}
        for label, ta, tb in [("trained", "marathi", "bengali"),
                              ("floorA", "random_marathi", "random_bengali"),
                              ("floorB", "random_marathi_b", "random_bengali_b"),
                              ("trained_raw", "marathi_raw", "bengali_raw"),
                              ("floorA_raw", "random_marathi_raw", "random_bengali_raw")]:
            ids_ok = [c for c in ids if c in sig[ta][0] and c in sig[tb][0]]
            if len(ids_ok) != len(ids):
                continue
            A, B = get(ta, ids), get(tb, ids)
            row[label] = {"rsa": rsa(A, B), "rsa_centered": rsa(A, B, True),
                          "partial_rsa_tokcount": partial_rsa(A, B, Nm, Nb),
                          "partial_rsa_tokcount_centered": partial_rsa(A, B, Nm, Nb, True)}
            # the hub (cos-to-mean) RDM = outer product of per-concept hub scores
            ha, hb = hub(A), hub(B)
            row[label]["partial_rsa_hub"] = partial_rsa(A, B, [np.outer(ha, ha)], [np.outer(hb, hb)])
            # within-model: how much of each model's own RSM is token count + hub?
            row[label]["within_rsm_vs_tokcount_sum_a"] = spearmanr(
                upper(cos_rsm(A)), upper(Nm[0])).correlation
        mech[name] = row

    # ---------- Q3: dead features ----------
    q3 = {}
    for tag in ["hindi", "marathi", "bengali", "random_hindi", "random_marathi", "random_bengali"]:
        _, S = sig[tag]
        alive = (np.abs(S) > 0).any(0)
        Sc = S[:, alive]
        ev = np.linalg.eigvalsh(np.cov(Sc.T))
        ev = np.clip(ev, 0, None)
        mu = S.mean(0)
        frac_mean = float(np.mean((S @ mu) ** 2 / (np.linalg.norm(S, axis=1) ** 2 * (mu @ mu))))
        q3[tag] = {"d_hidden": S.shape[1], "alive_on_probe": int(alive.sum()),
                   "dead_on_probe_frac": float(1 - alive.mean()),
                   "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
                   "mean_cos2_to_mean_signature": frac_mean}
    # trained M-B rho when the trained SAE is cut to the random SAE's alive count (random
    # feature subsets): if rho barely moves, the dead-feature mismatch is not what separates
    # trained from floor.
    A, B = get("marathi", full), get("bengali", full)
    nA = q3["random_marathi"]["alive_on_probe"]
    nB = q3["random_bengali"]["alive_on_probe"]
    rng = np.random.default_rng(0)
    sub = []
    for _ in range(200):
        fa = rng.choice(A.shape[1], nA, replace=False)
        fb = rng.choice(B.shape[1], nB, replace=False)
        sub.append(rsa(A[:, fa], B[:, fb]))
    q3["trained_MB_full_rsa"] = rsa(A, B)
    q3["trained_MB_rsa_subsampled_to_random_alive_count"] = {
        "mean": float(np.mean(sub)), "sd": float(np.std(sub)),
        "min": float(np.min(sub)), "max": float(np.max(sub)), "draws": 200}
    # floors computed on alive features only (dead columns are all-zero, so cosine and
    # rank-RSA are unchanged by construction -- report it to make the point explicit)
    FA, FB = get("random_marathi", full), get("random_bengali", full)
    aA, aB = (np.abs(FA) > 0).any(0), (np.abs(FB) > 0).any(0)
    q3["floorA_MB_rsa_all_features"] = rsa(FA, FB)
    q3["floorA_MB_rsa_alive_only"] = rsa(FA[:, aA], FB[:, aB])
    # what fraction of each random signature is carried by its top-k features?
    for tag in ["random_marathi", "marathi"]:
        S = get(tag, full)
        mass = np.sort(np.abs(S).mean(0))[::-1]
        q3[f"{tag}_top10_feature_mass_share"] = float(mass[:10].sum() / mass.sum())
        q3[f"{tag}_top50_feature_mass_share"] = float(mass[:50].sum() / mass.sum())
    # floor after dropping the top-k always-on features of each random SAE
    for k in (5, 10, 25, 50):
        ka = np.argsort(np.abs(FA).mean(0))[::-1][:k]
        kb = np.argsort(np.abs(FB).mean(0))[::-1][:k]
        q3[f"floorA_MB_rsa_drop_top{k}"] = rsa(np.delete(FA, ka, 1), np.delete(FB, kb, 1))
        ta = np.argsort(np.abs(A).mean(0))[::-1][:k]
        tb = np.argsort(np.abs(B).mean(0))[::-1][:k]
        q3[f"trained_MB_rsa_drop_top{k}"] = rsa(np.delete(A, ta, 1), np.delete(B, tb, 1))

    out = {"q2_descriptives_129_vs_70": q2, "floor_mechanism_partial_rsa": mech,
           "q3_dead_features": q3,
           "per_concept": {int(c): {**C[c], **feats[c], "in_129": c in h129} for c in full}}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)

    print(f"sets: full {len(full)}, 129 {len(s129)}, 70 {len(s70)} ({len(unmapped)} unmapped)")
    print("\nQ2  feature (descriptive)       129 mean   70 mean   MWU p    Holm p")
    for k, v in q2["features"].items():
        print(f"    {k:28s} {v['mean_129']:8.3f}  {v['mean_70']:8.3f}  {v['mannwhitney_p']:.3g}  {v['holm_p']:.3g}")
    print("\nQ2  cross-language Spearman of per-concept quantities")
    for name, row in q2["cross_lang_spearman"].items():
        print("   ", name, {k: round(v, 3) for k, v in row.items()})
    print("\nMECHANISM  (uncentered rsa | centered | partial on token count | partial hub)")
    for name, row in mech.items():
        for lab, r in row.items():
            print(f"    {name:4s} {lab:12s} {r['rsa']:.3f} | {r['rsa_centered']:.3f} | "
                  f"{r['partial_rsa_tokcount']:.3f} | {r['partial_rsa_hub']:.3f}   "
                  f"(own RSM vs L_i+L_j: {r['within_rsm_vs_tokcount_sum_a']:.3f})")
    print("\nQ3")
    for k, v in q3.items():
        print("   ", k, v)


if __name__ == "__main__":
    main()
