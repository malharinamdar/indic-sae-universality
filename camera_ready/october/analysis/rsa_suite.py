"""Analysis suite for the SRW follow-up. Implements PREREG.md; CPU only (numpy, scipy,
transformers tokenizer for subword counts).

  python rsa_suite.py --data <dir with concept_sig_*.npz, fused/, cooc/> \
                      --released <blackboxnlp-anon-repo/results> --lex <.../lexicons> \
                      --out <results_dir> [--boots 10000] [--only E1,E3]

Every analysis skips itself (with a note) when its inputs are not there yet.

Measures: M0 uncentered cosine RSA, M1 concept-centered cosine RSA, M2 token-count partial
RSA. Bootstraps resample concepts (and floor draws where there are several); M1 is
recentred inside every resample; duplicate concept pairs created by resampling are dropped
for every measure (the released rsa_diff kept them; that changes CIs by < 0.01).
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import rankdata

LANGS = ("hindi", "marathi", "bengali")
AB = {"hindi": "H", "marathi": "M", "bengali": "B"}
PT_DRAWS = ("", "_b", "_c", "_d", "_e", "_f", "_g", "_h", "_i", "_j")   # "" = released draw a
NG_DRAWS = ("_nga", "_ngb", "_ngc")


# ----------------------------------------------------------------------------- loading
class Store:
    def __init__(self, data, released, lex):
        self.data, self.released, self.lex = data, released, lex
        self._tok = None
        self._L = {}

    def _find(self, fname):
        for d in (self.data, self.released):
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p
        return None

    def sig(self, tag, space="sae"):
        """concept_sig_<tag>.npz (sae) / concept_sig_<tag>_raw.npz (raw). Released tags for
        trained models are hindi/marathi/bengali; regenerated ones are <lang>_54M."""
        p = self._find(f"concept_sig_{tag}{'_raw' if space == 'raw' else ''}.npz")
        if p is None:
            return None
        z = np.load(p, allow_pickle=True)
        return list(map(int, z["concept_ids"])), z["signatures"].astype(np.float64)

    def _fz(self, model, corpus):
        """Decoded fused file, loaded once and cached (E5 reads each file many times)."""
        if not hasattr(self, "_fcache"):
            self._fcache = {}
        key = (model, corpus)
        if key not in self._fcache:
            hits = glob.glob(os.path.join(self.data, "fused", f"fused_{model}__{corpus}.npz"))
            if not hits:
                self._fcache[key] = None
            else:
                z = np.load(hits[0], allow_pickle=True)
                self._fcache[key] = {k: z[k] for k in z.files if k in
                                     ("concept_ids", "layers", "sig_all", "sig_last", "sig_first", "sae_all", "sae_last")}
        return self._fcache[key]

    def fused(self, model, corpus, layer=3, pool="all"):
        z = self._fz(model, corpus)
        if z is None:
            return None
        ids = list(map(int, z["concept_ids"]))
        if pool.startswith("sae"):
            k = "sae_all" if pool == "sae_all" else "sae_last"
            return (ids, z[k].astype(np.float64)) if k in z else None
        li = list(z["layers"]).index(layer)
        return ids, z[f"sig_{pool}"][li].astype(np.float64)

    def fused_layers(self, model, corpus):
        z = self._fz(model, corpus)
        return list(z["layers"]) if z is not None else []

    def L(self, lang):
        """Sarvam subword count of each concept's word in `lang` (concept id -> L)."""
        if lang not in self._L:
            if self._tok is None:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained("sarvamai/sarvam-1")
            mr = json.load(open(os.path.join(self.lex, "marathi_prompt-elements.json")))["nouns"]
            bn = json.load(open(os.path.join(self.lex, "bangla_prompt-elements.json")))["nouns"]
            hi = json.load(open(os.path.join(self.lex, "hindi_lex_map.json")))
            words = {"marathi": mr, "bengali": bn, "hindi": [hi.get(w) for w in mr]}[lang]
            self._L[lang] = {i: len(self._tok(w, add_special_tokens=False)["input_ids"])
                             for i, w in enumerate(words[:min(len(mr), len(bn))]) if w}
        return self._L[lang]


# ----------------------------------------------------------------------------- measures
class G:
    """Gram matrix of an aligned signature matrix; every measure below is computed from it,
    so a bootstrap resample costs O(n^2) instead of O(n^2 d)."""
    def __init__(self, S):
        self.g = S @ S.T


def _cos_from_gram(g):
    d = np.sqrt(np.clip(np.diag(g), 1e-24, None))
    return g / d[:, None] / d[None, :]


def _sub(gram, idx, center):
    g = gram.g[np.ix_(idx, idx)]
    if center:   # recentre on the resampled multiset's own mean
        s = gram.g[:, idx].mean(1)[idx]
        g = g - s[:, None] - s[None, :] + s.mean()
    return _cos_from_gram(g)


def _pairs(idx):
    i, j = np.triu_indices(len(idx), k=1)
    keep = idx[i] != idx[j]
    return i[keep], j[keep]


def _resid(y, Ns):
    X = np.column_stack([np.ones_like(y)] + [rankdata(n) for n in Ns])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def rho(A, B, idx, measure, La=None, Lb=None):
    """A, B: Gram objects (or raw (n, d) matrices) aligned on the same concepts; idx:
    concept indices (with repeats for a bootstrap). La/Lb: subword counts (n,) for M2."""
    A = A if isinstance(A, G) else G(A)
    B = B if isinstance(B, G) else G(B)
    i, j = _pairs(idx)
    ya = rankdata(_sub(A, idx, measure == "M1")[i, j])
    yb = rankdata(_sub(B, idx, measure == "M1")[i, j])
    if measure == "M2":
        la, lb = La[idx], Lb[idx]
        ya = _resid(ya, [la[i] + la[j], np.abs(la[i] - la[j])])
        yb = _resid(yb, [lb[i] + lb[j], np.abs(lb[i] - lb[j])])
    ya, yb = ya - ya.mean(), yb - yb.mean()
    return float(ya @ yb / np.sqrt((ya @ ya) * (yb @ yb)))


def _rsm(X, center):
    if center:
        X = X - X.mean(0, keepdims=True)
    s = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return s @ s.T


def align(sigs, extra_ids=()):
    """sigs: list of (ids, S). Returns common concept ids and the aligned matrices."""
    common = set(sigs[0][0])
    for ids, _ in sigs[1:]:
        common &= set(ids)
    for e in extra_ids:
        common &= set(e)
    common = sorted(common)
    return common, [S[[ids.index(c) for c in common]] for ids, S in sigs]


def ci(d, m=1):
    a = 0.05 / m
    return [float(x) for x in np.percentile(d, [100 * a / 2, 100 * (1 - a / 2)])]


# ----------------------------------------------------------------------------- core test
def floor_test(trained, floors, measure, langs, store, boots, seed=0, extra_ids=()):
    """trained = (sigA, sigB); floors = [(sigA_k, sigB_k), ...]. Delta vs mean floor, with
    concepts and draws resampled jointly."""
    allsig = [trained[0], trained[1]] + [s for f in floors for s in f]
    common, M = align(allsig, extra_ids)
    n, K = len(common), len(floors)
    A, B = G(M[0]), G(M[1])
    F = [(G(M[2 + 2 * k]), G(M[3 + 2 * k])) for k in range(K)]
    La = np.array([store.L(langs[0]).get(c, 1) for c in common], float)
    Lb = np.array([store.L(langs[1]).get(c, 1) for c in common], float)
    full = np.arange(n)
    rt = rho(A, B, full, measure, La, Lb)
    rf = np.array([rho(fa, fb, full, measure, La, Lb) for fa, fb in F])
    rng = np.random.default_rng(seed)
    if boots == 0:
        nan2 = [float("nan")] * 2
        return {"n": n, "K": K, "rho_trained": rt, "floors": rf.tolist(),
                "floor_mean": float(rf.mean()), "floor_sd": float(rf.std(ddof=1)) if K > 1 else None,
                "floor_min": float(rf.min()), "floor_max": float(rf.max()),
                "delta": float(rt - rf.mean()), "ci95": nan2, "ci_m3": nan2, "ci_m10": nan2,
                "trained_rank_among_floors": int((rf < rt).sum()), "concepts": common}
    d = np.empty(boots)
    for k in range(boots):
        idx = rng.integers(0, n, n)
        draws = rng.integers(0, K, K)
        fl = {j: rho(*F[j], idx, measure, La, Lb) for j in set(draws.tolist())}
        d[k] = rho(A, B, idx, measure, La, Lb) - np.mean([fl[j] for j in draws])
    return {"n": n, "K": K, "rho_trained": rt, "floors": rf.tolist(),
            "floor_mean": float(rf.mean()), "floor_sd": float(rf.std(ddof=1)) if K > 1 else None,
            "floor_min": float(rf.min()), "floor_max": float(rf.max()),
            "delta": float(rt - rf.mean()), "ci95": ci(d), "ci_m3": ci(d, 3), "ci_m10": ci(d, 10),
            "trained_rank_among_floors": int((rf < rt).sum()), "concepts": common}


# ----------------------------------------------------------------------------- E1 / E2
def pair_tags(a, b, draws, space, store):
    """Released trained tags + floor tag pairs for the given draw suffixes (those present)."""
    ta, tb = store.sig(a, space), store.sig(b, space)
    fl = []
    for d in draws:
        fa, fb = store.sig(f"random_{a}{d}", space), store.sig(f"random_{b}{d}", space)
        if fa is not None and fb is not None:
            fl.append(((fa, fb), d or "_a"))
    return ta, tb, fl


def E1_E2(store, boots, out):
    res = {}
    hidx = None
    h, rh = store.sig("hindi"), store.sig("random_hindi")
    if h and rh:
        hidx = (h[0], rh[0])
    for space in ("sae", "raw"):
        for init, draws in (("pytorch", PT_DRAWS), ("nanogpt", NG_DRAWS)):
            for a, b, sub in (("hindi", "marathi", None), ("hindi", "bengali", None),
                              ("marathi", "bengali", None), ("marathi", "bengali", "129")):
                ta, tb, fl = pair_tags(a, b, draws, space, store)
                if ta is None or tb is None or len(fl) == 0:
                    continue
                extra = hidx if sub == "129" else ()
                name = f"{AB[a]}-{AB[b]}{'_129' if sub else ''}"
                for meas in ("M0", "M1", "M2"):
                    r = floor_test((ta, tb), [f for f, _ in fl], meas, (a, b), store, boots,
                                   extra_ids=extra)
                    r["draws"] = [d for _, d in fl]
                    r.pop("concepts")
                    res[f"{space}|{init}|{name}|{meas}"] = r
    json.dump(res, open(os.path.join(out, "E1_E2_floors.json"), "w"), indent=1)
    print("\nE1/E2  floors (K draws) | trained | floor mean+-sd [min,max] | delta | m=3 CI | m=10 CI")
    for k, r in res.items():
        sd = f"{r['floor_sd']:.3f}" if r["floor_sd"] is not None else "  -  "
        print(f"  {k:32s} K={r['K']:2d} n={r['n']:3d} | {r['rho_trained']:.3f} | {r['floor_mean']:.3f}+-{sd} "
              f"[{r['floor_min']:.3f},{r['floor_max']:.3f}] | {r['delta']:+.3f} | "
              f"[{r['ci_m3'][0]:+.3f},{r['ci_m3'][1]:+.3f}] | [{r['ci_m10'][0]:+.3f},{r['ci_m10'][1]:+.3f}]")


# ----------------------------------------------------------------------------- E3 (H2)
def E3(store, boots, out, space="sae"):
    T = {"hi4o": store.sig("hindi", space), "mr4o": store.sig("marathi", space),
         "bn4o": store.sig("bengali", space), "hiTR": store.sig("hindi_tr", space),
         "bnTR": store.sig("bengali_tr", space)}
    # 4o floors: the first 3 available PyTorch-init draws (SAE: a, b, c as pre-registered;
    # raw: a, c, d because no raw signature was ever released for draw b -- noted deviation)
    FL = {"hi4o": [store.sig(f"random_hindi{d}", space) for d in PT_DRAWS],
          "mr4o": [store.sig(f"random_marathi{d}", space) for d in PT_DRAWS],
          "bn4o": [store.sig(f"random_bengali{d}", space) for d in PT_DRAWS],
          "hiTR": [store.sig(f"random_hindi_tr_{d}", space) for d in ("a", "b", "c")],
          "bnTR": [store.sig(f"random_bengali_tr_{d}", space) for d in ("a", "b", "c")]}
    if T["hiTR"] is None or T["bnTR"] is None:
        print(f"\nE3 ({space}): translated-model signatures not there yet -- skipped")
        return
    FL = {k: [f for f in v if f is not None] for k, v in FL.items()}
    short = {k: len(v) for k, v in FL.items() if len(v) < 3}
    print(f"\nE3 ({space}) floor draws available per corpus: " + ", ".join(f"{k}={len(v)}" for k, v in FL.items()))
    if short:
        print(f"E3 ({space}): fewer than the pre-registered 3 floor draws for {short} -- NOT run")
        return
    FL = {k: v[:3] for k, v in FL.items()}
    lang = {"hi4o": "hindi", "hiTR": "hindi", "mr4o": "marathi", "bn4o": "bengali", "bnTR": "bengali"}
    cells = {"H-B 4o/4o": ("hi4o", "bn4o"), "H-B 4o/TR": ("hi4o", "bnTR"), "H-B TR/4o": ("hiTR", "bn4o"),
             "H-B TR/TR": ("hiTR", "bnTR"), "M-B 4o/4o": ("mr4o", "bn4o"), "M-B 4o/TR": ("mr4o", "bnTR"),
             "H-M 4o/4o": ("hi4o", "mr4o"), "H-M TR/4o": ("hiTR", "mr4o"),
             "H-H 4o/TR (within-lang)": ("hi4o", "hiTR"), "B-B 4o/TR (within-lang)": ("bn4o", "bnTR")}
    contrasts = {"G1 H-B swap B": ("H-B 4o/4o", "H-B 4o/TR"), "G2 H-B swap H": ("H-B 4o/4o", "H-B TR/4o"),
                 "G3 M-B swap B": ("M-B 4o/4o", "M-B 4o/TR"), "G4 H-M swap H": ("H-M 4o/4o", "H-M TR/4o")}
    res = {"space": space}
    for meas in ("M1", "M0", "M2"):
        # one concept set per contrast family: intersection over every model in it
        fam = {"G1 H-B swap B": ["hi4o", "bn4o", "bnTR"], "G2 H-B swap H": ["hi4o", "hiTR", "bn4o"],
               "G3 M-B swap B": ["mr4o", "bn4o", "bnTR"], "G4 H-M swap H": ["hi4o", "hiTR", "mr4o"],
               "2x2 H-B": ["hi4o", "hiTR", "bn4o", "bnTR"]}
        out_m = {}
        for fname, members in fam.items():
            sigs = [T[m] for m in members] + [f for m in members for f in FL[m]]
            common, _ = align(sigs)
            n = len(common)

            GT = {m: G(T[m][1][[T[m][0].index(c) for c in common]]) for m in members}
            GF = {m: [G(f[1][[f[0].index(c) for c in common]]) for f in FL[m]] for m in members}

            def get(m):
                return GT[m]

            def getf(m):
                return GF[m]

            need = [c for c, (x, y) in cells.items() if x in members and y in members]
            Ls = {m: np.array([store.L(lang[m]).get(c, 1) for c in common], float) for m in members}
            rng = np.random.default_rng(0)
            full = np.arange(n)

            def delta(cell, idx, pick):
                x, y = cells[cell]
                rt = rho(get(x), get(y), idx, meas, Ls[x], Ls[y])
                fx, fy = getf(x), getf(y)          # exactly 3 draws each (checked above)
                ks = pick if pick is not None else range(3)
                rf = np.mean([rho(fx[j], fy[j], idx, meas, Ls[x], Ls[y]) for j in ks])
                return rt, rf, rt - rf

            point = {c: delta(c, full, None) for c in need}
            boot = {c: np.empty(boots) for c in need}
            for b in range(boots):
                idx = rng.integers(0, n, n)
                pick = rng.integers(0, 3, 3)
                for c in need:
                    boot[c][b] = delta(c, idx, pick)[2]
            row = {"n": n, "cells": {c: {"rho_trained": point[c][0], "floor_mean": point[c][1],
                                         "delta": point[c][2], "ci95": ci(boot[c])} for c in need}}
            if fname in contrasts:
                s, x = contrasts[fname]
                g = boot[s] - boot[x]
                row["G"] = {"est": point[s][2] - point[x][2], "ci95": ci(g),
                            "share_of_same_gen_delta": (point[s][2] - point[x][2]) / point[s][2]
                            if point[s][2] else None}
                row["_boot_G"] = g
                row["_boot_same"] = boot[s]
            else:
                inter = 0.5 * (boot["H-B 4o/4o"] + boot["H-B TR/TR"]) - 0.5 * (boot["H-B 4o/TR"] + boot["H-B TR/4o"])
                row["interaction"] = {"est": 0.5 * (point["H-B 4o/4o"][2] + point["H-B TR/TR"][2])
                                      - 0.5 * (point["H-B 4o/TR"][2] + point["H-B TR/4o"][2]),
                                      "ci95": ci(inter)}
            out_m[fname] = row
        # pooled primary estimand (different concept sets per contrast -> pool the bootstrap draws)
        Gs = [out_m[f]["_boot_G"] for f in contrasts]
        Ss = [out_m[f]["_boot_same"] for f in contrasts]
        gp = np.mean(Gs, 0)
        est = float(np.mean([out_m[f]["G"]["est"] for f in contrasts]))
        same = float(np.mean([out_m[f]["cells"][contrasts[f][0]]["delta"] for f in contrasts]))
        out_m["G_pool"] = {"est": est, "ci95": ci(gp), "H2_share": est / same if same else None,
                           "H2_share_ci95": ci(gp / np.mean(Ss, 0))}
        for f in contrasts:
            out_m[f].pop("_boot_G")
            out_m[f].pop("_boot_same")
        # validity gate (PREREG): TR models must converge with something
        gate = {}
        tt = out_m["2x2 H-B"]["cells"]["H-B TR/TR"]
        gate["TR/TR H-B ci95 above 0"] = tt["ci95"][0] > 0
        res[meas] = out_m
        res[meas]["validity_gate"] = gate
    # within-language cross-generator cells (validity gate members) on their own concept sets
    for meas in ("M1",):
        for cell in ("H-H 4o/TR (within-lang)", "B-B 4o/TR (within-lang)"):
            x, y = cells[cell]
            r = floor_test((T[x], T[y]), list(zip(FL[x], FL[y])), meas, (lang[x], lang[y]), store,
                           max(boots // 5, 500))
            r.pop("concepts")
            res[meas]["validity_gate"][f"{cell} ci95 above 0"] = r["ci95"][0] > 0
            res[meas][cell] = r
    json.dump(res, open(os.path.join(out, f"E3_H2_{space}.json"), "w"), indent=1, default=float)
    print(f"\nE3  H2 cross-generator ({space}); primary = M1")
    for meas in ("M1", "M0", "M2"):
        r = res[meas]
        gp = r["G_pool"]
        print(f"  [{meas}] G_pool = {gp['est']:+.3f} 95% [{gp['ci95'][0]:+.3f},{gp['ci95'][1]:+.3f}]  "
              f"H2 share = {gp['H2_share']:.2f} [{gp['H2_share_ci95'][0]:.2f},{gp['H2_share_ci95'][1]:.2f}]  "
              f"gate {r['validity_gate']}")
        for f in ("G1 H-B swap B", "G2 H-B swap H", "G3 M-B swap B", "G4 H-M swap H", "2x2 H-B"):
            row = r[f]
            cells_s = "  ".join(f"{c}: {v['delta']:+.3f}" for c, v in row["cells"].items())
            tail = (f"G={row['G']['est']:+.3f} [{row['G']['ci95'][0]:+.3f},{row['G']['ci95'][1]:+.3f}]"
                    if "G" in row else f"interaction={row['interaction']['est']:+.3f} "
                    f"[{row['interaction']['ci95'][0]:+.3f},{row['interaction']['ci95'][1]:+.3f}]")
            print(f"     {f:14s} n={row['n']:3d}  {cells_s}  ->  {tail}")


# ----------------------------------------------------------------------------- E5/E6/E8 (fused)
CORPUS = {"hindi": "hindi-generated-s101", "marathi": "marathi-generated-s202", "bengali": "beng-generated-s303"}
ARCH_MAIN = {"": 3, "_l6e64": 3, "_l12e512": 6, "_l7e1024": 3}


def fused_floor_set(lang, arch, init):
    if arch == "":
        draws = PT_DRAWS if init == "pytorch" else NG_DRAWS
        return [f"random_{lang}{d}" for d in draws]
    return [f"random_{lang}{arch}_{d}" for d in (("a", "b") if init == "pytorch" else ("c",))]


def _main_row(args):
    key, pair, fl, meas, langs, data, released, lex, boots = args
    st = Store(data, released, lex)
    r = floor_test(pair, fl, meas, langs, st, boots)
    r.pop("concepts")
    return key, r


def E5_E6_E8(store, boots, out):
    res, jobs = {}, []
    pairs = (("hindi", "marathi"), ("hindi", "bengali"), ("marathi", "bengali"))
    for arch in ("", "_l6e64", "_l12e512", "_l7e1024"):
        tr = {L: (f"{L}_54M" if arch == "" else f"{L}{arch}") for L in LANGS}
        layers = store.fused_layers(tr["hindi"], CORPUS["hindi"])
        if not layers:
            continue
        for a, b in pairs:
            for pool in ("all", "last", "first"):
                for layer in layers:
                    A = store.fused(tr[a], CORPUS[a], layer, pool)
                    B = store.fused(tr[b], CORPUS[b], layer, pool)
                    if A is None or B is None:
                        continue
                    for init in ("pytorch", "nanogpt"):
                        fl = []
                        for fa, fb in zip(fused_floor_set(a, arch, init), fused_floor_set(b, arch, init)):
                            x, y = store.fused(fa, CORPUS[a], layer, pool), store.fused(fb, CORPUS[b], layer, pool)
                            if x is not None and y is not None:
                                fl.append((x, y))
                        if not fl:
                            continue
                        main = layer == ARCH_MAIN[arch]
                        for meas in ("M0", "M1", "M2"):
                            key = f"{arch or '_l6e512'}|{AB[a]}-{AB[b]}|{pool}|L{layer}|{init}|{meas}"
                            if main and pool == "all":
                                jobs.append((key, (A, B), fl, meas, (a, b)))
                            else:
                                r = floor_test((A, B), fl, meas, (a, b), store, 0)
                                r.pop("concepts")
                                res[key] = r
    from concurrent.futures import ProcessPoolExecutor
    nb = min(boots, 1000)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for key, r in ex.map(_main_row, [(k, p, f, m, l, store.data, store.released, store.lex, nb)
                                         for k, p, f, m, l in jobs]):
            res[key] = r
    json.dump(res, open(os.path.join(out, "E5_E6_E8_layers_scale_pooling.json"), "w"), indent=1)
    print("\nE5/E6/E8  raw residual, fused probe (descriptive except main-layer 'all' rows)")
    for k, r in res.items():
        if ("|M1" in k or "|M0" in k) and not np.isnan(r["ci95"][0]):
            print(f"  {k:46s} K={r['K']:2d} n={r['n']:3d} trained {r['rho_trained']:.3f} floor "
                  f"{r['floor_mean']:.3f} delta {r['delta']:+.3f} 95% [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]")


# ----------------------------------------------------------------------------- E7 ceiling bracket
def E7(store, out):
    res = {}
    h, h1 = store.sig("hindi"), store.sig("hindi_seed1")
    if h and h1:
        common, (A, B) = align([h, h1])
        n = len(common)
        res["SAE-seed ceiling (released)"] = {m: rho(A, B, np.arange(n), m,
                                                     np.array([store.L('hindi').get(c, 1) for c in common], float),
                                                     np.array([store.L('hindi').get(c, 1) for c in common], float))
                                              for m in ("M0", "M1", "M2")}
    for L in LANGS:
        base = store.fused(f"{L}_54M", CORPUS[L], 3, "all")
        if base is None:
            continue
        Lc = store.L(L)
        for other, layers in ((f"{L}_l12e512", (6,)), (f"{L}_l7e1024", (3,)), (f"{L}_l6e64", (3,))):
            prof = store.fused_layers(other, CORPUS[L])
            for lay in prof:
                X = store.fused(other, CORPUS[L], lay, "all")
                common, (A, B) = align([base, X])
                la = np.array([Lc.get(c, 1) for c in common], float)
                res[f"{L}: 54M L3 x {other} L{lay}"] = {m: rho(A, B, np.arange(len(common)), m, la, la)
                                                        for m in ("M0", "M1", "M2")}
    for L, tr in (("hindi", "hindi_tr"), ("bengali", "bengali_tr")):
        a, b = store.sig(L), store.sig(tr)
        if a and b:
            common, (A, B) = align([a, b])
            la = np.array([store.L(L).get(c, 1) for c in common], float)
            res[f"{L}: 4o x TR (SAE, own corpora)"] = {m: rho(A, B, np.arange(len(common)), m, la, la)
                                                       for m in ("M0", "M1", "M2")}
    json.dump(res, open(os.path.join(out, "E7_ceiling_bracket.json"), "w"), indent=1)
    print("\nE7  ceiling bracket (within-language agreement)")
    for k, v in res.items():
        print(f"  {k:48s} " + "  ".join(f"{m} {x:.3f}" for m, x in v.items()))


# ----------------------------------------------------------------------------- E4 count model
def E4(store, boots, out):
    files = sorted(glob.glob(os.path.join(store.data, "cooc", "cooc_*.npz")))
    if not files:
        print("\nE4: count-model files not there yet -- skipped")
        return
    C = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        C[str(z["corpus_tag"])] = (list(map(int, z["concept_ids"])), z)
    res = {"data_level_rsa": {}, "commonality": {}}
    tags = sorted(C)

    def rsm_pick(tag, kind, common):
        ids, z = C[tag]
        M = z[kind]
        ix = [ids.index(c) for c in common]
        return M[np.ix_(ix, ix)]

    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = tags[i], tags[j]
            common = sorted(set(C[a][0]) & set(C[b][0]))
            iu = np.triu_indices(len(common), 1)
            row = {"n": len(common)}
            for kind in ("rsm_probe60", "rsm_probe60_centered", "rsm_all", "rsm_all_centered"):
                x, y = rsm_pick(a, kind, common)[iu], rsm_pick(b, kind, common)[iu]
                rx, ry = rankdata(x), rankdata(y)
                row[kind] = float(np.corrcoef(rx, ry)[0, 1])
            res["data_level_rsa"][f"{a} x {b}"] = row
    # commonality: trained cross-language RSM agreement vs the two corpora's count RSMs (M1)
    H4, M4, B4 = "hindi-generated-s101", "marathi-generated-s202", "beng-generated-s303"
    HT, BT = "hindi-translated-s111", "beng-translated-s313"
    trained = {H4: "hindi", M4: "marathi", B4: "bengali", HT: "hindi_tr", BT: "bengali_tr"}
    for a, b in ((H4, M4), (H4, B4), (M4, B4), (H4, BT), (HT, B4), (HT, BT), (M4, BT), (H4, HT), (B4, BT)):
        if a not in C or b not in C:
            continue
        sa, sb = store.sig(trained[a]), store.sig(trained[b])
        if sa is None or sb is None:
            continue
        common = sorted(set(C[a][0]) & set(C[b][0]) & set(sa[0]) & set(sb[0]))
        n = len(common)
        A = sa[1][[sa[0].index(c) for c in common]]
        B = sb[1][[sb[0].index(c) for c in common]]
        Ca, Cb = rsm_pick(a, "rsm_all_centered", common), rsm_pick(b, "rsm_all_centered", common)

        def stats(idx):
            i, j = _pairs(idx)
            ta, tb = _rsm(A[idx], True)[i, j], _rsm(B[idx], True)[i, j]
            ca, cb = Ca[np.ix_(idx, idx)][i, j], Cb[np.ix_(idx, idx)][i, j]
            y = rankdata(tb)

            def r2(cols):
                X = np.column_stack([np.ones_like(y)] + [rankdata(c) for c in cols])
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                e = y - X @ beta
                return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
            r_t, r_c, r_tc = r2([ta]), r2([ca, cb]), r2([ta, ca, cb])
            common_var = r_t + r_c - r_tc
            return r_t, r_c, common_var, common_var / r_t if r_t > 0 else np.nan

        full = np.arange(n)
        pt = stats(full)
        rng = np.random.default_rng(0)
        bs = np.array([stats(rng.integers(0, n, n)) for _ in range(max(boots // 10, 300))])
        res["commonality"][f"{trained[a]} x {trained[b]}"] = {
            "n": n, "R2_trained_other": pt[0], "R2_count_models": pt[1], "common": pt[2],
            "share_of_trained_agreement_explained_by_corpora": pt[3],
            "share_ci95": ci(bs[:, 3][~np.isnan(bs[:, 3])])}
    # data-level analogue of the E3 swap contrasts, each on its own common concept set
    swaps = {"G1 H-B swap B": ((H4, B4), (H4, BT)), "G2 H-B swap H": ((H4, B4), (HT, B4)),
             "G3 M-B swap B": ((M4, B4), (M4, BT)), "G4 H-M swap H": ((H4, M4), (HT, M4))}
    res["data_level_swaps"] = {}
    gboot, sboot, gest, sest = [], [], [], []
    for name, (same, cross) in swaps.items():
        tags_needed = set(same) | set(cross)
        if not tags_needed <= set(C):
            continue
        common = sorted(set.intersection(*[set(C[t][0]) for t in tags_needed]))
        n = len(common)
        kind = "rsm_all_centered"
        M = {t: rsm_pick(t, kind, common) for t in tags_needed}

        def r_of(a, b, idx):
            i, j = _pairs(idx)
            x, y = M[a][np.ix_(idx, idx)][i, j], M[b][np.ix_(idx, idx)][i, j]
            return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
        full = np.arange(n)
        rs, rc = r_of(*same, full), r_of(*cross, full)
        rng = np.random.default_rng(0)
        bs = np.array([[r_of(*same, idx), r_of(*cross, idx)]
                       for idx in (rng.integers(0, n, n) for _ in range(max(boots // 3, 1000)))])
        res["data_level_swaps"][name] = {"n": n, "same_gen": rs, "cross_gen": rc, "G": rs - rc,
                                         "G_ci95": ci(bs[:, 0] - bs[:, 1])}
        gboot.append(bs[:, 0] - bs[:, 1]); sboot.append(bs[:, 0]); gest.append(rs - rc); sest.append(rs)
    if gboot:
        k = min(len(g) for g in gboot)
        gp = np.mean([g[:k] for g in gboot], 0)
        res["data_level_swaps"]["G_pool"] = {"est": float(np.mean(gest)), "ci95": ci(gp),
                                             "share": float(np.mean(gest) / np.mean(sest)),
                                             "share_ci95": ci(gp / np.mean([s[:k] for s in sboot], 0))}
    json.dump(res, open(os.path.join(out, "E4_count_model.json"), "w"), indent=1)
    print("  data-level swap contrasts (M1, all occurrences, common concept set per contrast)")
    for k, r in res["data_level_swaps"].items():
        if k == "G_pool":
            print(f"  G_pool = {r['est']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]  "
                  f"share {r['share']:.2f} [{r['share_ci95'][0]:.2f},{r['share_ci95'][1]:.2f}]")
        else:
            print(f"  {k:14s} n={r['n']:3d} same {r['same_gen']:.3f} cross {r['cross_gen']:.3f} "
                  f"G {r['G']:+.3f} [{r['G_ci95'][0]:+.3f},{r['G_ci95'][1]:+.3f}]")
    print("\nE4  count model: data-level cross-corpus RSA (probe60 M0/M1 | all M0/M1)")
    for k, r in res["data_level_rsa"].items():
        print(f"  {k:28s} n={r['n']:3d}  {r['rsm_probe60']:.3f}/{r['rsm_probe60_centered']:.3f} | "
              f"{r['rsm_all']:.3f}/{r['rsm_all_centered']:.3f}")
    print("  commonality (M1): share of trained cross-language agreement also explained by the corpora")
    for k, r in res["commonality"].items():
        print(f"  {k:24s} n={r['n']:3d} R2(trained)={r['R2_trained_other']:.3f} R2(corpora)={r['R2_count_models']:.3f} "
              f"share={r['share_of_trained_agreement_explained_by_corpora']:.2f} "
              f"[{r['share_ci95'][0]:.2f},{r['share_ci95'][1]:.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--released", required=True)
    ap.add_argument("--lex", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boots", type=int, default=10000)
    ap.add_argument("--only", default="E1,E3,E4,E5,E7")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    st = Store(args.data, args.released, args.lex)
    todo = set(args.only.split(","))
    if "E1" in todo:
        E1_E2(st, args.boots, args.out)
    if "E3" in todo:
        E3(st, args.boots, args.out, "sae")
        E3(st, max(args.boots // 5, 1000), args.out, "raw")
    if "E4" in todo:
        E4(st, args.boots, args.out)
    if "E5" in todo:
        E5_E6_E8(st, args.boots, args.out)
    if "E7" in todo:
        E7(st, args.out)


if __name__ == "__main__":
    main()
