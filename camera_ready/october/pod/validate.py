"""Validation gates. Nothing new is trusted until these pass.

  python validate.py v1                 # regenerated draw-a/b random ckpts == released ones
  python validate.py fused <out_dir>    # fused layer-3 'all' pooling == released *_raw.npz
  python validate.py sae <outputs_dir>  # regenerated trained SAE signatures vs released ones

Released references live in results/ of the code repo.
"""
import itertools
import os
import sys

import numpy as np
from scipy.stats import spearmanr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def rsm(S):
    s = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    return s @ s.T


def up(M):
    return M[np.triu_indices(len(M), 1)]


def load_released(tag):
    z = np.load(os.path.join(RES, f"concept_sig_{tag}.npz"), allow_pickle=True)
    return list(z["concept_ids"]), z["signatures"].astype(np.float64)


def v1():
    import torch
    import config as C
    released = {("random_hindi", "random_marathi"): 0.012289, ("random_hindi", "random_bengali"): 0.012317,
                ("random_hindi", "random_hindi_b"): 0.013076, ("random_hindi", "random_bengali_b"): 0.012493,
                ("random_marathi", "random_bengali"): 0.012818, ("random_marathi", "random_hindi_b"): 0.012653,
                ("random_marathi", "random_bengali_b"): 0.013357}
    vs = {}
    names = ["random_hindi", "random_marathi", "random_bengali", "random_hindi_b", "random_bengali_b",
             "random_marathi_b"]
    for m in names:
        sd = torch.load(C.CHECKPOINTS[m], map_location="cpu", weights_only=False)["model"]
        v = torch.cat([p.flatten() for p in sd.values()]).double()
        vs[m] = v / v.norm()
    worst = 0.0
    for a, b in itertools.combinations(names, 2):
        c = float(vs[a] @ vs[b])
        ref = released.get((a, b))
        tag = "" if ref is None else f"released {ref:+.6f}  diff {abs(c-ref):.1e}"
        if ref is not None:
            worst = max(worst, abs(c - ref))
        print(f"V1 {a:16s} vs {b:16s}: cos = {c:+.6f}  {tag}")
    print("V1 GATE:", "PASS" if worst < 2e-6 else f"FAIL (max diff {worst:.2e})")


def fused(out_dir):
    pairs = []
    for f in sorted(os.listdir(out_dir)):
        if not f.startswith("fused_"):
            continue
        model = f[len("fused_"):].split("__")[0]
        ref = {"hindi_54M": "hindi_raw", "marathi_54M": "marathi_raw", "bengali_54M": "bengali_raw",
               "random_hindi": "random_hindi_raw", "random_marathi": "random_marathi_raw",
               "random_bengali": "random_bengali_raw"}.get(model)
        if ref:
            pairs.append((os.path.join(out_dir, f), ref))
    ok_pipe, ok_init, n_pipe, n_init = True, True, 0, 0
    for path, ref in pairs:
        z = np.load(path, allow_pickle=True)
        ids_f, S_f = list(z["concept_ids"]), z["sig_all"][4].astype(np.float64)  # index 4 = after block 3
        ids_r, S_r = load_released(ref)
        same_set = ids_f == ids_r
        common = [c for c in ids_r if c in ids_f]
        A = S_f[[ids_f.index(c) for c in common]]
        B = S_r[[ids_r.index(c) for c in common]]
        cos = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
        scale = float(np.sum(A * B) / np.sum(A * A))
        r = spearmanr(up(rsm(A)), up(rsm(B))).correlation
        ok = same_set and cos.min() > 0.9999 and r > 0.9995
        if ref.startswith("random_"):
            ok_init &= ok
            n_init += 1
        else:
            ok_pipe &= ok
            n_pipe += 1
        print(f"{os.path.basename(path):55s} vs {ref:20s}: same concept set {same_set} "
              f"({len(ids_f)}/{len(ids_r)}), min per-concept cos {cos.min():.6f}, "
              f"RSM rank-corr {r:.6f}, scale {scale:.4f}  {'PASS' if ok else 'FAIL'}")
    print("FUSED GATE (pipeline, trained models):", "PASS" if ok_pipe and n_pipe else "FAIL")
    print("FUSED GATE (init reproducibility, random draw a):", "not tested" if not n_init else
          "PASS" if ok_init else
          "FAIL -> regenerated draws a/b differ from the released ones (torch RNG); the pipeline "
          "is still valid if the line above passed. Tell Claude before wave 1.")


def sae(outputs):
    # exact check of the extraction path: regenerated raw-residual signatures must equal
    # the released ones (raw probing is deterministic given the activations)
    for lang in ("hindi", "marathi", "bengali"):
        p = os.path.join(outputs, f"concept_sig_{lang}_54M_raw.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            ids_n, S_n = list(z["concept_ids"]), z["signatures"].astype(np.float64)
            ids_r, S_r = load_released(f"{lang}_raw")
            same = ids_n == ids_r
            cos = (np.sum(S_n * S_r, 1) / (np.linalg.norm(S_n, axis=1) * np.linalg.norm(S_r, axis=1))
                   if same else np.array([0.0]))
            print(f"EXTRACTION GATE {lang}: same concepts {same}, min per-concept cos {cos.min():.6f} "
                  f"-> {'PASS' if same and cos.min() > 0.9999 else 'FAIL'}")
    for lang in ("hindi", "marathi", "bengali"):
        p = os.path.join(outputs, f"concept_sig_{lang}_54M.npz")
        if not os.path.exists(p):
            print(f"{lang}: regenerated SAE signatures not there yet")
            continue
        z = np.load(p, allow_pickle=True)
        ids_n, S_n = list(z["concept_ids"]), z["signatures"].astype(np.float64)
        ids_r, S_r = load_released(lang)
        common = [c for c in ids_r if c in ids_n]
        A, B = S_n[[ids_n.index(c) for c in common]], S_r[[ids_r.index(c) for c in common]]
        r = spearmanr(up(rsm(A)), up(rsm(B))).correlation
        cos = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
        print(f"{lang}: concept set {len(ids_n)} vs released {len(ids_r)} (same: {ids_n == ids_r}); "
              f"RSM rank-corr new vs released {r:.4f}; median per-concept cos {np.median(cos):.4f} "
              f"(features align only if SAE training was bit-reproducible)")
    pairs = [("hindi", "marathi"), ("hindi", "bengali"), ("marathi", "bengali")]
    for a, b in pairs:
        try:
            ia, sa = load_released(a)
            ib, sb = load_released(b)
            za = np.load(os.path.join(outputs, f"concept_sig_{a}_54M.npz"), allow_pickle=True)
            zb = np.load(os.path.join(outputs, f"concept_sig_{b}_54M.npz"), allow_pickle=True)
        except FileNotFoundError:
            continue
        c = sorted(set(ia) & set(ib))
        rel = spearmanr(up(rsm(sa[[ia.index(x) for x in c]])), up(rsm(sb[[ib.index(x) for x in c]]))).correlation
        na, nb = list(za["concept_ids"]), list(zb["concept_ids"])
        c2 = sorted(set(na) & set(nb))
        new = spearmanr(up(rsm(za["signatures"][[na.index(x) for x in c2]])),
                        up(rsm(zb["signatures"][[nb.index(x) for x in c2]]))).correlation
        print(f"trained {a[0].upper()}-{b[0].upper()} rho: released {rel:.3f}  regenerated {new:.3f}")


if __name__ == "__main__":
    {"v1": lambda: v1(), "fused": lambda: fused(sys.argv[2]), "sae": lambda: sae(sys.argv[2])}[sys.argv[1]]()
