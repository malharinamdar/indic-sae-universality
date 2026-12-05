"""Released data only: (1) the 70-concept complement under M0/M1/M2 with bootstrap CIs
(two floor draws), (2) the dead-feature subsample control under M0 and M1.
  python local_complement_and_deadfeat.py <repo_results> <lexicons> <out_json>"""
import json, sys
import numpy as np
from rsa_suite import Store, floor_test, rho, G
res_dir, lex, out = sys.argv[1:4]
st = Store(res_dir, res_dir, lex)
h, rh = st.sig("hindi"), st.sig("random_hindi")
h129 = set(h[0]) & set(rh[0])
m, b = st.sig("marathi"), st.sig("bengali")
fl = [(st.sig("random_marathi"), st.sig("random_bengali")), (st.sig("random_marathi_b"), st.sig("random_bengali_b"))]
allids = set(m[0]) & set(b[0])
for fa, fb in fl:
    allids &= set(fa[0]) & set(fb[0])
comp = sorted(c for c in allids if c not in h129)
def restrict(sig, keep):
    ids, S = sig; ix = [ids.index(c) for c in keep]; return keep, S[ix]
res = {"n_complement": len(comp)}
for meas in ("M0", "M1", "M2"):
    r = floor_test((restrict(m, comp), restrict(b, comp)), [(restrict(x, comp), restrict(y, comp)) for x, y in fl],
                   meas, ("marathi", "bengali"), st, 4000)
    r.pop("concepts"); res[f"complement70|{meas}"] = r
    print(f"complement-70 {meas}: trained {r['rho_trained']:.3f} floor {r['floor_mean']:.3f} delta {r['delta']:+.3f} "
          f"95% [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] m=3 [{r['ci_m3'][0]:+.3f},{r['ci_m3'][1]:+.3f}]")
full = sorted(allids)
A, B = restrict(m, full)[1], restrict(b, full)[1]
FA, FB = restrict(fl[0][0], full)[1], restrict(fl[0][1], full)[1]
nA, nB = int((np.abs(FA) > 0).any(0).sum()), int((np.abs(FB) > 0).any(0).sum())
rng = np.random.default_rng(0); idx = np.arange(len(full))
for meas in ("M0", "M1"):
    sub = [rho(A[:, rng.choice(A.shape[1], nA, replace=False)], B[:, rng.choice(B.shape[1], nB, replace=False)], idx, meas)
           for _ in range(100)]
    res[f"deadfeat_subsample|{meas}"] = {"trained_full": rho(A, B, idx, meas), "trained_subsampled_mean": float(np.mean(sub)),
                                         "sd": float(np.std(sub)), "floorA": rho(FA, FB, idx, meas)}
    print(f"dead-feature control {meas}: trained full {rho(A,B,idx,meas):.3f} | trained cut to {nA}/{nB} random features "
          f"{np.mean(sub):.3f}+-{np.std(sub):.3f} | floor A {rho(FA,FB,idx,meas):.3f}")
json.dump(res, open(out, "w"), indent=1)
