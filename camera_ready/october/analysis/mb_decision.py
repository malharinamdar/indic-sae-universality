"""Pre-registered M-B decision with K=10 PyTorch-init floor draws (PREREG E1)."""
import json, sys
sys.path.insert(0, ".")
from rsa_suite import Store, floor_test, PT_DRAWS
D, R, out = sys.argv[1], sys.argv[2], sys.argv[3]
st = Store(D, R + "/results", R + "/lexicons")
h, rh = st.sig("hindi"), st.sig("random_hindi")
res = {}
for space in ("sae", "raw"):
    T = (st.sig("marathi", space), st.sig("bengali", space))
    fl = [(st.sig(f"random_marathi{d}", space), st.sig(f"random_bengali{d}", space)) for d in PT_DRAWS]
    fl = [f for f in fl if f[0] is not None and f[1] is not None]
    for name, extra in (("M-B_129", (h[0], rh[0])), ("M-B_199", ())):
        for meas in ("M0", "M1", "M2"):
            boots = 10000 if (space == "sae" and name == "M-B_129" and meas == "M0") else 3000
            r = floor_test(T, fl, meas, ("marathi", "bengali"), st, boots, extra_ids=extra); r.pop("concepts")
            res[f"{space}|{name}|{meas}"] = r
            print(f"{space:3s} {name} {meas}: K={r['K']} n={r['n']} trained {r['rho_trained']:.3f} | floors mean {r['floor_mean']:.3f} "
                  f"sd {r['floor_sd']:.3f} [{r['floor_min']:.3f},{r['floor_max']:.3f}] | delta {r['delta']:+.3f} "
                  f"95% [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] m3 [{r['ci_m3'][0]:+.3f},{r['ci_m3'][1]:+.3f}] "
                  f"m10 [{r['ci_m10'][0]:+.3f},{r['ci_m10'][1]:+.3f}] | trained > {r['trained_rank_among_floors']}/{r['K']} floors "
                  f"(boots {boots})", flush=True)
json.dump(res, open(out, "w"), indent=1)
