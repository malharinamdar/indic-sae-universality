#!/usr/bin/env bash
# Regenerate every RSA, permutation and bootstrap statistic in the paper from
# stored concept signatures, then compare the outputs with results/.
#
#   bash scripts/reproduce_stats.sh                         # signatures from results/
#   bash scripts/reproduce_stats.sh "$SAE_CKPT_DIR" rerun/  # signatures from your own run
#
# CPU only (numpy + scipy), about 30 minutes. Outputs go to reproduced/.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=$(cd "${1:-results}" && pwd)
OUT=${2:-reproduced}
PY=${PYTHON:-python}

mkdir -p "$OUT/positional"
for f in "$SRC"/concept_sig_*.npz; do ln -sf "$f" "$OUT/"; ln -sf "$f" "$OUT/positional/"; done
export SAE_CKPT_DIR=$OUT
: > "$OUT/log.txt"
run() { echo "  $*"; "$PY" -m "$@" >> "$OUT/log.txt"; }

HINDI_SET="concept_sig_hindi.npz concept_sig_random_hindi.npz"
BOOT="--boots 10000 --bonferroni 3"

echo "[1/4] RSA and label-permutation tests (5,000 shuffles)"
run tools.rsa_match --a concept_sig_hindi.npz   --b concept_sig_marathi.npz --label H-M
run tools.rsa_match --a concept_sig_hindi.npz   --b concept_sig_bengali.npz --label H-B
run tools.rsa_match --a concept_sig_marathi.npz --b concept_sig_bengali.npz --label M-B
run tools.rsa_match --a concept_sig_random_hindi.npz   --b concept_sig_random_marathi.npz --label floor_H-M
run tools.rsa_match --a concept_sig_random_hindi.npz   --b concept_sig_random_bengali.npz --label floor_H-B
run tools.rsa_match --a concept_sig_random_marathi.npz --b concept_sig_random_bengali.npz --label floor_M-B
run tools.rsa_match --a concept_sig_random_hindi_b.npz   --b concept_sig_random_bengali_b.npz --label floor_H-B_b
run tools.rsa_match --a concept_sig_random_marathi_b.npz --b concept_sig_random_bengali_b.npz --label floor_M-B_b
run tools.rsa_match --a concept_sig_hindi.npz --b concept_sig_hindi_seed1.npz      --label ceiling_H
run tools.rsa_match --a concept_sig_hindi.npz --b concept_sig_hindi_seed1_occ1.npz --label ceiling_H_honest
# Appendix B.2: the 70 Marathi-Bengali concepts outside the Hindi-pair set
run tools.rsa_match --a concept_sig_marathi.npz --b concept_sig_bengali.npz --label M-B_rest \
    --exclude-with $HINDI_SET
run tools.rsa_match --a concept_sig_random_marathi.npz --b concept_sig_random_bengali.npz \
    --label floor_M-B_rest --exclude-with $HINDI_SET

echo "[2/4] Trained vs. floor, paired bootstrap (Table 1)"
run tools.rsa_diff --ta concept_sig_hindi.npz --tb concept_sig_marathi.npz \
    --fa concept_sig_random_hindi.npz --fb concept_sig_random_marathi.npz --label H-M $BOOT
run tools.rsa_diff --ta concept_sig_hindi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_hindi.npz --fb concept_sig_random_bengali.npz --label H-B $BOOT
run tools.rsa_diff --ta concept_sig_marathi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_marathi.npz --fb concept_sig_random_bengali.npz --label M-B $BOOT
run tools.rsa_diff --ta concept_sig_hindi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_hindi_b.npz --fb concept_sig_random_bengali_b.npz --label H-B_floorB $BOOT
run tools.rsa_diff --ta concept_sig_marathi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_marathi.npz --fb concept_sig_random_bengali.npz --label M-B_common $BOOT \
    --common-with $HINDI_SET
run tools.rsa_diff --ta concept_sig_marathi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_marathi_b.npz --fb concept_sig_random_bengali_b.npz --label M-B_common_floorB $BOOT \
    --common-with $HINDI_SET
# correction over all ten tests (m = 10), Table 1 caption
run tools.rsa_diff --ta concept_sig_hindi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_hindi.npz --fb concept_sig_random_bengali.npz --label H-B_m10 \
    --boots 10000 --bonferroni 10
run tools.rsa_diff --ta concept_sig_hindi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_hindi_b.npz --fb concept_sig_random_bengali_b.npz --label H-B_floorB_m10 \
    --boots 10000 --bonferroni 10

echo "[3/4] Same analysis without the SAE (Appendix B.1)"
run tools.rsa_diff --ta concept_sig_hindi_raw.npz --tb concept_sig_marathi_raw.npz \
    --fa concept_sig_random_hindi_raw.npz --fb concept_sig_random_marathi_raw.npz --label H-M_raw $BOOT
run tools.rsa_diff --ta concept_sig_hindi_raw.npz --tb concept_sig_bengali_raw.npz \
    --fa concept_sig_random_hindi_raw.npz --fb concept_sig_random_bengali_raw.npz --label H-B_raw $BOOT
run tools.rsa_diff --ta concept_sig_marathi_raw.npz --tb concept_sig_bengali_raw.npz \
    --fa concept_sig_random_marathi_raw.npz --fb concept_sig_random_bengali_raw.npz --label M-B_raw $BOOT
run tools.rsa_diff --ta concept_sig_marathi_raw.npz --tb concept_sig_bengali_raw.npz \
    --fa concept_sig_random_marathi_raw.npz --fb concept_sig_random_bengali_raw.npz --label M-B_common_raw $BOOT \
    --common-with $HINDI_SET

echo "[4/4] First-slice vs. random-sample extraction (Appendix A.1)"
# This comparison predates the Bengali alignment, so both sides use list positions.
for f in rsa_H-M rsa_floor_H-M rsa_diff_H-M; do cp "$OUT/$f.json" "$OUT/positional/"; done
export SAE_CKPT_DIR=$OUT/positional
run tools.rsa_match --positional --a concept_sig_hindi.npz   --b concept_sig_bengali.npz --label H-B
run tools.rsa_match --positional --a concept_sig_marathi.npz --b concept_sig_bengali.npz --label M-B
run tools.rsa_match --positional --a concept_sig_random_hindi.npz   --b concept_sig_random_bengali.npz --label floor_H-B
run tools.rsa_match --positional --a concept_sig_random_marathi.npz --b concept_sig_random_bengali.npz --label floor_M-B
run tools.rsa_diff --positional --ta concept_sig_hindi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_hindi.npz --fb concept_sig_random_bengali.npz --label H-B $BOOT
run tools.rsa_diff --positional --ta concept_sig_marathi.npz --tb concept_sig_bengali.npz \
    --fa concept_sig_random_marathi.npz --fb concept_sig_random_bengali.npz --label M-B $BOOT
run tools.compare_runs --old results/firstslice_baseline --new "$OUT/positional"

echo
"$PY" - "$OUT" <<'PY'
import glob, json, os, sys

out, ref, tol = sys.argv[1], "results", 1e-5

def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x

worst_all, bad = 0.0, []
for f in sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True)):
    name = os.path.relpath(f, out)
    r = os.path.join(ref, name)
    if not os.path.exists(r):
        continue
    a, b = dict(leaves(json.load(open(f)))), dict(leaves(json.load(open(r))))
    worst, same = 0.0, a.keys() == b.keys()
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        if isinstance(x, float) or isinstance(y, float):
            worst = max(worst, abs(x - y))
        elif x != y:
            same = False
    worst_all = max(worst_all, worst)
    if not same or worst > tol:
        bad.append(name)
    print(f"  {name:40s} max |diff| = {worst:.1e}  {'ok' if name not in bad else 'DIFFERS'}")

print(f"\nchecked against {ref}/: largest difference {worst_all:.1e}; "
      + ("all within %.0e" % tol if not bad else f"{len(bad)} file(s) differ: {bad}"))

print("\nTable 1")
rows = [("Hindi-Marathi", "H-M"), ("Hindi-Bengali", "H-B"), ("Marathi-Bengali", "M-B"),
        ("Hindi-Bengali, floor B", "H-B_floorB"),
        ("Marathi-Bengali (128), floor A", "M-B_common"),
        ("Marathi-Bengali (128), floor B", "M-B_common_floorB")]
print(f"  {'comparison':32s} {'|C|':>4s} {'trained':>8s} {'floor':>6s} {'delta':>6s}"
      f"  {'95% CI':>16s}  {'98.33% CI':>16s}")
for title, lab in rows:
    d = json.load(open(os.path.join(out, f"rsa_diff_{lab}.json")))
    print(f"  {title:32s} {d['n_concepts']:4d} {d['rho_trained']:8.3f} {d['rho_floor']:6.3f} "
          f"{d['delta']:6.3f}  [{d['ci_lo']:6.3f}, {d['ci_hi']:6.3f}]"
          f"  [{d['ci_corrected_lo']:6.3f}, {d['ci_corrected_hi']:6.3f}]")
for lab in ("ceiling_H", "ceiling_H_honest"):
    print(f"  {lab:32s} rho = {json.load(open(os.path.join(out, f'rsa_{lab}.json')))['rho']:.3f}")
PY
