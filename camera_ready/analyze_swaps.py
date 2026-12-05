"""Joint concept and floor-draw bootstrap on the five-corpus noun intersection.
Usage: python analyze_swaps.py [--draws 10000] [--out joint_results.json]
Requires Python 3 and NumPy. Run from this directory. Input Grams are unnormalized.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
# Columns are generated Hindi, Marathi, Bengali, translated Hindi, translated Bengali.
# First index pair is same provenance, second pair substitutes one corpus.
SWAPS = [((0, 2), (0, 4)), ((0, 2), (3, 2)), ((1, 2), (1, 4)), ((0, 1), (3, 1))]

def unit_ranks(values, weights):
    """Weighted midranks, equivalent to ranking the expanded list of pairs."""
    order = np.argsort(values, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(values[order]) != 0), len(order)-1]
    cumul = np.cumsum(weights[order])[ends]
    mid = (cumul + np.r_[0, cumul[:-1]] + 1) / 2
    ranks = np.empty(len(order))
    ranks[order] = np.repeat(mid, np.diff(np.r_[-1, ends]))
    ranks -= (cumul[-1] + 1) / 2
    ranks *= np.sqrt(weights)
    return ranks / np.linalg.norm(ranks)

def measure(grams, counts, draw_counts):
    kept = np.flatnonzero(counts)
    w = counts[kept]
    i, j = np.triu_indices(len(w), 1)
    pair_weights = w[i] * w[j]
    estimates = []
    for center in [False, True]:
        scores = []
        for seed, gram in enumerate(grams):
            if seed and draw_counts[seed-1] == 0:
                scores.append(np.zeros(4))
                continue
            g = gram[:, kept][:, :, kept]
            if center:
                means = g @ (w / w.sum())
                g = g - means[:, :, None] - means[:, None, :] + (means @ (w / w.sum()))[:, None, None]
            norms = np.sqrt(g.diagonal(axis1=1, axis2=2).clip(1e-24))
            cos = g[:, i, j] / (norms[:, i] * norms[:, j])
            r = np.stack([unit_ranks(row, pair_weights) for row in cos])
            cor = r @ r.T
            scores.append(np.array([cor[same] - cor[swap] for same, swap in SWAPS]))
        floors = np.average(scores[1:], axis=0, weights=draw_counts)
        estimates.append(floors if not center else scores[0]-floors)
    return np.array(estimates)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--out', default='joint_results.json')
    parser.add_argument('--input',type=Path,default=ROOT/'common_grams.npz')
    args = parser.parse_args()
    z = np.load(args.input, allow_pickle=False)
    grams, ids = z['grams'], z['concept_ids']
    n = len(ids)
    point = measure(grams, np.ones(n, int), np.ones(3, int))
    rng = np.random.default_rng(20261205)
    sampling = np.empty((args.draws, 2, 4))
    for b in range(args.draws):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        draws = np.bincount(rng.integers(3, size=3), minlength=3)
        sampling[b] = measure(grams, counts, draws)
    result = dict(n=n, bootstrap=args.draws, seed=20261205, concept_ids=ids.tolist())
    for ix, key in enumerate(['M0_floor_same_minus_swap', 'M1_delta_same_minus_swap']):
        result[key] = dict(contrasts=point[ix].tolist(), pooled=float(point[ix].mean()),
                           pooled_ci95=np.quantile(sampling[:,ix].mean(1), [.025,.975]).tolist(),
                           individual_ci95=np.quantile(sampling[:,ix], [.025,.975],axis=0).T.tolist())
    Path(args.out).write_text(json.dumps(result, indent=2)+'\n')
    for k in list(result)[-2:]:
        print(k, result[k]['pooled'], result[k]['pooled_ci95'])
if __name__ == '__main__':
    main()
