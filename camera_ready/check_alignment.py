"""Regression checks for the shifted Bengali list and bootstrap midranks."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from calibrate import aligned_ids, rho_features

def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from concept_probe import load_concepts
    rows = dict(load_concepts(root / 'lexicons'))
    assert len(rows) == 199 and [k for k,r in rows.items() if 'bengali' in r] == list(range(173))
    assert rows[0]['bengali'] == 'বই' and rows[198]['hindi'] == 'नींद'
    ids = list(range(199))
    recovered = aligned_ids(ids, 'bengali', 'shift')
    assert recovered[196] == 197 and 198 not in recovered
    assert aligned_ids(ids,'marathi','shift')[198] == 198
    rng = np.random.default_rng(1)
    X,Y = rng.normal(size=(2,12,8))
    # Include ties deliberately.
    X[9] = X[4]
    draws = rng.integers(12,size=12)
    for center in (False,True):
        r = rho_features(np.stack([X@X.T,Y@Y.T]),np.bincount(draws,minlength=12),center)
        i,j = np.triu_indices(len(draws),1)
        valid = draws[i] != draws[j]
        similarities = []
        for source in (X,Y):
            a=source[draws]
            if center:a=a-a.mean(0)
            a=a/np.linalg.norm(a,axis=1,keepdims=True)
            similarities.append((a@a.T)[i[valid],j[valid]])
        assert abs(r[0]@r[1]-spearmanr(*similarities).statistic) < 1e-9
    print('Alignment and explicit-resample checks passed.')
if __name__=='__main__':main()
