"""Build common_grams.npz from released and follow-up signatures. Usage:
python build_grams.py RELEASE_RESULTS OCTOBER_POD_RESULTS
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import argparse
from calibrate import aligned_ids
parser=argparse.ArgumentParser(description="Build the common noun set from original signatures")
parser.add_argument("release",type=Path)
parser.add_argument("extra",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--alignment",choices=("prefix","shift","historical"),default="prefix")
args=parser.parse_args()
release,extra,ROOT=args.release,args.extra,args.output
ROOT.mkdir(parents=True,exist_ok=True)
models = ['hindi','marathi','bengali','hindi_tr','bengali_tr']
records, manifest = [], {}
for k in ('trained','a','b','c'):
    group=[]
    for m in models:
        suffix = '' if k=='a' and not m.endswith('_tr') else '_'+k
        tag = m if k=='trained' else 'random_'+m+suffix
        name = 'concept_sig_'+tag+'.npz'
        path = next(p/name for p in (extra,release) if (p/name).is_file())
        with np.load(path,allow_pickle=False) as z:
            ids = z['concept_ids'].tolist()
            assert len(ids)==len(set(ids))
            mapping=aligned_ids(ids,m.split('_')[0],args.alignment)
            rows=list(mapping)
            group.append((rows,z['signatures'][[mapping[c] for c in rows]].astype(np.float64)))
        manifest[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    records.append(group)
ids=sorted(set.intersection(*(set(i) for row in records for i,s in row)))
grams=[]
for group in records:
    aligned=[s[[i.index(c) for c in ids]] for i,s in group]
    grams.append([a@a.T for a in aligned])
np.savez_compressed(ROOT/'common_grams.npz',grams=grams,concept_ids=ids)
(ROOT/'input_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
