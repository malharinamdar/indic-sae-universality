"""Compute source-list and pooling checks for the revised manuscript.
Usage: python additional_checks.py RELEASE_ROOT FUSED_DIR OUTPUT_JSON
"""
import sys,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from calibrate import grams,rho_features
def main(release,fused,out):
    dirs={'hindi':'hindi-generated-s101','marathi':'marathi-generated-s202','bengali':'beng-generated-s303'}
    result={'shuffle':{},'pooling':{},'duplicate_forms':{},'input_lengths':{}}
    lex=release/'lexicons'
    mr,bn=[json.loads((lex/f).read_text())['nouns'] for f in ['marathi_prompt-elements.json','bangla_prompt-elements.json']]
    hi=json.loads((lex/'hindi_lex_map.json').read_text())
    result['input_lengths']={'marathi':len(mr),'bengali':len(bn)}
    for label,words in [('marathi',mr),('bengali',bn),('hindi',[hi.get(w) for w in mr])]:
        dup=defaultdict(list)
        for i,w in enumerate(words[:173]):
            if w:dup[w].append(i)
        result['duplicate_forms'][label]={w:ix for w,ix in dup.items() if len(ix)>1}
    for a,b in [('hindi','marathi'),('hindi','bengali'),('marathi','bengali')]:
        pair=a+'-'+b
        def sig(l):
            with np.load(release/'results'/f'concept_sig_random_{l}.npz') as z:return z['concept_ids'].tolist(),z['signatures']
        ids,g=grams([a,b],[a,b],sig,'prefix');n=len(ids);r=rho_features(g,np.ones(n,int),False);i,j=np.triu_indices(n,1);arr=np.zeros((n,n));arr[i,j]=r[1];arr[j,i]=r[1];rng=np.random.default_rng(0)
        null=np.array([r[0]@arr[q[i],q[j]] for q in (rng.permutation(n) for _ in range(5000))]);obs=r[0]@r[1]
        result['shuffle'][pair]=dict(n=n,rho=obs,maximum=float(null.max()),p=(1+int((null>=obs).sum()))/5001)
        for pool in ('all','last'):
            rows=[]
            for ztag in ['']+['_'+s for s in 'bcdefghij']:
                tags=['random_'+l+ztag for l in (a,b)]
                def get(tag):
                    lang=a if tag==tags[0] else b
                    with np.load(fused/f'fused_{tag}__{dirs[lang]}.npz') as z:return z['concept_ids'].tolist(),z['sig_'+pool][z['layers'].tolist().index(3)]
                cid,G=grams(tags,[a,b],get,'prefix');r=rho_features(G,np.ones(len(cid),int),False);rows.append(float(r[0]@r[1]))
            result['pooling'][pair+'|'+pool]={'K':len(rows),'n':len(cid),'floor':float(np.mean(rows))}
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
