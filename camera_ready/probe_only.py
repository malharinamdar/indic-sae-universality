"""Fixed-weight Hindi–Bengali probe-corpus experiment. Layer 3, all subwords, raw residuals.
python probe_only.py FUSED_ARCHIVE OUTPUT_DIRECTORY [--draws 5000]
"""
import argparse,json
from pathlib import Path
import numpy as np
from calibrate import grams, rho_features
def calculate(root,out,draws):
    tags=[];langs=[];inputs={};paths=[]
    for random in [False,True]:
        for lang,code,dc,tc in [('hindi','hindi',101,111),('bengali','beng',303,313)]:
            for corpus,seed in [('generated',dc),('translated',tc)]:
                model='random_'+lang if random else lang+'_54M'
                f=root/f'fused_{model}__{code}-{corpus}-s{seed}.npz'
                with np.load(f,allow_pickle=False) as z:inputs[f.name]=(z['concept_ids'].tolist(),z['sig_all'][z['layers'].tolist().index(3)])
                tags.append(f.name);langs.append(lang);paths.append(f.name)
    ids,g=grams(tags,langs,inputs.__getitem__,'prefix')
    n=len(ids);ix=np.array([[0,2],[0,3],[1,2],[1,3]]);out.mkdir(exist_ok=True)
    np.savez_compressed(out/'fixed_checkpoint_grams.npz',grams=g,concept_ids=ids,tags=tags)
    def measure(count):
        r=rho_features(g,count,True)
        return np.stack([(r[x]*r[y]).sum()-(r[x+4]*r[y+4]).sum() for x,y in ix])
    point=measure(np.ones(n,int));rng=np.random.default_rng(55)
    boot=np.stack([measure(np.bincount(rng.integers(n,size=n),minlength=n)) for _ in range(draws)])
    val={'n':n,'inputs':paths,'layer':3,'space':'raw','measure':'centered','draws':draws,'baseline_draws':1,'cells':['direct/direct','direct/translated','translated/direct','translated/translated'],'gaps':point.tolist(),'direct_minus_each':(point[0]-point).tolist(),'difference_ci95':np.quantile(boot[:,[0]]-boot,[.025,.975],axis=0).T.tolist()}
    (out/'fixed_checkpoint.json').write_text(json.dumps(val,indent=2)+'\n');print(val)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fused',type=Path);p.add_argument('out',type=Path);p.add_argument('--draws',type=int,default=5000);a=p.parse_args();calculate(a.fused,a.out,a.draws)
