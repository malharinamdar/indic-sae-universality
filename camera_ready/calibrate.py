"""Recompute noun geometry with explicit source-list alignment.
python calibrate.py --release ORIGINAL_RESULTS --extra OCTOBER_SIGNATURES --out OUT
Use probe_only.py for fixed-weight probe comparisons. --bootstrap resamples nouns and paired baseline draws.
"""
import argparse, json, os
# Bound BLAS threads in each worker before importing NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def aligned_ids(ids, lang, mode):
    if len(set(ids))!=len(ids): raise ValueError('Duplicate numerical concept ID')
    if lang!='bengali' or mode=='historical':return dict(zip(ids,range(len(ids))))
    if mode=='prefix':return {c:i for i,c in enumerate(ids) if c<173}
    if mode=='shift':return {c-(c>=174):i for i,c in enumerate(ids) if c!=173}
    raise ValueError(mode)

def rho_features(gram, counts, centered):
    keep=np.flatnonzero(counts); w=counts[keep];i,j=np.triu_indices(len(w),1);ew=w[i]*w[j]
    g=gram[:,keep][:,:,keep]
    if centered:
        mu=g@(w/w.sum()); g=g-(mu[:,:,None]+mu[:,None,:])+(mu@(w/w.sum()))[:,None,None]
    norm=np.sqrt(g.diagonal(axis1=1,axis2=2).clip(1e-24)); v=g[:,i,j]/(norm[:,i]*norm[:,j])
    if np.all(w==1):
        r=rankdata(v,axis=1);r-=r.mean(axis=1,keepdims=True)
    else:
        r=np.empty_like(v)
        for k,y in enumerate(v):
            order=np.argsort(y,kind='stable');t=y[order];ends=np.r_[np.flatnonzero(np.diff(t)),len(t)-1]
            total=np.cumsum(ew[order])[ends]
            rank=(total+np.r_[0,total[:-1]]-ew.sum())/2
            r[k,order]=np.repeat(rank,np.diff(np.r_[-1,ends]))
        r*=np.sqrt(ew)
    return r/np.linalg.norm(r,axis=1,keepdims=True)

def grams(tags, langs, get, mode, limit=None):
    arrays=[get(t) for t in tags];maps=[aligned_ids(z[0],l,mode) for z,l in zip(arrays,langs)]
    ids=sorted(set.intersection(*(set(m) for m in maps)))
    if limit is not None:ids=[c for c in ids if c in limit]
    out=[]
    for (_,a),m in zip(arrays,maps):
        x=np.asarray(a[[m[c] for c in ids]],dtype=np.float64);out.append(x@x.T)
    return ids,np.array(out)

def stats(gs, centered, nboot, seed):
    n=gs.shape[1];K=len(gs)//2-1
    def scores(g,c):
        r=rho_features(g,c,centered);return (r[::2]*r[1::2]).sum(axis=1)
    arr=scores(gs,np.ones(n,int)); inf={'n':n,'K':K,'trained':arr[0],'floor':float(np.mean(arr[1:])),'gap':arr[0]-np.mean(arr[1:])}
    if nboot:
        rng=np.random.default_rng(seed);ds=[]
        for _ in range(nboot):
            c=np.bincount(rng.integers(n,size=n),minlength=n);d=rng.integers(K,size=K)+1;uniq=np.unique(np.r_[0,d]); idx=np.column_stack((2*uniq,2*uniq+1)).ravel()
            a=scores(gs[idx],c);ds.append(a[0]-a[np.searchsorted(uniq,d)].mean())
        for m in (1,3,10):inf['ci_m'+str(m)]=np.quantile(ds,[.025/m,1-.025/m]).tolist()
        inf['bootstrap']=nboot
    return inf

def suite(args):
    rel,ext=map(Path,[args.release,args.extra]);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    @lru_cache(maxsize=120)
    def get(tag):
        name='concept_sig_'+tag+'.npz';p=next(p/name for p in (ext,rel) if (p/name).exists())
        with np.load(p,allow_pickle=False) as z:return z['concept_ids'].tolist(),z['signatures']
    pairs={'H-M':('hindi','marathi'),'H-B':('hindi','bengali'),'M-B':('marathi','bengali'),'M-B matched':('marathi','bengali')}
    jobs=[];points={}
    for mode in ('historical','prefix','shift'):
        for label,(l,r) in pairs.items():
            for fam,ds in [('A',['']),('B',['_b']),('torch',['','_b']+['_'+s for s in 'cdefghij']),('nano',['_ng'+s for s in 'abc'])]:
                tags=[l,r]+[f'random_{v}{s}' for s in ds for v in (l,r)]
                limit=set(get('hindi')[0])&set(get('random_hindi')[0]) if 'matched' in label else None
                ids,g=grams(tags,[l,r]*(len(ds)+1),get,mode,limit)
                for meas in ('M0','M1'):
                    key='|'.join((mode,label,fam,meas)); p=stats(g,meas=='M1',0,0);points[key]=p
                    wanted=(mode=='prefix' and ((fam in ('torch','nano') and meas=='M1') or (fam in ('A','B','torch','nano') and meas=='M0')))
                    if wanted and args.bootstrap:
                        file=out/(key.replace('|','_').replace(' ','-')+'.npz');np.savez(file,g=g)
                        jobs.append((key,str(file),meas=='M1',args.bootstrap))
                if label=='H-B' and fam=='A':
                    t=rho_features(g[2:],np.ones(len(ids),int),False);n=len(ids);i,j=np.triu_indices(n,1);b=np.zeros((n,n));b[i,j]=t[1];b[j,i]=t[1];rng=np.random.default_rng(0)
                    hist=np.array([t[0]@b[q[i],q[j]] for q in (rng.permutation(n) for _ in range(5000))])
                    h,e=np.histogram(hist,bins=np.linspace(-.4,.4,41));rr=t[0]@t[1]
                    np.savez(out/('shuffle-'+mode+'.npz'),ids=ids,grams=g[2:],null=hist)
                    points[mode+'|H-B|permutation']={'n':n,'pairs':len(i),'rho':rr,'p':(1+int((hist>=rr).sum()))/5001,'best_shuffle':float(max(hist))}
    (out/'points.json').write_text(json.dumps(points,indent=2))
    if jobs:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for key,row in pool.map(runjob,jobs):
                print(key,row,flush=True);points[key]=row
                (out/'calibration.json').write_text(json.dumps(points,indent=2))
def runjob(args):
    key,file,center,b=args
    with np.load(file) as z:g=z['g']
    return key,stats(g,center,b,31)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['release','extra','out']:ap.add_argument('--'+name,required=True)
    ap.add_argument('--bootstrap',type=int,default=0);ap.add_argument('--workers',type=int,default=3)
    suite(ap.parse_args())
