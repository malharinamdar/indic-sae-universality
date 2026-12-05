"""Layer and size checks on the revised noun alignment. Run with FUSED_FOLDER OUT_JSON."""
import sys,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from calibrate import grams,rho_features
sys.path.insert(0,str(Path(__file__).resolve().parent/'october/analysis'))
from rsa_suite import fused_floor_set,ARCH_MAIN
def run(folder,out):
    result={}
    corpora={'hindi':'hindi-generated-s101','marathi':'marathi-generated-s202','bengali':'beng-generated-s303'}
    @lru_cache(None)
    def load(tag,lang):
        f=folder/f'fused_{tag}__{corpora[lang]}.npz'
        if not f.exists():return None
        with np.load(f) as z:return z['concept_ids'].tolist(),z['layers'].tolist(),z['sig_all']
    for a,b in [('hindi','marathi'),('hindi','bengali'),('marathi','bengali')]:
        for arch in ['', '_l6e64','_l12e512','_l7e1024']:
            tags=[l+(arch or '_54M') for l in (a,b)];pairs=[tags]+[(x,y) for x,y in zip(fused_floor_set(a,arch,'pytorch'),fused_floor_set(b,arch,'pytorch')) if load(x,a) and load(y,b)]
            for layer in (load(tags[0],a)[1] if not arch else [ARCH_MAIN[arch]]):
                tensors={t:(z[0],z[2][z[1].index(layer)]) for pair in pairs for t,l in zip(pair,(a,b)) for z in [load(t,l)]}
                ids,g=grams([t for pair in pairs for t in pair],[a,b]*len(pairs),tensors.__getitem__,'prefix')
                r=rho_features(g,np.ones(len(ids),int),True);v=np.sum(r[::2]*r[1::2],axis=1)
                result[f'{a}-{b}|{arch or "54M"}|{layer}']={'n':len(ids),'K':len(v)-1,'trained':v[0],'floor':v[1:].mean(),'gap':v[0]-v[1:].mean()}
    out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
