"""Describe the corrected Marathi–Bengali noun split and drop repeated Marathi forms as a sensitivity check."""
import json,sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from calibrate import grams,stats
def main(repo,out):
    d=repo/'lexicons';mr,bn=[json.loads((d/f).read_text())['nouns'] for f in ['marathi_prompt-elements.json','bangla_prompt-elements.json']]
    tok=AutoTokenizer.from_pretrained('sarvamai/sarvam-1')
    def get(tag):
        with np.load(repo/'results'/('concept_sig_'+tag+'.npz')) as z:return z['concept_ids'].tolist(),z['signatures']
    hi=set(get('hindi')[0])&set(get('random_hindi')[0]);prefix=set(range(173))
    res={'by_set':{},'unique_form':{}}
    for name,ids in [('Hindi eligible',hi&prefix),('complement',prefix-hi)]:
        pcs=[(tok(mr[i],add_special_tokens=False).input_ids,tok(bn[i],add_special_tokens=False).input_ids) for i in sorted(ids)]
        res['by_set'][name]={'n':len(ids),'mean_pieces_marathi':np.mean([len(m) for m,b in pcs]),'mean_pieces_bengali':np.mean([len(b) for m,b in pcs]),'any_shared_id':sum(bool(set(m)&set(b)) for m,b in pcs)}
    for a,b in [('hindi','marathi'),('hindi','bengali'),('marathi','bengali')]:
        language=a if a!='bengali' else b
        ids,g=grams([a,b,'random_'+a,'random_'+b],[a,b]*2,get,'prefix')
        # Duplicate spellings at rows 108/136 and 43/153. Keep first *eligible* member.
        keep=[];seen=set()
        for i,c in enumerate(ids):
            if mr[c] not in seen:keep.append(i);seen.add(mr[c])
        gs=g[:,keep][:,:,keep]
        res['unique_form'][a+'-'+b]={z:stats(gs,z=='M1',0,0) for z in ('M0','M1')}
    out.write_text(json.dumps(res,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
