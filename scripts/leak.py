import numpy as np,pandas as pd,collections,re
from exp_light import *
def grams(w,n=6): return {tuple(w[j:j+n]) for j in range(len(w)-n+1)}
G=[grams(w) for w in words_of]
fam=[g if g.startswith('TPL') else None for g in groups]
rows=[]
for kind in ['random','block']:
    for seed in [1,2,3,4,5]:
        p=get_split(kind,seed); tr=np.where(p==0)[0]; te=np.where(p==2)[0]
        trg=set().union(*[G[i] for i in tr]); trgrp={groups[i] for i in tr}
        has=[i for i in te if G[i]]
        shared=np.mean([bool(G[i]&trg) for i in has])
        frac=np.mean([len(G[i]&trg)/len(G[i]) for i in has])
        tplte=[i for i in te if fam[i]]; tplleak=sum(fam[i] in trgrp for i in tplte)
        sameblock=np.mean([groups[i] in trgrp for i in te])
        exact=len({tuple(words_of[i]) for i in te}&{tuple(words_of[i]) for i in tr})
        ents=sum(len(spans_of[i]) for i in te)
        rows.append(dict(split=kind,seed=seed,test_segs=len(te),test_tokens=sum(ntok[i] for i in te),test_entities=ents,
          pct_same_group=round(100*sameblock,1),pct_seg_shared6=round(100*shared,1),pct_6grams_seen=round(100*frac,1),
          template_test=len(tplte),template_family_in_train=tplleak,exact_dup=exact))
df=pd.DataFrame(rows); df.to_csv('t_leak.csv',index=False); print(df.to_string())
print(df.groupby('split').mean(numeric_only=True).round(1).to_string())
