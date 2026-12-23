import collections,re,numpy as np,pandas as pd,json,random
from exp_light import *
out={}
toks=[t for s in words_of for t in s]; lens=np.array(ntok); nent=sum(len(s) for s in spans_of)
ent_types=sorted({t for ss in spans_of for _,_,t in ss})
out['corpus']=dict(segments=N,tokens=len(toks),unique=len(set(toks)),entities=nent,types=len(ent_types),
  ent_tok_pct=round(100*sum(t!='O' for s in tags_of for t in s)/len(toks),1),mean_len=round(lens.mean(),1),median=int(np.median(lens)),
  p95=int(np.percentile(lens,95)),max=int(lens.max()),ent_per_seg=round(nent/N,2),
  seg_ge118=int((lens>=118).sum()))
rows=[]
for typ in ent_types:
    sp=[(i,a,b) for i,ss in enumerate(spans_of) for a,b,t in ss if t==typ]
    forms=collections.Counter(' '.join(words_of[i][a:b+1]) for i,a,b in sp)
    single=sum(a==b for _,a,b in sp)
    rows.append(dict(type=typ,n=len(sp),share=round(100*len(sp)/nent,2),multi=len(sp)-single,single=single,unique=len(forms),avglen=round(np.mean([b-a+1 for _,a,b in sp]),2)))
ed=pd.DataFrame(rows).sort_values('n',ascending=False); ed.to_csv('t_entity_dist.csv',index=False); print(ed.to_string())
# source table
rows=[]
for c in ['Clinic patient-education pages','Health news (Samaa TV)','Health news (Mashriq TV)','Health news (Hum News)','Clinical history-taking notes (Scribd)','Constructed lab-report sentences']:
    idx=[i for i in range(N) if cat[i]==c]
    rows.append(dict(source=c,segments=len(idx),groups=len({groups[i] for i in idx}),tokens=sum(ntok[i] for i in idx),entities=sum(len(spans_of[i]) for i in idx),
      top=collections.Counter(t for i in idx for _,_,t in spans_of[i]).most_common(3)))
st=pd.DataFrame(rows); print(st.to_string()); st.to_csv('t_source.csv',index=False)
# per-type by source
pt=pd.DataFrame([{**{'type':t},**{c[:14]:sum(1 for i in range(N) if cat[i]==c for _,_,x in spans_of[i] if x==t) for c in set(cat)}} for t in ent_types]); print(pt.to_string())
# truncation
tr=[]
for m in (64,128,256):
    tr.append(dict(m=m,segs=int((lens>m).sum()),pct=round(100*(lens>m).mean(),2),ents=sum(1 for ss in spans_of for a,b,t in ss if b>=m),
     pct_e=round(100*sum(1 for ss in spans_of for a,b,t in ss if b>=m)/nent,2)))
print(pd.DataFrame(tr))
# old version truncation (v1.0) for B2
D0=[[l for _,l in s] for s in D['segs_orig']]; sp0=[get_spans(t) for t in D0]; L0=np.array([len(s) for s in D0])
print('v1.0 >128 segs',(L0>128).sum(),'ents beyond 128',sum(1 for ss in sp0 for a,b,t in ss if b>=128),'of',sum(map(len,sp0)))
out['trunc']=tr
json.dump(out,open('stats.json','w'),default=int,indent=1); print(out)
