import json,pickle,collections,re,pandas as pd
D=pickle.load(open('corpus_v11.pkl','rb'))
P='/mnt/user-data/uploads/0c79d8d9-ClinicalUNER_news_articles.conll'
docs=[];cur=[]
for line in open(P,encoding='utf-8'):
    line=line.rstrip('\n')
    if not line.strip():
        if cur: docs.append(cur); cur=[]
    else:
        a=line.split('\t'); cur.append((a[0],a[-1]))
if cur: docs.append(cur)
L=[json.loads(l) for l in open('news_kit/news_articles_for_doccano.jsonl',encoding='utf-8')]
from exp_light import get_spans
def valid_cut(tags,k):  # can cut before position k
    return k==len(tags) or not tags[k].startswith(('I-','E-'))
def segment(doc,maxlen=120):
    sents=[];s=[]
    for w,l in doc:
        s.append((w,l))
        if w in ('۔','؟','!','.') and l=='O': sents.append(s); s=[]
    if s: sents.append(s)
    out=[];cur=[]
    for s in sents:
        if cur and len(cur)+len(s)>maxlen: out.append(cur); cur=[]
        cur+=s
        while len(cur)>maxlen:
            tags=[l for _,l in cur]; k=maxlen
            while k>1 and not valid_cut(tags,k): k-=1
            out.append(cur[:k]); cur=cur[k:]
    if cur: out.append(cur)
    return out
segs=list(D['segs']); cat=list(D['cat']); groups=list(D['groups']); meta=[None]*len(segs)
nm={'Samaa TV':'Health news (Samaa TV)','Mashriq TV':'Health news (Mashriq TV)','Hum News':'Health news (Hum News)'}
malformed=0; nents=0
npii=[0]
FOOT=['2026','2017','-','2026','©']
nfoot=0
for i,(d,o) in enumerate(zip(docs,L)):
    if [w for w,_ in d[-5:]]==FOOT: d=d[:-5]; nfoot+=1
    MASK={('ثمینہ',),('فہمیدہ',),('راشد',),('جنید','خان'),('ابراہیم',),('ناہید','ستی'),('شازیہ','سلطانہ'),('عظمی','شفقت'),('مسزعظمی','شفقت'),('فریڈی','مونگکوائی')}
    d=list(d); j=0
    while j<len(d):
        hit=False
        for seq in sorted(MASK,key=len,reverse=True):
            if tuple(w for w,_ in d[j:j+len(seq)])==seq and all(l=='O' for _,l in d[j:j+len(seq)]):
                for k in range(j,j+len(seq)): d[k]=('[NAME]','O'); npii[0]+=1
                j+=len(seq); hit=True; break
        if not hit: j+=1
    tags=[l for _,l in d]; sp=get_spans(tags); nents+=len(sp)
    cov=set(j for a,b,_ in sp for j in range(a,b+1)); malformed+=sum(1 for j,t in enumerate(tags) if t!='O' and j not in cov)
    for s in segment(d):
        segs.append(s); cat.append(nm[o['source']]); groups.append(f'NEWS#{i}'); meta.append(dict(url=o['source_url'],date=o['publication_date']))
print('footers removed',nfoot,'news name tokens masked',npii[0]); print('news segments',len(segs)-len(D['segs']),'entities',nents,'malformed tokens',malformed)
D2=dict(D); D2.update(segs=segs,cat=cat,groups=groups,news_meta=meta)
pickle.dump(D2,open('corpus_v12.pkl','wb'))
with open('ClinicalUNER_v1.2.conll','w',encoding='utf-8') as f:
    for s in segs:
        for w,l in s: f.write(f'{w}\t{l}\n')
        f.write('\n')
print(collections.Counter(cat)); print(pd.Series([o['publication_date'] for o in L]).groupby([o['source'] for o in L]).agg(['min','max']))
