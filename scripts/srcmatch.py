import re,collections,pandas as pd,pickle
U='/mnt/user-data/uploads/'
def norm(s):
    s=re.sub("[\u200b-\u200f\u202a-\u202e\ufeff\u064b-\u065f\u0670]","",s)
    for a,b in [("ي","ی"),("ك","ک"),("ۂ","ہ"),("ۃ","ہ"),("ے","ی"),("ھ","ہ")]: s=s.replace(a,b)
    s=re.sub(r"[^\w\s]"," ",s); s=re.sub(r"\d","0",s); return re.sub(r"\s+"," ",s).strip()
def grams(t,n=4):
    w=t.split(); return [" ".join(w[i:i+n]) for i in range(len(w)-n+1)]
def load(p):
    segs,cur=[],[]
    for line in open(p,encoding='utf-8'):
        line=line.rstrip('\n')
        if not line.strip():
            if cur: segs.append(cur); cur=[]
        else:
            pr=line.split('\t'); cur.append((pr[0],pr[-1]))
    if cur: segs.append(cur)
    return segs
segs=load(U+'94309596-Clinical_UNER_dataset_autofixed.conll')
# sources: gram -> set of (source, unit)
idx=collections.defaultdict(set)
m=pd.read_excel(U+'339f3f7f-Master_Cleaned_Health_Data.xlsx')
for _,r in m.iterrows():
    for g in grams(norm(str(r.title)+' '+str(r.article))): idx[g].add(('NEWS:'+r.source, r.source_url))
for f,name in [('a6f472dd-Clinical_urdu_text_final.txt','TXT_final'),('c783cffb-cleaned_clinical_data_150k_part2.txt','TXT_part2'),('d4ae7704-Urdu_Clinical_History.txt','SCRIBD_history')]:
    for li,line in enumerate(open(U+f,encoding='utf-8')):
        for g in grams(norm(line)): idx[g].add((name,li))
res=[]
for i,s in enumerate(segs):
    g=grams(norm(" ".join(w for w,_ in s)))
    c=collections.Counter(); u=collections.Counter()
    for x in g:
        for src in {a for a,b in idx.get(x,())}: c[src]+=1
        for a,b in idx.get(x,()): u[(a,b)]+=1
    best=c.most_common(1)
    if best and best[0][1]/max(len(g),1)>=0.3: src=best[0][0]
    else: src='unmatched'
    # best unit within best source
    units=[k for k in u if k[0]==src]
    unit=max(units,key=lambda k:u[k]) if units else None
    res.append((i,src,round(best[0][1]/max(len(g),1),2) if best else 0,unit[1] if unit else None,len(s)))
df=pd.DataFrame(res,columns=['seg','source','score','unit','ntok'])
df.to_csv('seg_sources.csv',index=False)
print(df.source.value_counts()); print(df.groupby('source').ntok.sum())
print(df.score.describe())
