"""Build ClinicalUNER v1.1: PII masking, punctuation detachment, source labels, document groups."""
import re,collections,json,pandas as pd,numpy as np,pickle
exec(open('srcmatch.py').read().split('# sources')[0])
src=pd.read_csv('seg_sources.csv')
N=len(segs)
# ---- PII masking
pii=collections.Counter()
def mask(seg):
    w=[x for x,_ in seg]; l=[y for _,y in seg]
    for i in range(len(w)-1):
        if w[i]=='کائنات' and w[i+1].startswith('اقبال'):
            w[i]='[NAME]'; w[i+1]='[NAME]'+w[i+1][len('اقبال'):]; pii['name_tokens']+=2
        if w[i]=='رول' and w[i+1].startswith('نمبر'):
            for j in range(i+1,min(i+4,len(w))):
                if re.search(r'\d',w[j]): w[j]='[ID]'; pii['id_tokens']+=1
    for i,t in enumerate(w):
        if re.fullmatch(r'\+?\d[\d\-]{8,}\d',t): w[i]='[PHONE]'; pii['phone']+=1
        if re.search(r'@|https?://|www\.',t): w[i]='[URL]'; pii['url']+=1
    return list(zip(w,l))
segs_m=[mask(s) for s in segs]
# ---- punctuation detachment
P=re.compile(r'^(.*?\w)([۔،؟:!\.,؛]+)$')
det=collections.Counter()
def detach(seg):
    out=[]
    for w,l in seg:
        m=P.match(w)
        if m and not re.fullmatch(r'[\d\.,]+',w):   # keep decimals like 8.7
            word,p=m.group(1),m.group(2)
            if l.startswith(('B-','I-')): pl='I-'+l[2:]
            else: pl='O'
            out.append((word,l)); out.append((p,pl)); det['detached']+=1
            if l!='O': det['entity_tokens_detached']+=1
        else: out.append((w,l))
    return out
segs2=[detach(s) for s in segs_m]
# ---- source categories
txt=[' '.join(w for w,_ in s) for s in segs]
key=[re.sub(r'\d+(\.\d+)?','#',t) for t in txt]
kc=collections.Counter(key)
tmpl_fam={}
for i,k in enumerate(key):
    if kc[k]>=3 and '#' in k and len(segs[i])>=12 and '؟' not in k:
        tmpl_fam.setdefault(k,len(tmpl_fam))
cat=[]
# history region: segments before first long patient-education run that starts after scribd matches
scr=src.index[src.source=='SCRIBD_history']
hist_end=scr.max()
for i in range(N):
    s=src.source[i]
    if key[i] in tmpl_fam: cat.append('Constructed lab-report sentences')
    elif s=='SCRIBD_history': cat.append('Clinical history-taking notes (Scribd)')
    elif i<=hist_end and len(segs[i])<=40: cat.append('Clinical history-taking notes (Scribd)')
    elif False: pass
    else: cat.append('Clinic patient-education pages')
cat=np.array(cat)
# ---- groups: consecutive blocks of <=20 segments within same category; template families grouped by family
groups=[];cur=None;cnt=0;g=-1
for i in range(N):
    if cat[i]=='Constructed lab-report sentences':
        groups.append('TPL#%d'%tmpl_fam[key[i]]); continue
    if cat[i]!=cur or cnt>=20: g+=1;cnt=0;cur=cat[i]
    groups.append('%s#%d'%(cat[i][:4],g)); cnt+=1
pickle.dump(dict(segs=segs2,segs_orig=segs,cat=list(cat),groups=groups,pii=dict(pii),det=dict(det),n_templates=len(tmpl_fam)),open('corpus_v11.pkl','wb'))
print('pii',dict(pii),'det',dict(det),'templates',len(tmpl_fam))
print(collections.Counter(cat))
print('tokens v1.0',sum(map(len,segs)),'v1.1',sum(map(len,segs2)),'groups',len(set(groups)))
with open('ClinicalUNER_v1.1.conll','w',encoding='utf-8') as f:
    for s in segs2:
        for w,l in s: f.write(f'{w}\t{l}\n')
        f.write('\n')
