import re,collections,json
from exp_light import *
toks=[w for s in words_of for w in s]
forms=collections.defaultdict(collections.Counter)
for i,ss in enumerate(spans_of):
    for a,b,t in ss: forms[' '.join(words_of[i][a:b+1])][t]+=1
amb=[f for f,c in forms.items() if len(c)>1]
g=collections.defaultdict(set)
for f in forms: g[f.replace(' ','')].add(f)
var=[v for v in g.values() if len(v)>1]
out=dict(punct_only=sum(1 for t in toks if re.fullmatch(r'[^\w\s]+',t)),digits=sum(1 for t in toks if re.search(r'\d',t)),
 decimals=sum(1 for t in toks if re.fullmatch(r'\d+\.\d+',t)),latin=sum(1 for t in toks if re.search('[A-Za-z]',t)),
 diacritic=sum(1 for t in toks if re.search('[\u064b-\u065f\u0670]',t)),zw=sum(1 for t in toks if re.search('[\u200b-\u200f\u202a-\u202e\ufeff]',t)),
 arabicvar=sum(t.count('ي')+t.count('ك') for t in toks),amb_forms=len(amb),amb_mentions=sum(sum(forms[f].values()) for f in amb),
 var_forms=sum(len(v) for v in var),var_groups=len(var),var_mentions=sum(sum(forms[f].values()) for v in var for f in v),
 bukhar=dict(forms['بخار']),hbp=dict(forms['ہائی بلڈ پریشر']),news_ann_segs=sum(1 for c in cat if c.startswith('Health news')),
 news_tokens=sum(ntok[i] for i in range(N) if cat[i].startswith('Health news')),news_ents=sum(len(spans_of[i]) for i in range(N) if cat[i].startswith('Health news')))
json.dump(out,open('prepstats.json','w'),ensure_ascii=False); print(out)
