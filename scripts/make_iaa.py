import json,random,collections
from exp_light import *
rng=random.Random(2026)
by=collections.defaultdict(list)
for i in range(N):
    if ntok[i]>=5: by[cat[i]].append(i)
quota={'Clinic patient-education pages':72,'Health news (Samaa TV)':4,'Health news (Mashriq TV)':4,'Health news (Hum News)':4,'Clinical history-taking notes (Scribd)':12,'Constructed lab-report sentences':4}
idx=sorted(i for c,q in quota.items() for i in rng.sample(by[c],q))
with open('iaa_kit/iaa_sample_for_doccano.jsonl','w',encoding='utf-8') as f:
    for i in idx: f.write(json.dumps({'text':' '.join(words_of[i]),'seg_id':int(i),'source':cat[i]},ensure_ascii=False)+'\n')
print(len(idx),'segments',sum(ntok[i] for i in idx),'tokens',sum(len(spans_of[i]) for i in idx),'gold entities')
