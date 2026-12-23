"""Agreement between two annotators on the IAA sample.
Usage: python iaa_agreement.py annotator_A.conll annotator_B.conll
Tokens are aligned between the two files; tokens present in only one file are excluded and printed.
Reports token-level Cohen kappa (14 types + O), kappa on tokens labelled by either annotator,
strict entity F1 (exact span and type), relaxed F1 (overlap, same type), untyped span F1, per-type F1, top disagreements."""
import difflib, collections, pickle, json, sys
def parse(p):
    segs=[[]]
    for l in open(p,encoding='utf-8'):
        a=l.rstrip('\n').split('\t')
        if not a[0].strip():
            if segs[-1]: segs.append([])
        else: segs[-1].append((a[0],a[-1].strip()))
    return [s for s in segs if s]
A=parse(sys.argv[1]); S=parse(sys.argv[2])
# flatten with segment index
Af=[(w,t,k) for k,s in enumerate(A) for w,t in s]
Sf=[(w,t) for s in S for w,t in s]
sm=difflib.SequenceMatcher(None,[x[0] for x in Af],[x[0] for x in Sf],autojunk=False)
pairs=[]; excl_A=excl_S=0
for op,i1,i2,j1,j2 in sm.get_opcodes():
    if op=='equal':
        for a,b in zip(range(i1,i2),range(j1,j2)): pairs.append((Af[a][2],Af[a][1],Sf[b][1]))
    else: excl_A+=i2-i1; excl_S+=j2-j1; print('excluded',op,' '.join(x[0] for x in Af[i1:i2]),'|',' '.join(x[0] for x in Sf[j1:j2]))
# rebuild aligned segments (split also where alignment breaks)
segs=collections.OrderedDict()
for k,a,b in pairs: segs.setdefault(k,[]).append((a,b))
def spans(tags):
    out,i=set(),0
    while i<len(tags):
        t=tags[i]
        if t.startswith('S-'): out.add((i,i,t[2:])); i+=1
        elif t.startswith('B-'):
            j=i+1
            while j<len(tags) and tags[j]=='I-'+t[2:]: j+=1
            if j<len(tags) and tags[j]=='E-'+t[2:]: out.add((i,j,t[2:])); i=j+1
            else: i+=1
        else: i+=1
    return out
def kappa(a,b):
    n=len(a); po=sum(x==y for x,y in zip(a,b))/n
    ca,cb=collections.Counter(a),collections.Counter(b)
    pe=sum(ca[l]*cb[l] for l in set(a)|set(b))/(n*n)
    return (po-pe)/(1-pe), po
cats={k:'all' for k in segs}
ta,tb,EA,EB,SC=[],[],[],[],[]
malformed=collections.Counter()
for k,s in segs.items():
    x=[a for a,_ in s]; y=[b for _,b in s]
    ta+=[ 'O' if t=='O' else t[2:] for t in x]; tb+=['O' if t=='O' else t[2:] for t in y]
    ea,eb=spans(x),spans(y); EA.append(ea); EB.append(eb); SC.append(cats[k])
    for nm,tags,sp in (('A',x,ea),('S',y,eb)):
        cov=set(i for a_,b_,_ in sp for i in range(a_,b_+1))
        malformed[nm]+=sum(1 for i,t in enumerate(tags) if t!='O' and i not in cov)
R={}
R['segments']=len(segs); R['tokens']=len(ta); R['excluded_tokens']={'A':excl_A,'S':excl_S}
R['kappa'],R['po']=kappa(ta,tb)
both=[(x,y) for x,y in zip(ta,tb) if x!='O' or y!='O']
R['kappa_labelled'],_=kappa([x for x,_ in both],[y for _,y in both]); R['n_labelled_tokens']=len(both)
tp=sum(len(a&b) for a,b in zip(EA,EB)); na=sum(map(len,EA)); nb=sum(map(len,EB))
R['ent_A'],R['ent_B'],R['ent_match']=na,nb,tp; R['ent_F1']=2*tp/(na+nb)
# relaxed: overlap + same type
def ov(X,Y):
    return sum(1 for a in X if any(a[2]==b[2] and a[0]<=b[1] and b[0]<=a[1] for b in Y))
oa=sum(ov(a,b) for a,b in zip(EA,EB)); ob=sum(ov(b,a) for a,b in zip(EA,EB))
R['ent_F1_relaxed']=(oa/na*ob/nb*2)/(oa/na+ob/nb)
# span-only (ignore type)
st=sum(len({(i,j) for i,j,_ in a}&{(i,j) for i,j,_ in b}) for a,b in zip(EA,EB)); R['span_F1_untyped']=2*st/(na+nb)
R['malformed_tokens']=dict(malformed)
pt={}
for t in sorted({e[2] for s in EA+EB for e in s}):
    xa=[{e for e in s if e[2]==t} for s in EA]; xb=[{e for e in s if e[2]==t} for s in EB]
    m=sum(len(a&b) for a,b in zip(xa,xb)); n1=sum(map(len,xa)); n2=sum(map(len,xb))
    pt[t]=dict(n1=n1,n2=n2,match=m,F1=2*m/(n1+n2))
R['per_type']=pt
dis=collections.Counter((x,y) for x,y in zip(ta,tb) if x!=y)
R['top_disagreements']=[[a,b,c] for (a,b),c in dis.most_common(12)]
R['span_same_type_diff']=sum(1 for a,b in zip(EA,EB) for e in a for f in b if e[:2]==f[:2] and e[2]!=f[2])
print(json.dumps({k:v for k,v in R.items() if k not in('per_type',)},ensure_ascii=False,indent=1))
for t,v in pt.items(): print(f"{t:12s} {v['n1']:4d} {v['n2']:4d} {v['F1']:.3f}")
