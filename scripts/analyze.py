import pickle,glob,json,math,collections,numpy as np,pandas as pd
from scipy import stats
from exp_light import *
R=[pickle.load(open(f,'rb')) for f in sorted(glob.glob('runs/*.pkl'))]
ORDER=['CRF','Linear SVM','BiLSTM','BiLSTM+weights']
def ms(x,d=3):
    x=np.asarray(x,float); return f"{x.mean():.{d}f} ± {x.std(ddof=1) if len(x)>1 else 0:.{d}f}"
out={}
rows=[]
for kind in ['block','random']:
    for m in ORDER:
        rr=[r for r in R if r['kind']==kind and r['model']==m]
        if not rr: continue
        row=dict(split=kind,model=m,n=len(rr))
        for k in ['Acc','P','R','MicroF1','MacroF1','WeightedF1']:
            v=[float(r['summ'][k]) for r in rr]; row[k]=ms(v); row[k+'_mean']=float(np.mean(v))
        v=np.array([float(r['summ']['MicroF1']) for r in rr])
        if len(v)>1:
            h=stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/math.sqrt(len(v)); row['CI']=f"[{v.mean()-h:.3f}, {v.mean()+h:.3f}]"
        row['per_seed']=[round(x,3) for x in v]
        if rr[0]['extra']: row['dev']=ms([r['extra']['best_dev_F1'] for r in rr]); row['best_epochs']=[r['extra']['best_epoch'] for r in rr]
        row['nfeat']=[r['n_features'] for r in rr]
        rows.append(row)
S=pd.DataFrame(rows); print(S.drop(columns=[c for c in S.columns if c.endswith('_mean')]).to_string())
out['summary']=rows
# bootstrap seed 1 block
def counts(te,pred):
    return np.array([(len(set(spans_of[i])&set(get_spans(p))),len(get_spans(p)),len(spans_of[i])) for i,p in zip(te,pred)])
rng=np.random.default_rng(0)
boot={}
b1={r['model']:r for r in R if r['kind']=='block' and r['seed']==1}
te=b1['CRF']['te']; idx=rng.integers(0,len(te),size=(1000,len(te)))
C={m:counts(r['te'],r['pred']) for m,r in b1.items()}
def f1(c): s=c.sum(0); return 2*s[0]/(s[1]+s[2])
for m,c in C.items():
    s=c[idx].sum(1); boot[m]=2*s[:,0]/(s[:,1]+s[:,2])
best=max(C,key=lambda m:f1(C[m]))
sig=[]
for m in [x for x in ORDER if x in C]:
    lo,hi=np.percentile(boot[m],[2.5,97.5]); r=dict(model=m,f1=round(f1(C[m]),3),ci=f"[{lo:.3f}, {hi:.3f}]")
    if m!=best:
        d=boot[best]-boot[m]; r['diff']=f"{f1(C[best])-f1(C[m]):+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]"
        r['p']=round(min(1,2*min((d<=0).mean(),(d>=0).mean())),3)
    sig.append(r)
print(best,sig); out['sig']=sig; out['sig_best']=best
# paired comparison across seeds (pairwise vs CRF): mean diff + sign count
pw=[]
for m in ORDER[1:]:
    a=[float(r['summ']['MicroF1']) for r in sorted([r for r in R if r['kind']=='block' and r['model']=='CRF'],key=lambda r:r['seed'])]
    b=[float(r['summ']['MicroF1']) for r in sorted([r for r in R if r['kind']=='block' and r['model']==m],key=lambda r:r['seed'])]
    if len(a)==len(b)>1:
        d=np.array(b)-np.array(a); t=stats.ttest_rel(b,a); pw.append(dict(model=m,mean_diff=round(d.mean(),3),wins=int((d>0).sum()),n=len(d),p=round(float(t.pvalue),3)))
print(pw); out['paired_seeds']=pw
# per type
types=sorted({t for ss in spans_of for _,_,t in ss})
p1=get_split('block',1); trsup=collections.Counter(t for i in np.where(p1==0)[0] for _,_,t in spans_of[i])
pt=[]
for t in types:
    sup=[sum(1 for i in np.where(get_split('block',s)==2)[0] for _,_,x in spans_of[i] if x==t) for s in [1,2,3,4,5]]
    row=dict(type=t,train=trsup[t],test_mean=round(np.mean(sup),1),test_min=min(sup),test_max=max(sup))
    for m in ORDER:
        v=[r['per'][t]['f1-score'] if t in r['per'] else 0.0 for r in R if r['kind']=='block' and r['model']==m]
        if v: row[m]=ms(v,2); row[m+'_mean']=float(np.mean(v)); row[m+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else 0
    pt.append(row)
P=pd.DataFrame(pt); print(P[[c for c in P.columns if not c.endswith(('_mean','_sd'))]].to_string()); out['per_type']=pt

# ---- XLM-RoBERTa (trained on Colab T4 by the authors with the released notebook)
X=json.load(open('xlmr.json'))
xr=dict(split='block',model='XLM-RoBERTa',n=5,CI=X['CI'],per_seed=X['per_seed'],dev=X['dev'],best_epochs=X['best_epochs'],nfeat=[None]*5)
for k in ['Acc','P','R','MicroF1','MacroF1','WeightedF1']: xr[k]=X['summary'][k]; xr[k+'_mean']=X['means'][k]
out['summary'].append(xr)
out['xlmr_seed1']=X['seed1']
crf=[float(r['summ']['MicroF1']) for r in sorted([r for r in R if r['kind']=='block' and r['model']=='CRF'],key=lambda r:r['seed'])]
d=np.array(X['per_seed'])-np.array(crf); tt=stats.ttest_rel(X['per_seed'],crf)
out['paired_seeds'].append(dict(model='XLM-RoBERTa',mean_diff=round(float(d.mean()),3),wins=int((d>0).sum()),n=5,p=round(float(tt.pvalue),3)))
for r in out['per_type']:
    v=X['per_type'][r['type']]; r['XLM-RoBERTa']=f"{v[0]:.2f} ± {v[1]:.2f}"; r['XLM-RoBERTa_mean']=v[0]; r['XLM-RoBERTa_sd']=v[1]
P=pd.DataFrame(out['per_type'])
json.dump(out,open('results.json','w'),indent=1,default=float)
# heatmap
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Liberation Serif'
ms_=[m for m in ORDER+['XLM-RoBERTa'] if m+'_mean' in P]
M=P[[m+'_mean' for m in ms_]].values
fig,ax=plt.subplots(figsize=(8.4,7.6),dpi=200)
im=ax.imshow(M,cmap='Blues',vmin=0,vmax=1,aspect='auto')
lab=[f"{t} (n≈{int(round(n))})" for t,n in zip(P.type,P.test_mean)]
ax.set_yticks(range(len(P))); ax.set_yticklabels(lab,fontsize=12)
ax.set_xticks(range(len(ms_))); ax.set_xticklabels([m.replace('Linear ','').replace('BiLSTM+weights','BiLSTM+w').replace('XLM-RoBERTa','XLM-R') for m in ms_],fontsize=12.5)
for i in range(M.shape[0]):
    jb=M[i].argmax()
    for j in range(M.shape[1]):
        ax.text(j,i,f"{M[i,j]:.2f}\n±{P[ms_[j]+'_sd'][i]:.2f}",ha='center',va='center',fontsize=10.5,color='white' if M[i,j]>0.55 else 'black',fontweight='bold' if j==jb else 'normal')
cb=plt.colorbar(im,fraction=0.04); cb.set_label('F1')
plt.savefig('figs/fig6.png',bbox_inches='tight',facecolor='white')
