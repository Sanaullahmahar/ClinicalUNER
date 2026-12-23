import os,sys,re,math,random,collections,time,pickle,numpy as np
from seqeval.metrics import classification_report, accuracy_score
from seqeval.scheme import IOBES
D=pickle.load(open('corpus_v12.pkl','rb'))
segs=D['segs']; groups=D['groups']; cat=D['cat']; N=len(segs)
words_of=[[w for w,_ in s] for s in segs]; tags_of=[[l for _,l in s] for s in segs]
all_tags=['O']+sorted({t for s in tags_of for t in s}-{'O'}); tag2id={t:i for i,t in enumerate(all_tags)}
ntok=[len(w) for w in words_of]
RATIOS=(0.70,0.15,0.15); MAX_LEN=256
def get_spans(tags):
    spans,i,n=[],0,len(tags)
    while i<n:
        t=tags[i]
        if t.startswith('S-'): spans.append((i,i,t[2:])); i+=1
        elif t.startswith('B-'):
            typ=t[2:]; j=i+1
            while j<n and tags[j]=='I-'+typ: j+=1
            if j<n and tags[j]=='E-'+typ: spans.append((i,j,typ)); i=j+1
            else: i+=1
        else: i+=1
    return spans
spans_of=[get_spans(t) for t in tags_of]
def split_by_group(gr,weights,seed,ratios=RATIOS):
    rng=random.Random(seed); uniq=list(dict.fromkeys(gr)); rng.shuffle(uniq)
    gw=collections.Counter()
    for g,w in zip(gr,weights): gw[g]+=w
    total=sum(gw.values()); target=[r*total for r in ratios]; assign={}; filled=[0,0,0]; idx=0
    for part in (2,1):
        while idx<len(uniq) and filled[part]<target[part]:
            assign[uniq[idx]]=part; filled[part]+=gw[uniq[idx]]; idx+=1
    for g in uniq[idx:]: assign[g]=0
    return np.array([assign[g] for g in gr])
def get_split(kind,seed):
    return split_by_group(groups if kind=='block' else list(range(N)),ntok,seed)
def evaluate(y_true,y_pred):
    rep=classification_report(y_true,y_pred,mode='strict',scheme=IOBES,output_dict=True,zero_division=0)
    per={k:v for k,v in rep.items() if k not in('micro avg','macro avg','weighted avg')}; m=rep['micro avg']
    return dict(Acc=accuracy_score(y_true,y_pred),P=m['precision'],R=m['recall'],MicroF1=m['f1-score'],MacroF1=rep['macro avg']['f1-score'],WeightedF1=rep['weighted avg']['f1-score']),per
def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s)
    except Exception: pass
def word_feats(words,i):
    w=words[i]; f={'bias':1.0,'w':w,'len':len(w),'BOS':i==0,'EOS':i==len(words)-1}
    for k in (1,2,3): f['p%d'%k]=w[:k]; f['s%d'%k]=w[-k:]
    for off in (-2,-1,1,2):
        j=i+off
        if 0<=j<len(words): f['w%+d'%off]=words[j]
    return f
feats_of=[[word_feats(w,i) for i in range(len(w))] for w in words_of]
def run_crf(tr,dv,te,seed):
    import sklearn_crfsuite
    crf=sklearn_crfsuite.CRF(algorithm='lbfgs',c1=0.1,c2=0.1,max_iterations=100,all_possible_transitions=True)
    crf.fit([feats_of[i] for i in tr],[tags_of[i] for i in tr])
    run_crf.n_features=len(crf.attributes_)
    return crf.predict([feats_of[i] for i in te]),None
def _to32(X):
    X=X.tocsr().astype(np.float64); X.indices=X.indices.astype(np.int32); X.indptr=X.indptr.astype(np.int32); return X
def run_svm(tr,dv,te,seed):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.svm import LinearSVC
    vec=DictVectorizer(); Xtr=_to32(vec.fit_transform([f for i in tr for f in feats_of[i]])); ytr=[t for i in tr for t in tags_of[i]]
    run_svm.n_features=Xtr.shape[1]
    clf=LinearSVC(C=0.5,max_iter=2000,random_state=seed).fit(Xtr,ytr)
    Xte=_to32(vec.transform([f for i in te for f in feats_of[i]])); p=list(clf.predict(Xte)); out=[];k=0
    for i in te: out.append(p[k:k+ntok[i]]); k+=ntok[i]
    return out,None
import torch,torch.nn as nn
torch.set_num_threads(2)
class BiLSTMTagger(nn.Module):
    def __init__(s,V,T,emb=200,hid=128,layers=2,drop=0.3):
        super().__init__(); s.emb=nn.Embedding(V,emb,padding_idx=0)
        s.lstm=nn.LSTM(emb,hid,num_layers=layers,bidirectional=True,batch_first=True,dropout=drop)
        s.drop=nn.Dropout(drop); s.fc=nn.Linear(2*hid,T)
    def forward(s,x):
        h,_=s.lstm(s.drop(s.emb(x))); return s.fc(s.drop(h))
def run_bilstm(tr,dv,te,seed,weighted=False,epochs=50,patience=5,bs=32):
    set_seed(seed)
    counts=collections.Counter(w for i in tr for w in words_of[i]); vocab={'<pad>':0,'<unk>':1}
    for w in counts: vocab[w]=len(vocab)
    def items(idx): return [(i,[vocab.get(w,1) for w in words_of[i]],[tag2id[t] for t in tags_of[i]]) for i in idx]
    Itr,Idv,Ite=items(tr),items(dv),items(te); T=len(all_tags)
    cw=None
    if weighted:
        fr=collections.Counter(l for it in Itr for l in it[2]); cw=torch.ones(T)
        for l in range(T): cw[l]=1.0/math.sqrt(max(fr.get(l,1),1))
        cw=cw/cw.mean()
    model=BiLSTMTagger(len(vocab),T); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
    lf=nn.CrossEntropyLoss(weight=cw,ignore_index=-100)
    def pad(b,wd=0.0):
        L=max(len(x[1]) for x in b); X=torch.zeros(len(b),L,dtype=torch.long); Y=torch.full((len(b),L),-100,dtype=torch.long)
        for k,x in enumerate(b):
            ids=torch.tensor(x[1])
            if wd>0: ids=torch.where(torch.rand(len(ids))<wd,torch.ones_like(ids),ids)
            X[k,:len(ids)]=ids; Y[k,:len(ids)]=torch.tensor(x[2])
        return X,Y
    def predict(its):
        model.eval(); out=[]
        with torch.no_grad():
            for k in range(0,len(its),64):
                b=its[k:k+64]; X,_=pad(b); pr=model(X).argmax(-1).tolist()
                out+= [[all_tags[j] for j in p[:len(x[1])]] for x,p in zip(b,pr)]
        return out
    best,bs_,bad,hist=-1,None,0,[]
    for ep in range(epochs):
        model.train(); random.shuffle(Itr)
        for k in range(0,len(Itr),bs):
            X,Y=pad(Itr[k:k+bs],0.1); opt.zero_grad(); loss=lf(model(X).reshape(-1,T),Y.reshape(-1)); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        f1=evaluate([tags_of[i] for i in dv],predict(Idv))[0]['MicroF1']; hist.append(f1)
        if f1>best: best,bad,bs_=f1,0,{k:v.clone() for k,v in model.state_dict().items()}; bep=ep+1
        else:
            bad+=1
            if bad>=patience: break
    model.load_state_dict(bs_)
    return predict(Ite),dict(best_dev_F1=best,best_epoch=bep,epochs_run=len(hist))
MODELS={'CRF':run_crf,'Linear SVM':run_svm,'BiLSTM':run_bilstm,'BiLSTM+weights':lambda a,b,c,s:run_bilstm(a,b,c,s,weighted=True)}
if __name__=='__main__':
    kind,model,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
    part=get_split(kind,seed); tr,dv,te=[list(np.where(part==k)[0]) for k in (0,1,2)]
    t0=time.time(); pred,extra=MODELS[model](tr,dv,te,seed)
    yt=[tags_of[i] for i in te]; summ,per=evaluate(yt,pred)
    nf=getattr(MODELS[model],'n_features',None)
    os.makedirs('runs',exist_ok=True)
    pickle.dump(dict(kind=kind,model=model,seed=seed,te=te,pred=pred,summ=summ,per=per,extra=extra,secs=time.time()-t0,n_features=nf),open(f'runs/{kind}_{model.replace(" ","_")}_{seed}.pkl','wb'))
    print(kind,model,seed,{k:round(v,3) for k,v in summ.items()},extra,round(time.time()-t0),'s',nf)
