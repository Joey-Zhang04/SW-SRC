"""Fit one policy on mixed conditions, hold it fixed over the four test renderings."""
import numpy as np,csv,json,gzip,math,hashlib
from pathlib import Path
from src import sw_src_core as core,exp007_joint as j
root=Path(__file__).resolve().parents[1]
b=root/'partB'
worker=b/'worker'
def write(name,rows):
 with (b/(name+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
meta=json.load(open(root/'data/libri.json'))
rir=json.load(open(root/'data/rir.json'))['conditions']
idx=np.arange(1990)
mix=np.array([r['mix'] for r in meta])
fold=np.array([r['fold'] for r in meta])
f,c,t=[idx[fold==k] for k in ['fit','cal','test']]
assert (len(f),len(c),len(t))==(470,800,720)
speaker=np.array([r['utt_id'].split('-')[0] for r in meta])
assert sum(len(set(speaker[i])) for i in [f,c,t])==len(set(speaker))==134
assert all(np.ptp(np.bincount(mix[i]))<=1 for i in [f,c,t])
sp,cid=np.unique(speaker[t],return_inverse=True)
rng=np.random.default_rng(8048)
draws=rng.integers(0,len(sp),size=(10000,len(sp)))
boot_n=np.bincount(cid)[draws].sum(1)
def stats(D,N,a,alpha):
 m=int(a.sum())
 d,n=int(D[a].sum()),int(N[a].sum())
 return dict(total=len(a),m=m,D=d,N=n,coverage=m/len(a),word_coverage=n/int(N.sum()),cwer=d/n if m else None,violation=int(d/n>alpha) if m else None)
def score(name):
 records=json.load(gzip.open(worker/(name+'.json.gz')))
 bykey={(r['utt_id'],r['k']):r for r in records}
 assert len(bykey)==len(records)==7960
 rows=[[bykey[r['utt_id'],k] for r in meta] for k in range(4)]
 X,D,N,H=[np.asarray([[r[key] for r in cond] for cond in rows],float) for key in ('features','D','N','H')]
 assert X.shape==(4,1990,11) and np.isfinite(X).all() and (X[:,:,core.FEATURE_NAMES.index('hyp_word_count')]==H).all()
 assert N.max()==88 and N.min()>0 and (N==[r['N'] for r in meta]).all()
 assert np.all((D>=abs(N-H))&(D<=np.maximum(N,H)))
 x,d,n,h=[q[mix,idx] for q in (X,D,N,H)]
 hmax=min(90,math.ceil(np.percentile(h[f],98.5)))
 reg=core.MatchedFeatureScorers(seed=42).fit(x[f],d[f],n[f])
 S=np.stack([reg.score_rho(z) for z in X])
 s=S[mix,idx]
 for i,r in enumerate(meta):
    scores.append(dict(model=name,utt_id=r['utt_id'],fold=fold[i],mix=int(mix[i]),**{f'score_{k}':S[k,i] for k in range(4)}))
 for alpha in [.05,.08,.1,.15]:
    grid,policies=j.asr_policies(s,d,n,h,f,c,hmax,90,alpha)
    for method,policy in policies.items():
        lam=policy['lambda_hat'];gate=policy['H_max']
        key=dict(model=name,alpha=alpha,method='betting_fst' if method=='asr_only' else method)
        A=(S>=lam)&(H<=gate)
        a=A[mix,idx]
        cal=stats(d[c],n[c],a[c],alpha)
        mixed.append(dict(**key,H_fit=hmax,gate=gate,threshold=lam if np.isfinite(lam) else None,steps=policy.get('steps_passed'),cal_m=cal['m'],cal_D=cal['D'],cal_N=cal['N'],**stats(d[t],n[t],a[t],alpha)))
        for k in range(4):
            paired.append(dict(**key,k=k,T60=rir[k]['target'],**stats(D[k,t],N[k,t],A[k,t],alpha)))
        delta=A[0,t].astype(int)-A[3,t].astype(int)
        boot=100*np.bincount(cid,delta)[draws].sum(1)/boot_n
        lo,hi=np.quantile(boot,[.025,.975])
        drops.append(dict(**key,drop_pp=100*delta.mean(),lo_pp=lo,hi_pp=hi,lost=int((delta==1).sum()),gained=int((delta==-1).sum()),speakers=len(sp),replicates=len(boot)))
        if method=='asr_only':
            for sid in range(len(sp)):
                g=t[cid==sid]
                for k in range(4):
                    clusters.append(dict(**key,speaker=sp[sid],k=k,**stats(D[k,g],N[k,g],A[k,g],alpha)))
 print(name,hmax,'mixed rows',len(mixed),flush=True)
mixed=[];paired=[];drops=[];scores=[];clusters=[]
for name in ['whisper-large-v3','whisper-medium','wav2vec2-large-960h']:score(name)
for fn,rows in [('mixed',mixed),('paired',paired),('drop',drops),('scores',scores),('speakers',clusters)]:write(fn,rows)
json.dump(dict(mixed=mixed,paired=paired,drops=drops),open(b/'summary.json','w'),indent=2,allow_nan=False,default=lambda x:x.item())
