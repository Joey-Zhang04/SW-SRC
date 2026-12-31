"""CPU-only replay using frozen downstream labels, confidences and acoustic features."""
from pathlib import Path
import json,math,csv,sys,hashlib
import numpy as np
from itertools import product
from src import sw_src_core as core,exp007_joint as j
base=Path(__file__).resolve().parents[1]
old=base.parent/'run_007_acl_main_boost'
out=base/'partA'
models=['whisper-medium','wav2vec2-large-960h']
roles=['fit','cal','test']
K=412
def write(name,rows):
 with (out/(name+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
def read(model):
 def get(p):
    return {r['utt_id']:r for r in map(json.loads,open(old/p)) if r['fold']!='slu_train'}
 a=get('predictions/'+model+'/slurp.jsonl')
 b=get('partA/'+model+'/scores.jsonl')
 ids=sorted(a)
 assert len(ids)==6000==len(set(r['slurp_id'] for r in a.values())) and a.keys()==b.keys()
 for i in ids:
    assert a[i]['fold']==b[i]['fold']
    for key,x in b[i]['slu'].items():
        assert x['label']==a[i][key.split('/')[1]] and x['error']==int(x['label']!=x['pred'])
 return np.array(ids),[a[i] for i in ids],[b[i] for i in ids]
def balanced(group,spks,f,c,seed):
 # Balanced incomplete blocks, then random 2x2 swaps keep all margins.
 rng=np.random.default_rng(seed)
 m=np.digitize((np.arange(59)[None,:]-np.arange(10)[:,None]*59//10)%59,[f,f+c])
 m=m[:,rng.permutation(59)]
 z=np.bincount(group)
 totals=np.stack([np.bincount(a,z) for a in m])
 target=totals.mean(0)
 for step in range(18000):
    i,k=rng.choice(10,2,replace=False)
    a,b=rng.choice(3,2,replace=False)
    l=np.flatnonzero((m[i]==a)&(m[k]==b))
    r=np.flatnonzero((m[k]==a)&(m[i]==b))
    if not len(l)*len(r):continue
    s,t=rng.choice(l),rng.choice(r)
    diff=z[t]-z[s]
    gain=diff*(totals[i,b]+totals[k,a]-totals[i,a]-totals[k,b]-2*diff)
    if step<7000 or gain>=0:
        totals[i,a]+=diff;totals[k,b]+=diff
        totals[i,b]-=diff;totals[k,a]-=diff
        m[i,s],m[k,t],m[k,s],m[i,t]=b,b,a,a
 assert all(np.ptp((m==r).sum(0))<=1 for r in range(3))
 assert all(list(np.bincount(row))==[f,c,59-f-c] for row in m)
 assert np.array_equal(totals,np.stack([np.bincount(a,z) for a in m]))
 print(c,totals.min(0),totals.max(0))
 return m
def schedules(data):
 spks,g=np.unique([r['speaker_id'] for r in data],return_inverse=True)
 assert len(spks)==59 and np.bincount(g).max()==K
 original=np.array([roles.index(r['fold']) for r in data])
 primary=np.array([original[g==i][0] for i in range(59)])
 assert np.array_equal(primary[g],original)
 configs=[('primary',0,primary)]
 for f,c,seed in [(12,23,8023),(10,35,8035)]:
    configs.extend((f'G{c}',i+1,row) for i,row in enumerate(balanced(g,spks,f,c,seed)))
 write('splits',[dict(design=name,split=i,speaker=s,role=roles[r],n=n) for name,i,assign in configs for s,r,n in zip(spks,assign,np.bincount(g))])
 return [(name,i,assign[g]) for name,i,assign in configs]
def cluster(s,d,n,h,e,cid,grid,hmax,aw,au):
 # Speaker roster bound is fixed before calibration. Include zero mass speakers.
 sizes=np.bincount(cid)
 words=np.bincount(cid,n)
 assert sizes.max()<=K and max(n)<=80
 def ceiling(v):
    return np.prod(1+.9*np.sort(v)[3:])
 diag=dict(wer_ceiling=ceiling(aw*words/(80*K)),slu_ceiling=ceiling(au*sizes/((1-au)*K)))
 counts=[0,0]
 for t,lam in enumerate(grid):
    gate=(s>=lam)&(h<=hmax)
    z=(d-aw*n)*gate
    E=np.bincount(cid,gate*e)
    M=np.bincount(cid,gate.astype(float))
    p,e1=core.betting_pvalue(np.bincount(cid,z),aw*80*K,80*K,5,2042+t)
    q,e2=core.betting_pvalue(E-au*M,au*K,(1-au)*K,5,2042+t)
    u,_=core.betting_pvalue(z,aw*80,80,5,2042+t)
    assert e1<=diag['wer_ceiling']+1e-8 and e2<=diag['slu_ceiling']+1e-8
    if t==0:diag.update(wer_e1=e1,slu_e1=e2)
    for k,prob in enumerate([p,u]):
        if counts[k]==t and max(prob,q)<=.05:counts[k]+=1
    if max(counts)<=t:break
 return [(dict(lambda_hat=grid[k-1] if k else math.inf,H_max=hmax,steps_passed=k),diag) for k in counts]
def attribution(keys,cal,test,err,sp,sc,au):
 result=dict(**keys)
 for role,idx in [('cal',cal),('test',test)]:
    groups,cid=np.unique(sp[idx],return_inverse=True)
    m=np.bincount(cid);k=np.bincount(cid,err[idx]);p=k/m
    G=len(m);M=sum(m);rate=sum(k)/M
    b=sum(m*(p-rate)**2)/(G-1)
    w=sum(m*p*(1-p))/(M-G)
    eff=(M-m@m/M)/(G-1)
    den=b+(eff-1)*w
    icc=(b-w)/den if den else None
    result.update({role+'_'+a:v for a,v in dict(m=M,errors=int(sum(k)),rate=rate,excess=rate-au,speakers=G,icc=icc,sd=np.std(p,ddof=1),mean_speaker_rate=p.mean()).items()})
    for s in sorted(set(sp[folds[role]])):
        loc=sp[idx]==s
        n=loc.sum();bad=int(err[idx][loc].sum())
        loo=(sum(k)-bad)/(M-n) if n<M else None
        speakers.append(dict(**keys,role=role,speaker=s,total=int(sum(sp[folds[role]]==s)),m=n,errors=bad,rate=bad/n if n else None,excess_errors=bad-au*n,loo_rate=loo,loo_resolves=int(rate>au and loo is not None and loo<=au)))
 mix=within=tv=0.
 for label in sorted(set(sc)):
    x,y=err[cal][sc[cal]==label],err[test][sc[test]==label]
    if not (len(x)+len(y)):continue
    a,b=len(x)/len(cal),len(y)/len(test)
    r=x.mean() if len(x) else y.mean()
    t=y.mean() if len(y) else r
    mix+=(b-a)*(r+t)/2;within+=(a+b)*(t-r)/2;tv+=abs(b-a)/2
    scenarios.append(dict(**keys,scenario=label,cal_n=len(x),cal_bad=int(sum(x)),test_n=len(y),test_bad=int(sum(y)),composition=(b-a)*(r+t)/2,within=(a+b)*(t-r)/2))
 assert abs(result['test_rate']-result['cal_rate']-mix-within)<1e-10
 attribution_rows.append(dict(**result,violates=int(result['test_rate']>au),scenario_mix=mix,within_scenario=within,tv=tv))
def iut_function():
 # Import only the calibration routine, without training/decoder dependencies.
 import ast,typing
 tree=ast.parse((base.parents[2]/'src/run_exp005_arr_ablations.py').read_text())
 fn=next(n for n in tree.body if getattr(n,'name','')=='calibrate_joint_sw_src_iut')
 ns=dict(vars(core),**{'Dict':typing.Dict,'Any':typing.Any})
 exec(ast.unparse(fn),ns)
 return ns[fn.name]
iut=iut_function()
def evaluate(model,ids,records,scores,configs):
 global folds
 def vector(k):return np.asarray([r[k] for r in records])
 X,d,n,h=[vector(k).astype(float) for k in ('features','D','N','H')]
 sp=vector('speaker_id');sc=vector('scenario')
 assert max(n)<=80 and np.isfinite(X).all()
 ref={(r['provider'],r['task'],r['alpha_wer'],r['alpha_slu'],r['method']):r for r in json.load(open(old/'partA'/model/'cells.json'))}
 for design,iteration,fold in configs:
    folds={role:np.flatnonzero(fold==k) for k,role in enumerate(roles)}
    fit,cal,test=folds.values()
    _,cid=np.unique(sp[cal],return_inverse=True)
    hmax=min(80,math.ceil(np.percentile(h[fit],98.5)))
    scorer=core.MatchedFeatureScorers(seed=42).fit(X[fit],d[fit],n[fit])
    asr=scorer.score_rho(X)
    if design=='primary':
        assert np.allclose(asr,[r['asr_score'] for r in scores],atol=1e-10,rtol=1e-10)
    def z(x):return (x-x[fit].mean())/max(1e-6,x[fit].std())
    za=z(asr)
    ranks=test[np.lexsort((ids[test],-asr[test]))]
    gated=ranks[h[ranks]<=hmax]
    policies={aw:j.asr_policies(asr,d,n,h,fit,cal,hmax,80,aw)[1] for aw in j.WER}
    for branch in scores[0]['slu']:
        provider,task=branch.split('/')
        e,conf=[np.array([r['slu'][branch][key] for r in scores],float) for key in ['error','confidence']]
        zc=z(conf)
        for aw,au in product(j.WER,j.SLU):
            keys=dict(design=design,split=iteration,asr=model,provider=provider,task=task,aw=aw,au=au)
            weight=j.choose_weight(za[fit],zc[fit],d[fit],n[fit],h[fit],e[fit],hmax,aw,au)
            s=weight*za+(1-weight)*zc
            grid=core.build_dfit_fst_grid(s[fit],d[fit],n[fit],h[fit],hmax,aw,80,grid_size=40,Y_slu_fit=e[fit],alpha_slu=au)
            sg=core.build_dfit_fst_grid(conf[fit],d[fit],n[fit],h[fit],10**9,1.,80,grid_size=40,Y_slu_fit=e[fit],alpha_slu=au)
            args=(s[cal],d[cal],n[cal],h[cal],e[cal])
            methods={k:(iut(*args,grid,hmax,80,aw,au,split_delta=bool(ix)),s) for ix,k in enumerate((j.SHARED,'split_delta_half'))}
            assert methods[j.SHARED][0]['steps_passed']>=methods['split_delta_half'][0]['steps_passed']
            for k,(policy,diag) in zip(('cluster_joint','hybrid_slu'),cluster(*args,cid,grid,hmax,aw,au)):
                methods[k]=(policy,s)
            diagnostics.append(dict(**keys,**diag))
            methods['sgr_slu']=(core.calibrate_sgr_clopper_pearson(conf[cal],e[cal],sg,alpha_slu=au,delta=.05,mode='fst'),conf)
            for k in ['asr_only','clipped_crc','plugin','accept_all']:methods[k]=(policies[aw][k],asr)
            allbad=d[test].sum()/n[test].sum()>aw or e[test].mean()>au
            for method,(p,score) in methods.items():
                lam,cap=p['lambda_hat'],p['H_max']
                def accepted(idx):return idx[(score[idx]>=lam)&(h[idx]<=cap)]
                ca,te=accepted(cal),accepted(test)
                m=len(te);active=m>0
                D,N,E=map(int,(d[te].sum(),n[te].sum(),e[te].sum()))
                bw=active and D/N>aw
                bu=active and E/m>au
                match=(gated if cap==hmax else ranks)[:m]
                assert len(match)==m
                row=dict(**keys,method=method,weight=weight if score is s else None,H_fit=hmax,gate=cap,threshold=lam if np.isfinite(lam) else None,steps=p.get('steps_passed'),cal_total=len(cal),cal_m=len(ca),cal_E=int(e[ca].sum()),cal_D=int(d[ca].sum()),cal_N=int(n[ca].sum()),test_total=len(test),m=m,D=D,N=N,E=E,coverage=m/len(test),cwer=D/N if m else None,slu=E/m if m else None,active=int(active),bad_wer=int(bw),bad_slu=int(bu),bad_either=int(bw or bu),all_bad=int(allbad),rescue=int(active and allbad and not(bw or bu)),matched_E=int(e[match].sum()),matched_D=int(d[match].sum()),matched_N=int(n[match].sum()))
                if design=='primary' and method not in ('cluster_joint','hybrid_slu'):
                    prior=ref[provider,task,aw,au,method]
                    a=prior['test']['all']
                    assert [a[i] for i in ['m_acc','d_acc','n_acc','k_err']]==[m,D,N,E],keys
                    if method==j.SHARED and active:attribution(keys,ca,te,e,sp,sc,au)
                cells.append(row)
    print(model,design,iteration,len(cells),flush=True)
if __name__=='__main__':
 cells=[];diagnostics=[];attribution_rows=[];speakers=[];scenarios=[]
 inputs=[read(m) for m in models]
 assert np.array_equal(inputs[0][0],inputs[1][0])
 assert all(all(x[key]==y[key] for key in ('speaker_id','fold','scenario','intent','slurp_id','N')) for x,y in zip(inputs[0][1],inputs[1][1]))
 configs=schedules(inputs[0][1])
 for model,inp in zip(models,inputs):evaluate(model,*inp,configs)
 assert len(cells)==21*128*9 and len(attribution_rows)==43 and sum(r['violates'] for r in attribution_rows)==14
 for name,data in [('cells',cells),('attribution',attribution_rows),('speakers',speakers),('scenarios',scenarios),('cluster',diagnostics)]:write(name,data)
