"""Post hoc stability of the primary split's most influential test speaker."""
import json,csv,numpy as np,pandas as pd
from slurp import read,models,write,out,core
speaker=next(csv.DictReader(open(out/'speaker_influence.csv')))['speaker']
assert speaker=='ME-144'
splits=pd.read_csv(out/'splits.csv')
rows=[x for x in csv.DictReader(open(out/'cells.csv')) if x['method']=='shared_delta_iut' and x['active']=='1']
result=[]
for model in models:
 ids,data,scores=read(model)
 sp=np.array([r['speaker_id'] for r in data])
 x,d,n,h=[np.array([r[k] for r in data],float) for k in ('features','D','N','H')]
 for (design,i),g in splits.groupby(['design','split']):
    take=[r for r in rows if r['design']==design and r['asr']==model and int(r['split'])==i]
    if not take:continue
    role=dict(zip(g.speaker,g.role))
    folds=np.array([role[s] for s in sp])
    f=folds=='fit'
    asr=core.MatchedFeatureScorers(seed=42).fit(x[f],d[f],n[f]).score_rho(x)
    def z(v):return (v-v[f].mean())/max(v[f].std(),1e-6)
    pred={}
    for r in take:
        key=r['provider']+'/'+r['task']
        if key not in pred:
            pred[key]=[np.array([s['slu'][key][k] for s in scores]) for k in ['error','confidence']]
        e,conf=pred[key]
        w=float(r['weight'])
        accepted=((w*z(asr)+(1-w)*z(conf))>=float(r['threshold']))&(h<=int(r['gate']))&(folds=='test')
        assert accepted.sum()==int(r['m']) and e[accepted].sum()==int(r['E'])
        keep=accepted&(sp!=speaker)
        assert keep.any()
        result.append(dict(**{k:r[k] for k in ['design','split','asr','provider','task','aw','au']},speaker=speaker,role=role[speaker],m=int(r['m']),E=int(r['E']),before=int(r['bad_slu']),loo_m=keep.sum(),loo_E=e[keep].sum(),after=int(e[keep].mean()>float(r['au']))))
write('influence_cells',result)
q=pd.DataFrame(result)
q['resolved']=((q.before==1)&(q.after==0)).astype(int)
q['introduced']=((q.before==0)&(q.after==1)).astype(int)
summary=q.groupby(['design','speaker','role']).agg(splits=('split','nunique'),active=('m','size'),bad_slu=('before','sum'),bad_slu_loo=('after','sum'),resolved=('resolved','sum'),introduced=('introduced','sum'))
summary.to_csv(out/'influence_roles.csv')
print(summary.to_string())
