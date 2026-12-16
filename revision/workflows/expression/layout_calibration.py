"""Post hoc: out-of-fold calibration with whole PAC layouts held out.
Purge training compounds at the molecular-connectivity level for every outer
and inner split. Fit on the original training partition. No test-based choices.
Invoke 'plan', folds 0..4, 'freeze', 'score' in order, in a fresh directory."""
import sys, json, numpy as np, torch, pandas as pd
from functools import lru_cache
from rdkit import Chem, RDLogger
from pathlib import Path
from itertools import combinations
import fit, score
from prepare import SEED,digest,save_json,load_json,key
RDLogger.DisableLog('rdApp.*')
root=Path(sys.argv[1])
phase=sys.argv[2]
fitdata=root/'prepared/fit_data.npz'
original=load_json(root/'run01/fit_complete.json')
assert digest(fitdata)==original['fit_data_sha256'] and digest(Path(fit.__file__))==original['fit_code_sha256']
assert digest(Path(score.__file__))==original['score_code_sha256']
ridges=(.0001,.001,.01,.1,.3,1.,3.,10.,30.,100.)
@lru_cache(None)
def connectivity(s):
    mol=Chem.MolFromSmiles(s)
    v=Chem.MolToInchiKey(mol).split('-')[0] if mol else ''
    assert len(v)==14
    return v
def labels(groups):
    return set(g[0] for g in groups)
def make_plan(groups):
    out={}
    ids={s:connectivity(s) for s in sorted(labels(groups))}
    layouts=sorted({g[2] for g in groups},key=lambda s:key('PAC_layout',s))
    for fold in range(5):
        val=set(layouts[fold::5])
        held=[g for g in groups if g[2] in val]
        blocked={ids[g[0]] for g in held}
        train=[g for g in groups if g[2] not in val and ids[g[0]] not in blocked]
        available=sorted({g[2] for g in train},key=lambda s:key('inner_pac',fold,s))
        inner=set(available[:max(1,len(available)//10)])
        iv=[g for g in train if g[2] in inner]
        excluded={ids[g[0]] for g in iv}
        it=[g for g in train if g[2] not in inner and ids[g[0]] not in excluded]
        for left,right in [(it,iv),(it+iv,held)]:
            assert {ids[g[0]] for g in left}.isdisjoint(ids[g[0]] for g in right)
            assert {g[2] for g in left}.isdisjoint(g[2] for g in right)
        out[str(fold)]={'held':sorted(val),'inner':sorted(inner),'train_n':len(labels(it)),'inner_n':len(labels(iv)),'held_n':len(labels(held)),'outer_purged_n':len(groups)-len(train)-len(held)}
    save_json(Path('layout_plan.json'),{'folds':out,'keys':ids,'ridge_grid':list(ridges),'code':digest(Path(__file__))})
def single(groups,fold,dev):
    plan=load_json(Path('layout_plan.json'));ids=plan['keys'];assert plan['code']==digest(Path(__file__))
    spec=plan['folds'][str(fold)]
    val=set(spec['held']);inner=set(spec['inner'])
    held=[g for g in groups if g[2] in val]
    blocked={ids[g[0]] for g in held}
    train=[g for g in groups if g[2] not in val and ids[g[0]] not in blocked]
    iv=[g for g in train if g[2] in inner]
    exclude={ids[g[0]] for g in iv}
    it=[g for g in train if g[2] not in inner and ids[g[0]] not in exclude]
    model,loc,scale,epochs,_=fit.fit_network(fit.roles(it,1),fit.roles(iv,1),dev,SEED+fold)
    center,noise,signal=fit.estimate_covariances(train,dev)
    summary={'epochs':epochs,'code':digest(Path(__file__)),'spec':spec}
    for r in (1,2):
        sx,y,_,names,w=fit.roles(held,r)
        t=torch.as_tensor(sx,device=dev)
        x=t.mean(1)
        y=torch.as_tensor(y,device=dev)
        w=torch.as_tensor(w,device=dev,dtype=torch.float64)
        imr,agg=fit.network_predictions(model,loc,scale,t)
        grams=[]
        for ridge in ridges:
            eb=center.float()+(x-center.float())@fit.eb_matrix(noise,signal,ridge,r)
            grams.append(fit.gram((imr,agg,eb,x),y,w))
        summary[str(r)]={'n':len(set(names)),'grams':grams}
    save_json(Path(f'fold{fold}.json'),summary)
    print(fold,epochs,spec['train_n'],spec['held_n'])
def optimize(q,k):
    conv=[]
    for m in range(1,k+1):
        for ix in combinations(range(k),m):
            a=q[np.ix_(ix,ix)]
            lhs=np.block([[a,np.ones((m,1))],[np.ones((1,m)),np.zeros((1,1))]])
            part=np.linalg.lstsq(lhs,np.r_[np.zeros(m),1.],rcond=None)[0][:-1]
            if part.min()<-1e-9:continue
            v=np.zeros(4);v[list(ix)]=part.clip(0);v/=v.sum()
            conv.append((float(v@q@v),v.tolist()))
    return min(conv)
def freeze(groups,dev):
    rows=[load_json(Path(f'fold{i}.json')) for i in range(5)]
    assert all(r['code']==digest(Path(__file__)) for r in rows)
    eps=np.median([r['epochs'] for r in rows],axis=0).astype(int).tolist()
    model,loc,scale,_,_=fit.fit_network(fit.roles(groups,1),None,dev,SEED,final_epochs=eps)
    center,noise,signal=fit.estimate_covariances(groups,dev)
    ops={}; opts={}
    for r in [1,2]:
        blocks=[row[str(r)] for row in rows]
        gs=np.sum([b['grams'] for b in blocks],axis=0)/sum(b['n'] for b in blocks)
        assert np.isfinite(gs).all()
        o={'EB_oof_mse':gs[:,2,2].tolist(),'Raw_oof_mse':float(gs[0,3,3])}
        for tag,imax,k in [('PAC',4,3),('PACwide',len(ridges),3),('PACwideRaw',len(ridges),4)]:
            j=int(np.argmin(gs[:imax,2,2]))
            mse,w=optimize(gs[j],k)
            o[tag]={'w':w,'ridge':ridges[j],'oof_mse':mse}
            ops[(r,tag)]=fit.eb_matrix(noise,signal,ridges[j],r).cpu()
        opts[str(r)]=o
        print(r,o)
    torch.save({'model':model.state_dict(),'loc':loc,'scale':scale,'center':center.float(),'ops':ops},'calibrated.pt')
    save_json(Path('freeze.json'),dict(epochs=eps,options=opts,ridges=list(ridges),sha=digest(Path('calibrated.pt')),code=digest(Path(__file__)),train=digest(fitdata)))
if phase!='score':
    groups,_,_=fit.open_fit(fitdata)
    if phase=='plan':make_plan(groups)
    elif phase=='freeze':freeze(groups,fit.device())
    else:single(groups,int(phase),fit.device())
else:
    dev=fit.device()
    f=load_json(Path('freeze.json'))
    assert f['code']==digest(Path(__file__)) and f['sha']==digest(Path('calibrated.pt'))
    assert original['archive_sha256']==digest(root/'run01/fitted.pt')
    assert original['design_sha256']==digest(root/'prepared/design.json')
    ds=root/'prepared/score_data.npz'
    assert digest(ds)==load_json(root/'prepared/score_materialized.json')['data_sha256']
    design=load_json(root/'prepared/design.json')
    orig=torch.load(root/'run01/fitted.pt',weights_only=True,map_location='cpu')
    ck=torch.load('calibrated.pt',weights_only=True,map_location=dev)
    net=fit.PairedRegressors(len(orig['features'])).to(dev)
    net.load_state_dict(ck['model']);net.eval()
    allout=[]
    for r in (1,2):
        with np.load(ds,allow_pickle=False) as data:
            sx,y,others,qs=score.pair_arrays(data,design,r)
        origpred=score.predict(sx,orig,r,dev)[0]
        predictions=dict(zip(fit.METHODS,origpred))
        sup=torch.as_tensor(sx,device=dev)
        x=sup.mean(1)
        imr,agg=fit.network_predictions(net,ck['loc'],ck['scale'],sup)
        for tag in ['PAC','PACwide','PACwideRaw']:
            eb=ck['center']+(x-ck['center'])@ck['ops'][r,tag]
            w=f['options'][str(r)][tag]['w']
            if tag=='PACwide':predictions['EBwide']=eb.cpu().numpy()
            predictions[tag]=sum(a*b for a,b in zip(w,[imr,agg,eb,x])).cpu().numpy()
        names=list(predictions)
        pts,draws,*_=score.statistics(np.stack(list(predictions.values())),y,others,qs,design['feature_map'],orig,r,dev)
        for metric,v in pts.items():
            for j,name in enumerate(names):
                for ref in ('absolute','Raw','EB','ReCA','EBwide','PACwide'):
                    if ref==name:continue
                    i=names.index(ref) if ref!='absolute' else None
                    lo,hi=np.quantile(draws[metric][:,j]-(draws[metric][:,i] if i is not None else 0),[.025,.975])
                    allout.append([r,name,ref,metric,v[j]-(v[i] if i is not None else 0),lo,hi,len(qs)])
        print('scored',r,names,pts['profile_RMSE'],pts['hallmark_r'])
    frame=pd.DataFrame(allout,columns=['budget','method','ref','metric','estimate','lo','hi','n'])
    old=pd.read_csv(root/'results/metrics.csv')
    both=old.merge(frame[frame.ref=='absolute'],on=['budget','method','metric'],validate='1:1')
    assert len(both)==len(old) and abs(both.estimate_x-both.estimate_y).max()<1e-6
    frame.to_csv('sensitivity.csv',index=False)
    print('replayed all original cells',len(both))
