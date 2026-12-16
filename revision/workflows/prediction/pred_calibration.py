"""Compare task-specific convex weights on the original BBBC047 development data."""
import sys, os, json, csv
from pathlib import Path
import torch, numpy as np
from pred_targets import experiment
from run_fig5 import SEEDS, SETTINGS, VERSION, stable_seed, sha256, read_json, write_json
from training import fit_student

def grid(b):
    return {(i,j,4-i-j):f'g{i}{j}{4-i-j}' for i in range(5) for j in range(5-i) if b>2 or j==0}
def library(b):
    return {v:np.array(k)/4 for k,v in grid(b).items()}|{'profile':None}
REUSE={'g400':'IMR+Residual','g004':'EB+Residual','profile':'ReCA+Residual'}
BR=('cfra_base','raw_minus_cfra')
def gen(t,folder,b,side):
    agg=np.empty_like(t['imr_'+side])
    visited=np.zeros(len(agg))
    for fold in (range(5) if side=='train' else ['validation']):
        q=np.load(folder/f'agg_{fold}.npz')
        assert q['error']<1e-5
        agg[q['index']]=q['agg']
        visited[q['index']]+=1
    assert np.all(visited==1)
    return t['imr_'+side],agg,t['eb_'+side]
def combo(w,x):
    return sum(s*float(c) for s,c in zip(x,w) if c>0).astype(np.float32)
def saved(folder,prev,b,k,sd,branch):
    return ((prev/'checkpoints'/REUSE[k] if k in REUSE else folder/'grid'/k)/str(sd)/(branch+'.pt'))
def infer(L,state,ds):
    model=L.BASE.CAP.StudentWidth(*L.DIMS).cuda()
    model.load_state_dict(state['state_dict'])
    return L.BASE.CAP.predict_single(model,ds,state['stats'],SETTINGS.batch_size,torch.device('cuda'))
def train(root,b,out,worker,parts):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    dr=Path(out)/('budget'+str(b))
    exp=experiment(root)
    L=exp.legacy
    prev=exp.directory(b)
    tfile=prev/'ATTRIBUTION_TARGETS.npz'
    target_info=read_json(prev/'TARGETS_READY.json')
    assert sha256(tfile)==target_info['sha256'] and not target_info['test_profiles_used']
    ex=exp.examples(('train','valid'),b)
    ins=exp.features(('train','valid'))
    with np.load(tfile,allow_pickle=False) as src:t={k:src[k] for k in src.files if 'reproduced' not in k and 'pca_' not in k}
    tr,va=(L.split(ins[s],ex[s],t['raw_'+s]) for s in ['train','valid'])
    for s in ['train','valid']:
        assert np.array_equal(t[s+'_compound'],ex[s].compound)
        np.testing.assert_allclose(t['raw_'+s],ex[s].raw,atol=1e-6)
    tsets=[gen(t,dr, b,s) for s in ['train','valid']]
    keys=list(REUSE)+[k for k in library(b) if k not in REUSE]
    for i,k in enumerate(keys):
        w=library(b)[k]
        ys=[combo(w,a) for a in tsets] if w is not None else [t['reca_'+s] for s in ['train','valid']]
        for j,sd in enumerate(SEEDS):
            if (len(SEEDS)*i+j)%parts!=worker:continue
            f=dr/f'valid_{k}_{sd}.npz'
            if f.exists():continue
            preds=[];digests=[]
            for idx,branch in enumerate(BR):
                destination=saved(dr,prev,b,k,sd,branch)
                audit=destination.with_suffix('.json')
                if destination.exists() and audit.exists():
                    card=read_json(audit)
                    assert sha256(destination)==card['checkpoint_sha256']
                    assert card['targets_sha256']==target_info['sha256']
                    state=torch.load(destination,map_location='cpu',weights_only=False)
                else:
                    assert k not in REUSE
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    seed=stable_seed(exp,sd,f"{VERSION}|b{b}|{L.M2}|{branch}")
                    y=ys if idx==0 else [t['raw_'+a]-v for a,v in zip(['train','valid'],ys)]
                    state,mse,epoch=fit_student(L,tr,va,*y,seed,SETTINGS,torch.device('cuda'))
                    torch.save(state,destination.with_suffix('.part'))
                    os.replace(destination.with_suffix('.part'),destination)
                    card={'weights':w.tolist(),'seed':sd,'branch':branch,'initialization_seed':seed,'valid_mse':mse,'best_epoch':epoch,
                          'checkpoint_sha256':sha256(destination),'targets_sha256':target_info['sha256']}
                    write_json(audit,card)
                digests.append(card['checkpoint_sha256'])
                preds.append(infer(L,state,va))
            pred=preds[0]+preds[1]
            truth=t['raw_valid']
            dp=L.BASE.LEGACY.rowwise_corr(pred,truth)
            fp=L.BASE.LEGACY.rowwise_corr(pred+va.control,truth+va.control)
            rmse=np.sqrt(np.mean(np.square(pred.astype('float64')-truth),axis=1))
            assert np.all(np.isfinite(dp))
            np.savez(f,delta_pcc=dp,full_pcc=fp,rmse=rmse,checkpoint_digests=digests)
            print('valid',b,k,sd,np.mean(dp),flush=True)
def csvwrite(f,rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def select(root,out):
    result=Path(out)/'validation';result.mkdir(exist_ok=True)
    exp=experiment(root)
    evidence=[];summary=[];chosen={}; raw={}; files={};design=[]
    for b in [2,3,4]:
        dr=Path(out)/('budget'+str(b)); prev=exp.directory(b)
        candidates=library(b)
        sc={}
        for fld in read_json(prev/'TARGETS_READY.json')['teacher_folds']:
            design.append({'R':b,'fold':fld['fold'], **dict(zip(['IMR','Agg_IMR','EB'],fld['weights_imr_lso_eb']))})
        for k,w in candidates.items():
            scores=[]
            for sd in SEEDS:
                f=dr/f'valid_{k}_{sd}.npz'
                a=np.load(f)
                for i,branch in enumerate(BR):
                    d=saved(dr,prev,b,k,sd,branch)
                    assert sha256(d)==a['checkpoint_digests'][i]
                files[f.name+'_'+str(b)]=sha256(f)
                z={m:a[m] for m in ['delta_pcc','full_pcc','rmse']}
                evidence.append({'R':b,'key':k,'seed':sd,**{m:np.mean(v) for m,v in z.items()}})
                scores.append(z['delta_pcc'])
            sc[k]=np.array(scores)
        m={k:a.mean() for k,a in sc.items()};raw[b]=m
        order=sorted(sc,key=lambda k:(-m[k],k));top=order[0]
        chosen[b]=top
        each=np.stack([sc[k].mean(1) for k in order]).argmax(axis=0)
        data=np.stack([sc[k].mean(0) for k in order])
        n=data.shape[1]
        # Coupled resampling across all trained candidates. No training-set refit.
        rng=np.random.default_rng(1202600+b)
        counts=np.zeros(len(order),int)
        for _ in range(100):
            batch=rng.multinomial(n,np.ones(n)/n,100)
            wins=(batch@data.T).argmax(1)
            counts+=np.bincount(wins,minlength=len(order))
        for i,k in enumerate(order):
            w=candidates[k]
            row={'R':b,'key':k,'rank':i+1,'n_valid':n,'IMR':'' if w is None else w[0],'Agg_IMR':'' if w is None else w[1],
              'EB':'' if w is None else w[2],'validation_delta_pcc':m[k],'versus_profile':m[k]-m['profile'],'seeds_first':int(np.sum(each==i)),
              'resample_freq':counts[i]/10000}
            summary.append(row)
        print(b,order[:4],m[top],m[order[1]],m['g400'],m['profile'],counts[0]/10000)
    shared=[]
    for (i,j,h),key in grid(3).items():
        k2=grid(2)[(i+j,0,h)]
        shared.append(dict(key=key,mean_valid=(raw[2][k2]+raw[3][key]+raw[4][key])/3))
    shared=sorted(shared,key=lambda x:-x['mean_valid'])
    csvwrite(result/'ranked_weights.csv',summary)
    csvwrite(result/'seed_scores.csv',evidence)
    csvwrite(result/'across_budgets.csv',shared)
    csvwrite(result/'repeat_weights.csv',design)
    write_json(result/'selected.json',dict(validation_only=True,selected=chosen,shared=shared[0],plan=sha256(Path(__file__).with_name('plan_prediction.md')),
           results=sha256(result/'ranked_weights.csv'),valid_files=files))
    print('frozen',chosen,shared[:2])
if __name__=='__main__':
    if sys.argv[1]=='train':train(sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))
    if sys.argv[1]=='select':select(sys.argv[2],sys.argv[3])

