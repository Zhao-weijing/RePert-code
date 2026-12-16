"""Run in a new directory with Figure 5 symmetric code, audit_splits and strict_fig5 on PYTHONPATH."""
import sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from strict_fig5 import RDLogger, keys, matching, Experiment, read_json, sha256, SEEDS, METHODS, SETTINGS
from training import inputs_on_device, model_output
RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
root=Path(sys.argv[1]).resolve()
b=int(sys.argv[2])
out=Path('out'+str(b))
out.mkdir(exist_ok=True)
res=root/'results_symmetric_20261126'
exp=Experiment(root/'frozen',res,root/'code/fig5_attribution_symmetric_20261126/support')
fit=exp.directory(b)
target=fit/'ATTRIBUTION_TARGETS.npz'
events=read_json(fit/'FIT_FROZEN.json')['branches']
assert len(events)==90 and {e['targets_sha256'] for e in events}=={sha256(target)}
for e in events:
    ck=fit/'checkpoints'/e['method']/str(e['seed'])/(e['branch']+'.pt')
    assert sha256(ck)==e['checkpoint_sha256']
pd.DataFrame(events).to_csv(out/'epochs.csv',index=False)
print(b,'hashes verified',flush=True)
docs=exp.features(('train','valid','test'))
ex=exp.examples(('test',),b)['test']
test=exp.legacy.split(docs['test'],ex,ex.raw)
cl,_,jobs,perm,plates=matching(exp,b,ex,test)
fp=[v.tobytes() for v in test.fingerprint]
ctrl=[v.tobytes() for v in test.control]
dev,seen,inputs=set(),set(),set()
with np.load(target,allow_pickle=False) as t:
    for role in ('train','valid'):
        d=docs[role]
        chosen=set(t[role+'_compound'].tolist())
        for i,name in enumerate(d.smiles):
            if name in chosen:
                k=d.fingerprint[i].tobytes()
                dev.add(k)
                seen.add(keys(name)[1])
                inputs.add((k,d.control[i].tobytes()))
n=len(fp)
overlap=np.array([pair in inputs for pair in zip(fp,ctrl)])
unseen=np.array([v not in dev and k not in seen for v,k in zip(fp,cl)])
strict=unseen & (perm!=np.arange(n))
assert len(set(cl[strict]))=={2:680,3:628,4:649}[b]
ii,jj=map(np.array,zip(*[(i,j) for i,x in enumerate(jobs) for j in x if fp[i]!=fp[j]]))
diff=np.array([ctrl[i]!=ctrl[j] for i,j in zip(ii,jj)])
print(b,'S12',strict.sum(),'overlap',overlap.sum(),'pairs',len(ii),'different controls',diff.sum(),flush=True)
print(b,'shapes',ex.raw.shape,test.control.shape,test.fingerprint.shape,flush=True)

# Fixed, outcome-independent donors. Most matched pairs have identical control inputs.
bydose=defaultdict(list)
for i,d in enumerate(ex.dose): bydose[d].append(i)
rng=np.random.default_rng(14700+b)
foreign=[]
for i,d in enumerate(ex.dose):
    js=[j for j in bydose[d] if plates[i]!=plates[j] and cl[i]!=cl[j] and ctrl[i]!=ctrl[j] and fp[i]!=fp[j]]
    if js: foreign.extend((i,j) for j in rng.choice(js,min(32,len(js)),replace=False))
swaps={'fingerprint':(ii,jj),'control_across':tuple(map(np.array,zip(*foreign)))}
if diff.any(): swaps['control_within']=(ii[diff],jj[diff])
device='cuda'
def tensor(x): return torch.as_tensor(x,device=device)
Y=tensor(ex.raw).double()
def unit(a):
    a=a-a.mean(1,keepdim=True)
    return a/a.norm(dim=1,keepdim=True).clamp_min(1e-15)
U=unit(Y)
def score(z,q=None):
    y,u=(Y,U) if q is None else (Y[q],U[q])
    mse=(z.double()-y).square().mean(1)
    return torch.stack([(unit(z.double())*u).sum(1),mse.sqrt(),mse],1)
def diag(x,xx,z,zz):
    v=z.double()-x.double()
    align=2*((Y-x.double())*v).mean(1)
    energy=v.square().mean(1)
    gain=(zz-xx)*zz.new_tensor([1,-1,-1])
    torch.testing.assert_close(gain[:,2],align-energy,atol=1e-10,rtol=1e-9)
    return torch.cat([gain,align[:,None],energy[:,None]],1)
def branch(m,s,br):
    path=fit/'checkpoints'/m/str(s)/(br+'.pt')
    st=torch.load(path,weights_only=False,map_location='cpu')
    net=exp.legacy.BASE.CAP.StudentWidth(*exp.legacy.DIMS).to(device).eval()
    net.load_state_dict(st['state_dict'])
    stats=st['stats']
    ctrlx,fpx=inputs_on_device(test,stats,device)
    mu=tensor(stats['target_mean'])
    sd=tensor(stats['target_scale'])
    def infer(a,c):return model_output(net,(a,c),4096)*sd+mu
    pred=model_output(net,(ctrlx,fpx),SETTINGS.batch_size)*sd+mu
    variants={}
    if br=='raw_minus_cfra':
        for key,(q,d) in swaps.items():
            q,d=tensor(q),tensor(d)
            variants[key]=infer(ctrlx[q],fpx[d]) if key=='fingerprint' else infer(ctrlx[d],fpx[q])
    return pred,mu,variants
assert sha256(res/'TEST_PER_COMPOUND.csv')=='b3b5477a7c92bb71b9bee03d2676db25c61e7966e23a6ba69d8428a8b685f207'
ref=pd.read_csv(res/'TEST_PER_COMPOUND.csv',keep_default_na=False,usecols=['budget','seed','compound_id','method','delta_pcc','rmse'])
ref=ref[ref.budget==b].set_index(['method','seed','compound_id']).sort_index()
checks=[]
bags=defaultdict(list)
def evaluate(m,s,pred):
    sc=score(pred)
    truth=ref.loc[(m,s),:].loc[list(ex.compound),['delta_pcc','rmse']].to_numpy(dtype=float)
    err=np.abs(sc[:,:2].cpu().numpy()-truth).max(0)
    checks.append([b,m,s,n,*err])
    assert np.max(err)<1e-5,(b,m,s,err)
    return sc
with torch.no_grad():
    for s in SEEDS:
        predictions={}
        for m in ('Raw','IMR','ReCA','EB','PCA'):
            p=(branch(m,s,'raw_a')[0]+branch(m,s,'raw_b')[0])/2
            predictions[m]=(p,evaluate(m,s,p))
        for m in ('IMR','ReCA','EB','PCA'):
            name=m+'+Residual'
            c=branch(name,s,'cfra_base')[0]
            r,mu,sw=branch(name,s,'raw_minus_cfra')
            p=c+r
            sc=evaluate(name,s,p)
            for comp,(base,orig) in {**{'mean':(c+mu,score(c+mu))},'raw':predictions['Raw'],'direct':predictions[m]}.items():
                bags[m,comp].append(diag(base,orig,p,sc).cpu().numpy())
            for key,v in sw.items():
                q=swaps[key][0]
                z=score(c[tensor(q)]+v,tensor(q))
                dif=((sc[tensor(q)]-z)*z.new_tensor([1,-1,-1])).cpu().numpy()
                means=np.zeros((n,3))
                np.add.at(means,q,dif)
                bags[m,key].append(means/np.maximum(np.bincount(q,minlength=n),1)[:,None])
        print(b,'replayed',s,flush=True)
pd.DataFrame(checks,columns=['budget','method','seed','n','max_abs_delta_pcc_error','max_abs_rmse_error']).to_csv(out/'check.csv',index=False)
rows=[]; seeds=[]
for which in ['primary',*swaps]:
    match=np.ones(n,dtype=bool) if which=='primary' else np.bincount(swaps[which][0],minlength=n)>0
    for scope,mask in [('all',np.ones(n,dtype=bool)),('S12',strict),('overlap',overlap)]:
        keep=match&mask
        if not keep.any(): continue
        groups=cl if scope=='S12' or which!='primary' else np.arange(n)
        _,ix=np.unique(groups[keep],return_inverse=True)
        count=np.bincount(ix)
        size=len(count)
        values=[]; meta=[]
        for (m,comp),bag in bags.items():
            if not ((which=='primary' and comp not in swaps) or which==comp):continue
            arr=np.asarray(bag)[:,keep,:]
            x=np.zeros((size,len(SEEDS),arr.shape[-1]))
            np.add.at(x,ix,arr.transpose(1,0,2))
            x/=count[:,None,None]
            for k,metric in enumerate(['delta_pcc_gain','rmse_drop','mse_drop','alignment','energy'][:arr.shape[-1]]):
                key=[b,scope,m,comp,metric,int(keep.sum()),size]
                meta.append(key)
                values.append(x[:,:,k].mean(1))
                seeds.extend([key+[s,v] for s,v in zip(SEEDS,x[:,:,k].mean(0))])
        if not values: continue
        a=tensor(np.stack(values,axis=1))
        gen=torch.Generator(device=device).manual_seed(9417+b)
        draws=[]
        if size>=30:
            for _ in range(4):
                inds=torch.randint(size,(2500,size),device=device,generator=gen)
                weights=torch.zeros(2500,size,dtype=torch.float64,device=device)
                weights.scatter_add_(1,inds,torch.ones_like(weights))
                draws.append(weights@a/size)
            intervals=np.quantile(torch.cat(draws).cpu().numpy(),[.025,.975],axis=0).T
        else:intervals=np.full((len(values),2),np.nan)
        rows.extend(k+[v,*ci] for k,v,ci in zip(meta,a.mean(0).cpu().numpy(),intervals))
hdr=['budget','scope','method','comparison','metric','queries','groups']
pd.DataFrame(seeds,columns=hdr+['seed','estimate']).to_csv(out/'seeds.csv',index=False)
pd.DataFrame(rows,columns=hdr+['estimate','low','high']).to_csv(out/'results.csv',index=False)
print('DONE',b,flush=True)
