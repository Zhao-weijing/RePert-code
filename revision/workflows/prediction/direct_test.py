"""Score only the locked validation choices and reference arms in both previously defined cohorts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch
from pred_calibration import experiment, SEEDS, REUSE, BR, saved, infer, read_json, sha256
from direct_calibration import BR as DBR, saved as dsaved
from strict_fig5 import matching, score, pool, keys, METRICS

def main(root,b,out):
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    out=Path(out); dr=out/f'budget{b}';val=out/'validation'
    selection=read_json(val/'selected.json')
    assert selection['validation_only'] and sha256(val/'ranked_weights.csv')==selection['results']
    assert sha256(Path(__file__).with_name('plan_prediction.md'))==selection['plan']
    key=selection['selected'][str(b)]
    direct=out/'direct_validation'
    sel=read_json(direct/'selected.json')
    assert sel['validation_only'] and sha256(direct/'ranked_weights.csv')==sel['results']
    assert sha256(Path(__file__).with_name('plan_direct.md'))==sel['plan']
    independent=sel['selected'][str(b)]
    exp=experiment(root);prev=exp.directory(b)
    model_keys={'Raw':'raw','Task+Residual':'res_'+key,'Fixed direct':key,'Tuned direct':independent}
    for token in set(model_keys.values())-{'raw'}:
        res=token.startswith('res_')
        k=token.removeprefix('res_')
        for sd in SEEDS:
            f=dr/(('' if res else 'direct_')+f'valid_{k}_{sd}.npz')
            assert sha256(f)==(selection if res else sel)['valid_files'][f.name+'_'+str(b)]
            for idx,branch in enumerate(BR if res else DBR):
                assert sha256((saved if res else dsaved)(dr,prev,b,k,sd,branch))==np.load(f)['checkpoint_digests'][idx]
    docs=exp.features(('train','valid','test'))
    ex=exp.examples(('test',),b)['test'];ts=exp.legacy.split(docs['test'],ex,ex.raw)
    cl,old,alt,perm,phys=matching(exp,b,ex,ts)
    ov,nv=(np.asarray([bool(x) for x in jobs]) for jobs in (old,alt))
    known=set();dk=set()
    with np.load(prev/'ATTRIBUTION_TARGETS.npz',allow_pickle=False) as t:
        for role in ('train','valid'):
            data=docs[role];chosen=set(t[f'{role}_compound'].tolist())
            for j,name in enumerate(data.smiles):
                if name in chosen:
                    known.add(data.fingerprint[j].tobytes());dk.add(keys(name)[1])
    use=(perm!=np.arange(len(ex.compound))) & ~np.isin(cl,list(dk)) & np.array([v.tobytes() not in known for v in ts.fingerprint])
    left={};right={};cache={};by_id=[]
    for m,k in model_keys.items():
        if k not in cache:
            orig=[];restrict=[]
            for sd in SEEDS:
                predictions=[]
                res=k.startswith('res_')
                for branch in (BR if res else DBR):
                    p=(prev/'checkpoints'/'Raw'/str(sd)/(branch+'.pt')) if k=='raw' else (saved if res else dsaved)(dr,prev,b,k.removeprefix("res_"),sd,branch)
                    assert sha256(p)==read_json(p.with_suffix('.json'))['checkpoint_sha256']
                    state=torch.load(p,map_location='cpu',weights_only=False)
                    predictions.append(infer(exp.legacy,state,ts))
                pred=sum(predictions)/(1 if res else 2)
                orig.append(score(pred,ex.raw,ts.control,old,ov))
                restrict.append(score(pred,ex.raw,ts.control,alt,nv))
            cache[k]=(np.mean(orig,axis=0),np.mean(restrict,axis=0))
        left[m],right[m]=cache[k]
        for label,vals,keep,ids in [('all',left,np.ones(len(use),bool),np.asarray(ex.compound)),('restricted',right,use,cl)]:
            a=pd.DataFrame(vals[m][keep],columns=METRICS)
            a['key']=ids[keep]
            a=a.groupby('key').mean().reset_index()
            a['method']=m;a['weight_key']=k;a['scope']=label;a['R']=b
            by_id.append(a)
    contrasts=[('Task+Residual','Raw'),('Task+Residual','Fixed direct'),('Task+Residual','Tuned direct'),('Tuned direct','Raw')]
    t=pool(left,np.ones(len(use),bool),np.asarray(ex.compound),contrasts,b,'all')
    t+=pool(right,use,cl,contrasts,b,'restricted')
    results=pd.DataFrame(t)
    check=pd.read_csv(val/f'heldout_{b}R.csv').fillna({'baseline':''})
    for m in ['Raw','Task+Residual']:
        u=results[(results.method==m)&(results.baseline=='')].estimate
        v=check[(check.method==m)&(check.baseline=='')].estimate
        np.testing.assert_allclose(u.values,v.values,rtol=0,atol=2e-9)
    results.to_csv(direct/f'heldout_{b}R.csv',index=False)
    pd.concat(by_id).to_csv(direct/f'per_unit_{b}R.csv',index=False)
    print(b,key,independent,'success',use.sum(),len(set(cl[use])))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])

