"""Regenerate only aggregated-target IMR. Verify by reconstructing the original profile-calibrated targets."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from run_fig5 import Experiment, SETTINGS, VERSION, flatten, stable_seed, read_json, sha256
from training import fit_teacher, predict_teacher

def experiment(root):
    root=Path(root).resolve()
    return Experiment(root/'frozen',root/'results_symmetric_20261126',root/'code/fig5_attribution_symmetric_20261126/support')
def init(root,b,out,which):
    exp=experiment(root)
    dr=exp.directory(b)
    path=dr/'ATTRIBUTION_TARGETS.npz'
    rec=read_json(dr/'TARGETS_READY.json')
    assert sha256(path)==rec['sha256'] and not rec['test_profiles_used']
    e=exp.examples(('train','valid'),b)
    tr,va=e['train'],e['valid']
    L=exp.legacy
    ass=L.BASE.LEGACY.fold_assignment(tr.compound.tolist())
    folds=np.array([ass[str(v)] for v in tr.compound])
    a=L.BASE.LEGACY.fold_assignment(va.compound.tolist())
    valfold=np.array([a[str(v)] for v in va.compound])
    out=Path(out)/f'budget{b}'
    out.mkdir(exist_ok=True,parents=True)
    t=np.load(path,allow_pickle=False)
    for fold in [*range(L.FOLDS),'validation']:
        if which!='all' and int(which)!=int((5 if fold=='validation' else fold)%2):continue
        is_v=fold=='validation'
        suffix='valid' if is_v else 'train'
        dest=out/f'agg_{fold}.npz'
        ledger=next(a for a in rec['teacher_folds'] if a['fold']==fold)
        idx=np.arange(len(va.compound)) if is_v else np.flatnonzero(folds==fold)
        if dest.exists():
            p=np.load(dest)
            assert np.array_equal(p['index'],idx)
            agg=p['agg']
        elif b==2:agg=t[f'imr_reproduced_{suffix}'][idx]
        else:
            views=tr.views if is_v else tr.views[folds!=fold]
            x=flatten(views)
            y=flatten((views.sum(1,keepdims=True)-views)/np.float32(b-1))
            seed=stable_seed(exp,3407,f"{VERSION}|teacher|b{b}|"+('validation' if is_v else f'fold{fold}'))
            model,mu,sd,loss,epoch=fit_teacher(L.BASE.LEGACY.EFFECT,x,y,flatten(va.views),flatten(np.roll(va.views,-1,axis=1)),seed,SETTINGS,torch.device('cuda'))
            print(b,fold,epoch,ledger['lso_epoch'],loss,ledger['lso_valid_mse'],flush=True)
            assert epoch==ledger['lso_epoch'] and abs(loss-ledger['lso_valid_mse'])<1.e-5
            pred=predict_teacher(model,mu,sd,flatten(e[suffix].views[idx]),SETTINGS.batch_size,torch.device('cuda'))
            agg=pred.reshape(len(idx),b,-1).mean(axis=1).astype(np.float32)
        w=np.array(ledger['crossfit_weights_on_valid'])[valfold] if is_v else np.tile(ledger['weights_imr_lso_eb'],(len(idx),1))
        comp=t[f'imr_reproduced_{suffix}'][idx]*w[:,0:1]+agg*w[:,1:2]+t[f'eb_{suffix}'][idx]*w[:,2:3]
        err=np.sqrt(np.mean((comp-t[f'reca_{suffix}'][idx])**2))
        print('replay',b,fold,err,flush=True)
        assert err<1e-5
        if not dest.exists():np.savez(dest,index=idx,agg=agg,w=w,error=err)
if __name__=='__main__':init(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])

