"""Fixed CPA-Perturb-seq target and acquisition holdout using frozen GO-kernel settings."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import genetic_prediction as model


DESTINATION = 'HEK293FT'
DONOR = 'K562'


def roles(root):
    frame = pd.read_csv(root / 'folds.csv')
    test = np.flatnonzero(frame.outer_fold.isin([1, 2])); train = np.flatnonzero(~frame.outer_fold.isin([1, 2]))
    assert len(test) == 14 and len(train) == 18 and not set(test) & set(train)
    return frame, train, test


def lock(root, out):
    frame, train, test = roles(root)
    out.mkdir(exist_ok=True)
    record = dict(parent_protocol_sha256=model.sha(root/'protocol.json'), predictor_source_sha256=model.sha(Path(model.__file__)),
                  single_source_sha256=model.sha(Path(__file__)), folds_sha256=model.sha(root/'folds.csv'),
                  kernel_sha256=model.sha(root/'target_kernel.npy'), destination=DESTINATION, donor=DONOR,
                  source_acquisitions=['HEK293FT R1 training targets only', 'K562 R1 and R2 training targets only'],
                  test_reference='Entire HEK293FT R2 excluded from fitting all arms. One single run and one target split.',
                  rule='Alphabetically first destination. First two of the locked five target folds are held in both lines.',
                  reason='A single reference acquisition and the same held targets can be kept out of every fitted arm.',
                  timing='Additional fixed-holdout sensitivity specified after the five-fold results on this dataset.',
                  train=frame.target.iloc[train].tolist(), test=frame.target.iloc[test].tolist(),
                  constants='Unchanged donor cross-fitted ridge IMR, featurewise EB, E-calibrated mixture and GO kernel ridge, lambda 1.',
                  scoring='Four response metrics for five arms; E uses the other 13 held targets. Intervals use 10000 paired target draws, seed 20261203.')
    (out/'holdout_protocol.json').write_text(json.dumps(record,indent=2))


def train_and_freeze(root, out):
    record = json.loads((out/'holdout_protocol.json').read_text())
    assert (record['single_source_sha256'],record['predictor_source_sha256']) == (model.sha(Path(__file__)),model.sha(Path(model.__file__)))
    assert (record['folds_sha256'],record['kernel_sha256']) == (model.sha(root/'folds.csv'),model.sha(root/'target_kernel.npy'))
    frame, train, test = roles(root); names = frame.target.to_numpy()
    assert record['train'] == names[train].tolist() and record['test'] == names[test].tolist()
    genes = model.genes_in_common(root)
    acquisitions = [(DESTINATION,'R1'), (DONOR,'R1'), (DONOR,'R2')]
    raw, a, b = [model.Acquisition(root, line, replicate, genes).get(train) for line,replicate in acquisitions]
    groups = model.group_folds(names[train],4,'single|pseudo')
    labels = {name:torch.empty_like(raw) for name in model.ARMS[2:]}
    weights = []
    for i in range(4):
        p = groups == i; rest = ~p
        fit_names = names[train][rest]; recipients = names[train][p]
        assert not (set(names[test]) & (set(fit_names) | set(recipients))) and not set(fit_names) & set(recipients)
        w = model.calibrate(a[rest],b[rest],fit_names,f'single|cal|{i}|{DONOR}')
        eb, imr = model.estimates(a[rest],b[rest],raw[p]); labels['EB'][p] = eb; labels['IMR'][p] = imr
        labels['RePert_genetic'][p] = eb + w*(imr - eb)
        weights.append(dict(pseudo_fold=i+1,w_imr=w,w_eb=1-w,fit='|'.join(fit_names),recipients='|'.join(recipients)))
    full = np.load(root/'target_kernel.npy', allow_pickle=False)
    kernel = full[np.ix_(train,train)]; cross = full[np.ix_(test,train)]
    kc = kernel-kernel.mean(0)-kernel.mean(1,keepdims=True)+kernel.mean()
    kq = cross-kernel.mean(0)-cross.mean(1,keepdims=True)+kernel.mean()
    h = torch.as_tensor(np.linalg.solve(kc+np.eye(len(train)),kq.T).T, device='cuda')
    labels['Raw'] = raw
    predictions = [raw.mean(0).expand(len(test),-1)]
    for name in model.ARMS[1:]:
        yy = labels[name]; predictions.append(yy.mean(0) + h@(yy-yy.mean(0)))
    pred = torch.stack(predictions).cpu().numpy().astype('float32')
    assert pred.shape == (5,14,36601) and np.isfinite(pred).all()
    np.save(out/'frozen.npy',pred,allow_pickle=False)
    pd.DataFrame(weights).to_csv(out/'roles.csv',index=False)
    (out/'freeze.json').write_text(json.dumps({f:model.sha(out/f) for f in ('holdout_protocol.json','frozen.npy','roles.csv')},indent=2))


def score(root, out):
    receipt = json.loads((out/'freeze.json').read_text()); assert all(model.sha(out/f)==h for f,h in receipt.items())
    frame, _, test = roles(root); genes = model.genes_in_common(root)
    reference = model.Acquisition(root,DESTINATION,'R2',genes).get(test).cpu().numpy()
    predictions = np.load(out/'frozen.npy',allow_pickle=False); rows=[]
    for arm, prediction in zip(model.ARMS,predictions.astype(float)):
        for i, name in enumerate(frame.target.iloc[test]):
            for scope in ('all_genes','omit_target_transcript'):
                valid = np.ones(len(genes),bool)
                if scope=='omit_target_transcript' and name in genes: valid[genes.index(name)]=False
                y = reference[:,valid]; x=prediction[i,valid]; xc=x-x.mean(); yc=y-y.mean(1,keepdims=True)
                r=(yc@xc)/(np.linalg.norm(xc)*np.linalg.norm(yc,axis=1)); z=np.arctanh(r.clip(-.999999,.999999))
                rows.append([name,arm,scope,r[i],np.sqrt(np.mean((x-y[i])**2)),z[i],z[i]-np.delete(z,i).mean()])
    by=pd.DataFrame(rows,columns='target arm scope r RMSE z E'.split()); by.to_csv(out/'per_target.csv',index=False)
    rng=np.random.default_rng(20261203); draw=rng.integers(0,len(test),(10000,len(test))); result=[]
    for scope,g in by.groupby('scope'):
        for metric in ('r','RMSE','z','E'):
            wide=g.pivot(index='target',columns='arm',values=metric).reindex(frame.target.iloc[test].tolist())
            for arm in model.ARMS:
                for base in ['absolute',*[b for b in ('Raw','TrainMean','EB') if b!=arm]]:
                    v=(wide[arm] if base=='absolute' else wide[arm]-wide[base]).to_numpy()
                    assert np.isfinite(v).all()
                    lo,hi=np.quantile(v[draw].mean(1),[.025,.975]); result.append([scope,DESTINATION,metric,arm,base,len(v),v.mean(),lo,hi])
    pd.DataFrame(result,columns='scope cell metric arm comparator n point lo hi'.split()).to_csv(out/'summary.csv',index=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=['lock','fit','score']);cli.add_argument('root',type=Path)
    args=cli.parse_args(); {'lock':lock,'fit':train_and_freeze,'score':score}[args.stage](args.root,args.root/'fixed_holdout')
