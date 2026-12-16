from pathlib import Path
import numpy as np, pandas as pd
import hashlib, json, tarfile
u=Path('validation_replay')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
files=[]
for name,prefix in [('validation',''),('direct_validation','direct_')]:
    src=Path(name)
    selection=json.loads((src/'selected.json').read_text())
    assert selection['validation_only'] and digest(src/'ranked_weights.csv')==selection['results']
    rankings=pd.read_csv(src/'ranked_weights.csv')
    source=pd.read_csv(src/'seed_scores.csv')
    for r,df in rankings.groupby('R'):
        data={}
        for k in sorted(df.key):
            for seed in (3407,42,2025,1337,7331):
                f=Path(f'budget{r}')/f'{prefix}valid_{k}_{seed}.npz'
                assert digest(f)==selection['valid_files'][f.name+'_'+str(r)]
                v=np.load(f,allow_pickle=False)['delta_pcc']
                check=source.loc[(source.R==r)&(source.key==k)&(source.seed==seed),'delta_pcc'].item()
                assert abs(v.mean()-check)<1e-11
                data[k+'__'+str(seed)]=v
        x=pd.DataFrame(data)
        assert len(x)==df.n_valid.iloc[0] and np.isfinite(x).all().all()
        x.index.name='validation_row'
        target=Path(name)/f'validation_units_{r}R.csv'
        (u/target.parent).mkdir(exist_ok=True,parents=True)
        x.to_csv(u/target)
        print(target,x.shape,digest(u/target))
        files.append(target)
with tarfile.open('validation_replay.tgz','w:gz',compresslevel=4) as ar:
    for f in files:ar.add(u/f,arcname=str(f))

