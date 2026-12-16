"""Check saved summaries, or combine the three per-budget replay directories."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def data(name):
    dest=root/(name+'.csv')
    if not dest.exists():
        pieces=[pd.read_csv(root/f'out{k}'/dest.name) for k in [2,3,4]]
        pd.concat(pieces).to_csv(dest,index=False)
    return pd.read_csv(dest)
d,s,e,c=map(data,('results','seeds','epochs','check'))
assert len(c)==135 and c.n.sum()==524070 and c.iloc[:,-2:].abs().max().max()<1e-5
assert len(e)==270 and e.checkpoint_sha256.nunique()==270
ids=['budget','scope','method','comparison','metric','queries','groups']
assert not d.duplicated(ids).any() and not s.duplicated(ids+['seed']).any()
assert len(s)==len(d)*5
assert (s.groupby(ids).seed.nunique()==5).all()
np.testing.assert_allclose(d.set_index(ids).estimate.sort_index(),s.groupby(ids).estimate.mean(),atol=1e-12)
v=s.pivot(index=ids[:4]+['seed'],columns='metric',values='estimate').dropna()
assert len(v)==3*4*3*5*3
np.testing.assert_allclose(v.alignment-v.energy,v.mse_drop,atol=1e-12)
assert (d.low.isna()==(d.groups<30)).all()
assert (d.high.isna()==(d.groups<30)).all()
epochs=e.pivot(index=['budget','method','seed'],columns='branch',values='best_epoch')+1
pairs=epochs[['cfra_base','raw_minus_cfra']].dropna()
print('Earlier / tied / later', (pairs.raw_minus_cfra-pairs.cfra_base).apply(np.sign).value_counts().to_dict())
print('Median epochs, one-based',pairs.median().to_dict())
for scope in ['all','S12','overlap']:
    for endpoint in ['delta_pcc_gain','rmse_drop','mse_drop']:
        a=d[(d.scope==scope)&(d.comparison=='mean')&(d.metric==endpoint)]
        assert len(a)==12
        print(scope,endpoint,'positive estimates / positive lower bounds',int((a.estimate>0).sum()),int((a.low>0).sum()))
print('Prediction records',c.n.sum(),'Largest absolute metric error',c.iloc[:,-2:].abs().max().max())
