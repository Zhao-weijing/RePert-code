from pathlib import Path
import pandas as pd, numpy as np, zipfile, shutil
import sys
dest=Path(__file__).resolve().parent/'input'
src=Path(sys.argv[1])/'F5'
f=pd.read_csv(src.parent/'F2_3/fig23_per_compound.csv.gz')
f=f[f.panel.isin(['2b','3b'])]
g=pd.read_csv(src/'TEST_PER_COMPOUND.csv.gz',keep_default_na=False,na_values={'E':['','nan']})
g=g[g.method.isin(['Raw','EB+Residual','IMR+Residual'])]
cols=['full_target_pcc','delta_pcc','rmse','E']
g.groupby(['budget','method','seed'])[cols].mean().to_csv(dest/'seeds.csv')
h=g.groupby(['budget','method','compound_id'])[cols].mean()
ref=pd.read_csv(src/'TEST_METHOD_SUMMARY.csv')
contr=pd.read_csv(src/'TEST_PAIRED_CONTRASTS.csv')
for x in ref.itertuples():
 if x.method not in set(g.method):continue
 a=h.loc[x.budget,x.method][x.metric]
 assert abs(a.mean()-x.mean)<1e-8 and a.count()==x.n_compounds
ref.query("method=='EB+Residual'").to_csv(dest/'eb_abs.csv',index=False)
contr.query("method=='EB+Residual' and baseline=='Raw'").to_csv(dest/'eb_gain.csv',index=False)
rows=[]
def box(panel,label,method,metric,v):
 a=v.dropna()
 rows.append([panel,label,method,metric,len(a),a.mean(),*a.quantile([.05,.25,.5,.75,.95]).tolist()])
for key,t in f.groupby('setting'):
 x=t.pivot(index='compound',columns='arm',values='z')
 if 'IMR' in x:box('a',key,'IMR','z',x.IMR-x.Raw)
 else:
  for label,hi,lo in [('Joint','direct_fusion','frozen_P0'),('Update','correct_CP','frozen_P0'),('Update vs joint','correct_CP','direct_fusion')]:box('b',label,hi,'z',x[hi]-x[lo])
for b in (2,3,4):
 for k in cols:
  a=h.loc[b][k].unstack('method')
  for m in ['Raw','EB+Residual','IMR+Residual']:
   box('c',str(b)+'R',m,k,a[m])
   if m!='Raw':box('d',str(b)+'R',m,k,(a[m]-a.Raw)*(-1 if k=='rmse' else 1))
pd.DataFrame(rows,columns=['panel','group','method','metric','n','mean','p05','q1','median','q3','p95']).to_csv(dest/'distributions.csv',index=False)
b=pd.read_csv(src.parent/'F4/morphology_compounds.csv')
b[b.endpoint.str.endswith('_z')].groupby('endpoint')[['Raw','EB','ReCA']].mean().to_csv(dest/'morphology.csv')
