"""Re-score the submitted physical support/reference bundles, never refitting models."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

root=Path(sys.argv[1])
z=np.load(root/"CFRA_PER_PHYSICAL_VIEW.npz",allow_pickle=False)
mapping=pd.read_csv(root/"FEATURE_MAPPING.csv")
active=mapping[mapping.biological_endpoint=="Eligible"]
modules={k:g.feature_index.to_numpy() for k,g in active.groupby("biological_module") if len(g)>=8 and isinstance(k,str)}
assert len(active)==241 and len(modules)==7
frames=[]
for seed in (3407,42,2025):
    prefix=f"seed{seed}_"
    keys=lambda k:z[prefix+k]
    cond=keys("compound").astype(str); dose=keys("dose").astype(str); rotation=keys("rotation")
    refs=keys("reference_rows").astype(str); support=keys("support_row")
    assert len(cond)==3486 and len(np.unique(cond))==291
    assert all(str(s) not in r.split("|") and len(set(r.split("|")))==4 for s,r in zip(support,refs))
    roles=pd.DataFrame(dict(compound=cond,dose=dose,rotation=rotation,seed=seed))
    y=torch.as_tensor(keys("reference").astype(float),device="cuda")
    def standard(t):
        t=t-t.mean(1,keepdim=True); return t / torch.linalg.vector_norm(t,dim=1,keepdim=True).clamp_min(1e-15)
    for method,field in (("Raw","raw"),("ReCA","cfra")):
        x=torch.as_tensor(keys(field).astype(float),device="cuda")
        for group,indices in {"full_242":np.arange(242),"bio_241":active.feature_index.to_numpy(),**modules}.items():
            g=x[:,indices]; t=y[:,indices]; yn=standard(t); xn=standard(g)
            r=(xn*yn).sum(1); zz=torch.atanh(r.clamp(-.999999,.999999))
            rmse=torch.sqrt(torch.mean((g-t)**2,1)); e=torch.full_like(r,torch.nan)
            # Additional specificity endpoint: all incorrect compounds in the same dose and rotation.
            for _,ids in roles.groupby(["dose","rotation"],sort=False).indices.items():
                assert len(np.unique(cond[ids]))==len(ids) and len(ids)>1
                rr=xn[ids]@yn[ids].T; fz=torch.atanh(rr.clamp(-.999999,.999999))
                e[ids]=zz[ids]-(fz.sum(1)-fz.diag())/(len(ids)-1)
            d=roles.copy(); d["method"]=method;d["feature_group"]=group
            d[["r","RMSE","z","E"]]=torch.stack([r,rmse,zz,e],1).cpu().numpy()
            frames.append(d)
df=pd.concat(frames,ignore_index=True)
macro=(df[df.feature_group.isin(modules)].groupby(["compound","dose","rotation","seed","method"])[["r","RMSE","z","E"]].mean().reset_index())
macro["feature_group"]="seven_module_macro"
df=pd.concat([df,macro],ignore_index=True)
by=df.groupby(["compound","method","feature_group"])[["r","RMSE","z","E"]].mean().reset_index()
by.to_csv(root/"fig4_per_compound.csv",index=False)
hist=pd.read_csv(root/"figure4_cfra_per_compound.csv")
for g in modules:
    here=by[by.feature_group==g].pivot(index="compound",columns="method",values="z")
    old=hist[hist.endpoint==("A_module_fisher_z_"+g)].set_index("compound").reindex(here.index)
    assert len(old)==291 and np.max(np.abs(old[["raw","cfra"]].to_numpy()-here[["Raw","ReCA"]].to_numpy()))<1e-5,g
six=set(hist[hist.endpoint=="C_macro_trajectory_spearman"].compound)
assert len(six)==289
out=[]
for cohort,ids in [("Fig4ab",set(cond)),("Fig4c_six_doses",six)]:
    subset=by[by.compound.isin(ids)]
    for g,gr in subset.groupby("feature_group"):
        for metric in ("r","RMSE","z","E"):
            t=gr.pivot(index="compound",columns="method",values=metric).sort_index()
            a=t.Raw.to_numpy(); b=t.ReCA.to_numpy()
            rng=np.random.default_rng(20261203); draw=rng.integers(0,len(t),(10000,len(t)))
            for method,v in (("Raw",a),("ReCA",b),("ReCA - Raw",b-a)):
                lo,hi=np.quantile(v[draw].mean(1),[.025,.975])
                out.append([cohort,g,metric,method,len(t),v.mean(),lo,hi])
pd.DataFrame(out,columns=["cohort","feature_group","metric","method","n","point","lo","hi"]).to_csv(root/"fig4_metrics.csv",index=False)
print("validated seven original feature groups and both original cohorts",len(out))
