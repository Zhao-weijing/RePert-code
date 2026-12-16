"""Add arm-level amplitude metrics only after a record-level historical replay check."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def r(x,y):
    x=x.astype(float);y=y.astype(float)
    x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
    return np.einsum("ij,ij->i",x,y)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))


def score(x,y):
    rr=r(x,y)
    return rr,np.arctanh(np.clip(rr,-.999999,.999999)),np.sqrt(np.mean((x.astype(float)-y)**2,axis=1))


def run(source,published,output):
    hist=source/"historical"; ind=source/"individual"
    direct=pd.read_csv(next(ind.rglob("DIRECT_CFRA_COMPONENT_PER_COMPOUND.csv")))
    rows=[]; checks=[]
    for k in (1,2,3):
        pieces=[]
        for seed in (3407,42,2025):
            archive=np.load(hist/f"bbbc_lso_formal_b{k}_seed{seed}/test_predictions.npz",allow_pickle=False)
            names=archive["smiles"].astype(str)
            old=pd.read_csv(next(ind.rglob(f"bbbc047_information_budget_20260829/seed{seed}/budget{k}_per_molecule_scores.csv")))
            old=old[old.method==f"{k}R_mean"].set_index("canonical_smiles")
            for arm,field in [("Raw","support"),("Aggregated-target IMR","aggregate_target_teacher")]:
                rr,z,err=score(archive[field],archive["target"])
                frame=pd.DataFrame(dict(compound=names,arm=arm,r=rr,z=z,RMSE=err)).set_index("compound").loc[old.index]
                if arm=="Raw":
                    deviation=float(np.max(np.abs(frame.z-old.model_z)));assert deviation<1e-6
                    checks.append([f"2b BBBC047 {k}R",arm,seed,len(old),deviation])
                frame.index.name="compound";pieces.append(frame.reset_index())
            cpg=np.load(hist/f"cpg_formal_b{k}_seed{seed}/test_predictions.npz",allow_pickle=False)
            table=pd.read_csv(next(ind.rglob(f"{k}r_all/seed{seed}/per_pair_scores.csv"))).set_index("pair_index")
            rr,zz,err=score(cpg["support"],cpg["target"])
            ci=pd.DataFrame(dict(pair_index=cpg["pair_index"],compound=cpg["compound"].astype(str),r=rr,RMSE=err)).set_index("pair_index").loc[table.index]
            assert (ci.compound==table.compound).all()
            deviation=float(np.max(np.abs(ci.r-table.support_mean_pcc)));assert deviation<1e-6
            checks.append([f"2b cpg0004 {k}R","Raw",seed,len(ci),deviation])
            rows.append(ci.reset_index()[["compound","RMSE"]].assign(panel="2b",setting=f"cpg0004 CP {k}R",arm="Raw"))
        mean=pd.concat(pieces).groupby(["compound","arm"])[["r","z","RMSE"]].mean().reset_index()
        dd=direct[direct.budget==k].set_index("compound")
        for arm,name in [("Raw","Raw"),("Aggregated-target IMR","LSO")]:
            b=mean[mean.arm==arm].set_index("compound").reindex(dd.index)
            err=float(np.abs(b.z-dd[name+"_z_same"]).max())
            assert np.isfinite(b.to_numpy()[:,1:].astype(float)).all() and err<1e-5
            checks.append([f"2c BBBC047 {k}R",arm,"mean",len(b),err])
            b=b.reset_index();rows.append(b[["compound","arm","r","RMSE"]].assign(panel="2c",setting=f"BBBC047 CP {k}R"))
            if arm=="Raw":rows.append(b[["compound","arm","RMSE"]].assign(panel="2b",setting=f"BBBC047 CP {k}R"))
    for seed in (3407,42,2025):
        a=np.load(hist/f"seed_{seed}/budget1_predictions.npz",allow_pickle=False)
        rr,zz,err=score(a["teacher"],a["target"])
        arr=pd.DataFrame(dict(compound=a["compound"].astype(str),dose=a["dose"],held=a["held_rows"],r=rr,RMSE=err)).set_index("compound")
        f=published/"figure_3"
        direct=pd.read_csv(f/f"inputs/cross_modal/direct_fusion/formal/seed_{seed}/per_molecule_scores.csv")
        ref=direct[direct.method=="GE_teacher"].set_index("canonical_compound")
        native=pd.read_csv(f/f"conditioned_residual/seed_{seed}/per_molecule_scores.csv")
        native=native[native.method=="frozen_P0"].set_index("canonical_compound")
        arr=arr.loc[native.index]
        assert np.array_equal(arr.held,ref.loc[native.index].held_row) and np.allclose(arr.dose.astype(float),native.dose.astype(float))
        err=float(np.max(np.abs(arr.r-native.raw_pcc)))
        assert err<1e-6 and len(arr)==3691, (seed,err)
        checks.append(["3ab CP to GE","frozen_P0",seed,len(arr),err]);arr.index.name="compound"
        for panel,setting in [("3a","CP to GE; conditioned update"),("3b","CP to GE; same held GE")]:
            rows.append(arr.reset_index()[["compound","RMSE"]].assign(panel=panel,setting=setting,arm="frozen_P0"))
    raw=pd.concat(rows,ignore_index=True)
    by=raw.groupby(["panel","setting","arm","compound"])[["r","RMSE"]].mean().reset_index()
    by.to_csv(output/"recovered_per_compound.csv.gz",index=False)
    records=[]
    for (panel,setting),ds in by.groupby(["panel","setting"]):
        for metric in ("r","RMSE"):
            wide=ds.pivot(index="compound",columns="arm",values=metric)
            arms=list(wide.columns);pairs=[(t,None) for t in arms]
            if "Aggregated-target IMR" in arms:pairs.append(("Aggregated-target IMR","Raw"))
            for arm,b in pairs:
                v=(wide[arm] if b is None else wide[arm]-wide[b]).dropna().to_numpy()
                if not len(v):continue
                rng=np.random.default_rng(20261203);vals=[]
                for j in range(100):vals.extend(v[rng.integers(len(v),size=(100,len(v)),dtype=np.int32)].mean(1))
                lo,hi=np.quantile(vals,[.025,.975]);records.append([panel,setting,metric,arm,b or "absolute",len(v),"mean",v.mean(),lo,hi])
    pd.DataFrame(records,columns="panel setting metric arm comparator n statistic point lo hi".split()).to_csv(output/"recovered_metrics.csv",index=False)
    pd.DataFrame(checks,columns="comparison arm seed n max_abs_error".split()).to_csv(output/"historical_checks.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("published",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();run(args.source,args.published,args.output)
