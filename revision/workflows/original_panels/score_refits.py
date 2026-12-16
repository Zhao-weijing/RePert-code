"""Score frozen historical refits. Keep record-level drift separate from verified replay."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fit_original import sha


SEEDS=(3407,42,2025)
METRICS=["r","RMSE","z","E"]
KEYS="panel setting metric arm comparator n statistic point lo hi".split()
REPLAY_TOL=5e-5


def frame(compound,x,y,null,clip):
    x,y=x.astype(float),y.astype(float)
    a,b=x-x.mean(1,keepdims=True),y-y.mean(1,keepdims=True)
    r=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    z=np.arctanh(np.clip(r,-clip,clip))
    df=pd.DataFrame(dict(compound=np.asarray(compound),r=r,RMSE=np.sqrt(((x-y)**2).mean(1)),z=z,E=z-np.asarray(null)))
    assert np.isfinite(df[METRICS].values).all()
    return df


def identity(actual,historical):
    errors=np.abs(np.asarray(actual)-np.asarray(historical))
    assert np.isfinite(errors).all() and len(errors)
    return {"max_abs_error":float(errors.max()),"mean_abs_error":float(errors.mean()),
            "fraction_within_tolerance":float(np.mean(errors<REPLAY_TOL))}


def load_frozen(run):
    receipt=json.loads((run/"freeze.json").read_text())
    assert sha(run/"model.pt")==receipt["model_sha256"] and sha(run/"predictions.npz")==receipt["prediction_sha256"]
    with np.load(run/"predictions.npz",allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def original_indices(frozen,names,held,labels):
    assert np.array_equal(frozen["compound"],names) and np.array_equal(frozen["held"],held)
    index=pd.Index(names)
    assert index.is_unique and labels.is_unique
    idx=index.get_indexer(labels)
    assert (idx>=0).all()
    return idx


@lru_cache(maxsize=1)
def bbbc_reference(archive):
    base=archive/"MVC_BBBC047/PlateMedian_v1_training"
    sys.path.insert(0,str(base/"repro_effect_information_budget_20260829"))
    import repro_effect_information_budget as I
    sys.path.insert(0,str(archive/"MVCPert_5_27/experiments/bbbc047_cfra_direct_decomposition_20260909"))
    import run_direct_decomposition as D
    rows=I.C.BASE.read_rows(base/"crossmodal_cm0/test_cp_plate_rows.npz","test")
    test=I.pairs(rows,"test",1)
    donors=D.foreign_profiles(I.C,rows,test.evidence,test.supports,D.PAIR_SEED)
    raw_e=D.decompose(test.evidence.support,test.evidence,donors)
    return test,D,donors,raw_e


def bbbc(archive,root,seed,k,frozen):
    test,D,donors,raw_e=bbbc_reference(archive)
    p=test.evidence
    path=next((root/"individual").rglob(f"bbbc047_information_budget_20260829/seed{seed}/budget1_per_molecule_scores.csv"))
    old=pd.read_csv(path)
    oldraw=old[old.method=="1R_mean"].set_index("canonical_smiles").sort_index()
    oldimr=old[old.method=="1R_teacher"].set_index("canonical_smiles").sort_index()
    assert len(oldimr)==4023 and oldraw.index.equals(oldimr.index)
    idx=original_indices(frozen,p.smiles,p.held_rows,oldimr.index)
    supports=[list(test.supports[i]) for i in idx]
    assert supports==[json.loads(v) for v in oldimr.support_rows]
    raw=frame(oldimr.index,p.support[idx],p.target[idx],oldraw.null_z,.999)
    imr=frame(oldimr.index,frozen["prediction"][idx],p.target[idx],oldimr.null_z,.999)
    model_e=D.decompose(frozen["prediction"],p,donors)
    assert set(raw_e)==set(model_e)==set(oldimr.index)
    imr["E_2c"]=[model_e[c]["E"] for c in imr.compound]
    raw["E_2c"]=[raw_e[c]["E"] for c in raw.compound]
    return [raw.assign(arm="Raw"),imr.assign(arm="IMR")],identity(imr.r,np.tanh(oldimr.model_z)),identity(raw.r,np.tanh(oldraw.model_z))


def fusion(archive,root,seed,k,frozen):
    sys.path.insert(0,str(root/"cross_modal/direct_fusion"))
    import direct_fusion as F
    base=archive/"MVC_BBBC047/PlateMedian_v1_training/crossmodal_cm0"
    p=F.T.build_pairs(F.T.load_split_rows(base,"test"),"test",1)
    path=root/f"published/figure_3/inputs/cross_modal/direct_fusion/formal/seed_{seed}/per_molecule_scores.csv"
    old=pd.read_csv(path)
    ref=old[old.method=="direct_fusion"].set_index("canonical_compound").sort_index()
    idx=original_indices(frozen,p.compound,p.held_rows,ref.index)
    assert len(idx)==3691 and np.array_equal(p.held_rows[idx],ref.held_row)
    assert np.allclose(frozen["dose"][idx].astype(float),ref.dose.astype(float))
    check=frame(ref.index,p.support[idx],p.target[idx],ref.null_z,.999)
    direct=frame(ref.index,frozen["prediction"][idx],p.target[idx],ref.null_z,.999)
    other=pd.read_csv(root/"fig3a_reverse_frozen/fig3a_reverse_per_compound.csv")
    other=other[(other.seed==seed)&other.method.isin(["frozen_P0","correct_CP"])]
    for _,sub in other.groupby("method"):
        assert sub.compound.is_unique and set(sub.compound)==set(ref.index)
        assert np.allclose(sub.set_index("compound").loc[ref.index,"dose"],ref.dose)
    other=other.rename(columns=dict(method="arm",raw_pcc="r",model_z="z",model_excess_z="E"))
    return [direct.assign(arm="direct_fusion"),other[["compound","arm",*METRICS]]],identity(direct.r,ref.raw_pcc),identity(check.r,np.tanh(ref.replicate_z))


def lincs(archive,root,seed,k,frozen):
    import run_cp_repeat_benchmark as L
    rows=L.load_rows(root.parent/"original_cohort_refit/cp_plate_rows.npz")
    pairs=L.make_pairs(rows,k,"all")
    test=L.subset_pairs(pairs,set(rows.compound[rows.split=="test"]))
    assert np.array_equal(frozen["compound"],test.compound) and np.array_equal(frozen["held"],test.held_index) and np.array_equal(frozen["dose"],test.dose)
    path=next((root/"individual").rglob(f"{k}r_all/seed{seed}/per_pair_scores.csv"))
    old=pd.read_csv(path)
    ix=old.pair_index.to_numpy()
    assert old.pair_index.is_unique and old.compound.nunique()==(127,120,120)[k-1]
    assert np.array_equal(test.compound[ix],old.compound) and np.array_equal(test.held_plate[ix],old.held_plate)
    assert np.array_equal(test.held_well[ix],old.held_well) and np.allclose(test.dose[ix].astype(float),old.dose)
    raw=frame(old.compound,test.support[ix],test.target[ix],old.null_z,.999999)
    imr=frame(old.compound,frozen["prediction"][ix],test.target[ix],old.null_z,.999999)
    return [raw.assign(arm="Raw"),imr.assign(arm="IMR")],identity(imr.r,old.teacher_pcc),identity(raw.r,old.support_mean_pcc)


def summarize(data,panel,setting,contrasts):
    rows=[]
    for a,b in contrasts:
        left=data.xs(a,level="arm").sort_index()
        values=left if b=="absolute" else left-data.xs(b,level="arm").reindex(left.index)
        n=len(values)
        x=values[METRICS].to_numpy()
        assert np.isfinite(x).all()
        rng=np.random.default_rng(20261203)
        boot=np.vstack([x[rng.integers(n,size=(100,n),dtype=np.int32)].mean(1) for _ in range(100)])
        means=x.mean(0)
        low,high=np.quantile(boot,[.025,.975],axis=0)
        rows.extend([[panel,setting,m,a,b,n,"mean",means[j],low[j],high[j]] for j,m in enumerate(METRICS)])
    return rows


def main(rr,archive):
    root=rr/"original_figures"
    out=rr/"original_cohort_refit"
    audit=[]; all_rows=[]; verified=[]; details=[]
    for task,k in [("bbbc",1),("fusion",1),("lincs",1),("lincs",2),("lincs",3)]:
        found=[]
        for seed in SEEDS:
            path=out/f"fits/{task}_{k}r_seed{seed}"
            frozen=load_frozen(path)
            parts,d,r={"bbbc":bbbc,"fusion":fusion,"lincs":lincs}[task](archive,root,seed,k,frozen)
            assert r["max_abs_error"]<REPLAY_TOL, (task,k,seed,r)
            ok=d["max_abs_error"]<REPLAY_TOL
            audit.append(dict(task=task,budget=k,seed=seed,model=d,raw=r,matched=ok))
            print(task,k,seed,d,flush=True)
            fields=METRICS+["E_2c"] if task=="bbbc" else METRICS
            comp=pd.concat(parts).groupby(["arm","compound"])[fields].mean().reset_index().assign(seed=seed)
            assert comp.groupby("arm").compound.nunique().nunique()==1
            found.append(comp)
        joined=pd.concat(found)
        group=joined.groupby(["arm","compound"])
        assert (group.seed.nunique()==3).all()
        data=group[METRICS].mean()
        details.append(joined.assign(task=task,budget=k))
        panels=["2b","2c"] if task=="bbbc" else ["3b"] if task=="fusion" else ["2b"]
        setting="CP to GE; same held GE" if task=="fusion" else f"{'BBBC047' if task=='bbbc' else 'cpg0004'} CP {k}R"
        pairs=[("Raw","absolute"),("IMR","absolute"),("IMR","Raw")] if task!="fusion" else [
            ("frozen_P0","absolute"),("correct_CP","absolute"),("direct_fusion","absolute"),("correct_CP","frozen_P0"),
            ("correct_CP","direct_fusion"),("direct_fusion","frozen_P0")]
        bundle_matched=all(v["matched"] for v in audit if v["task"]==task and v["budget"]==k)
        for panel in panels:
            native=data
            if panel=="2c":
                native=data.assign(E=group.E_2c.mean())
                archived=pd.read_csv(next((root/"individual").rglob("DIRECT_CFRA_COMPONENT_PER_COMPOUND.csv"))).query("budget==1").set_index("compound")
                for arm in ("Raw","IMR"):
                    values=native.xs(arm,level="arm").E
                    assert (values-archived.loc[values.index,arm+"_E"]).abs().max()<REPLAY_TOL
            table=summarize(native,panel,setting,pairs)
            all_rows.extend([row+["matched" if bundle_matched else "refit differs from archive"] for row in table])
            if bundle_matched:
                verified.extend(row for row in table if row[2]=="RMSE" and ("IMR" in row[3:5] or "direct_fusion" in row[3:5]))
    pd.concat(details).to_csv(out/"refit_per_compound.csv.gz",index=False)
    pd.DataFrame(all_rows,columns=KEYS+["archive_identity"]).to_csv(out/"refit_metrics.csv",index=False)
    pd.DataFrame(verified,columns=KEYS).to_csv(out/"matched_rmse.csv",index=False)
    (out/"identity_checks.json").write_text(json.dumps(dict(tolerance=REPLAY_TOL,checks=audit),indent=2))


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
