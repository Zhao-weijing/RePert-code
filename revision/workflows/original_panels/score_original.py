"""Compound-paired rescoring of published cohorts and identified frozen arrays."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

root=Path(sys.argv[1])
bundle=root/"published"
individual=root/"individual"
historical=root/"historical"
summary=[]; pair_rows=[]
metrics=("r","RMSE","z","E")


def pcc(x,y):
    a=x.astype(float)-x.mean(1,dtype=float,keepdims=True); b=y.astype(float)-y.mean(1,dtype=float,keepdims=True)
    return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))


def zscore(r):
    return np.arctanh(np.clip(r,-.999999,.999999))


def report(panel,setting,table,contrasts,kind="mean"):
    # Averaging by compound, then resampling the same compound in both arms.
    scores=[k for k in (*metrics,"excess_r","mAP_at_33","overlap","direction","trajectory") if k in table]
    by=table.groupby(["compound","arm"])[scores].mean()
    keep=by.reset_index();keep.insert(0,"setting",setting);keep.insert(0,"panel",panel);pair_rows.append(keep)
    for metric in scores:
        pivot=by[metric].unstack().sort_index()
        specifications=[(m,None) for m in sorted(pivot.columns)]+contrasts
        for m,b in specifications:
            if m not in pivot or (b and b not in pivot):continue
            val=(pivot[m] if b is None else pivot[m]-pivot[b]).dropna().to_numpy()
            if not len(val):continue
            rng=np.random.default_rng(20261203); reduce=np.mean if kind=="mean" else np.median
            draws=[]
            for start in range(0,10000,100):
                sample=rng.integers(len(val),size=(100,len(val)),dtype=np.int32)
                draws.extend(reduce(val[sample],axis=1))
            lo,hi=np.quantile(draws,[.025,.975])
            summary.append([panel,setting,metric,m,b or "absolute",len(val),kind,reduce(val),lo,hi])


def load_scores():
    q=pd.read_csv(bundle/"figure_2/figure2_panelA_compounds.csv")
    q=q[q.modality=="CP"].copy()
    records=[]
    for prefix,arm in [("one_to_one","1 vs 1"),("two_to_two","2 vs 2")]:
        records.append(pd.DataFrame(dict(compound=q.canonical_smiles,arm=arm,r=q[prefix+"_same_pcc"],excess_r=q[prefix+"_same_minus_null"])))
    report("2a","Original disjoint quartet; reference size changes",pd.concat(records),[("2 vs 2","1 vs 1")],"median")
    source=next(individual.rglob("original/bbbc047_information_budget_20260829"))
    for k in (1,2,3):
        pieces=[]
        for seed in (3407,42,2025):
            df=pd.read_csv(source/f"seed{seed}/budget{k}_per_molecule_scores.csv")
            arms={f"{k}R_mean":"Raw",f"{k}R_teacher":"IMR"}
            df=df[df.method.isin(arms)].copy()
            assert (df.used_holdout_plates==1).all()
            df["r"]=np.tanh(df.model_z)  # one held row; published per-seed Fisher transform
            df=df.rename(columns={"canonical_smiles":"compound","model_z":"z","model_excess_z":"E"})
            df["arm"]=df.method.map(arms)
            pieces.append(df)
        report("2b",f"BBBC047 CP {k}R",pd.concat(pieces),[("IMR","Raw")])
        pieces=[]
        cp=next(individual.rglob("02_cp_repeat_benchmark/results"))
        for seed in (3407,42,2025):
            df=pd.read_csv(cp/f"{k}r_all/seed{seed}/per_pair_scores.csv")
            for arm,col in [("Raw","support_mean_pcc"),("IMR","teacher_pcc")]:
                part=pd.DataFrame(dict(compound=df.compound,arm=arm,r=df[col],z=zscore(df[col])))
                part["E"]=part.z.to_numpy()-df.null_z.to_numpy()
                pieces.append(part)
        report("2b",f"cpg0004 CP {k}R",pd.concat(pieces),[("IMR","Raw")])
    for k in (1,2):
        pieces=[]
        for seed in (3407,42,2025):
            d=historical/f"seed_{seed}"
            arr=np.load(d/f"budget{k}_predictions.npz",allow_pickle=False)
            orig=pd.read_csv(d/f"budget{k}_per_molecule_scores.csv")
            ids=arr["compound"].astype(str); y=arr["target"].astype(float)
            assert len(set(ids))==len(ids)
            for arm,key in [("Raw","support_mean"),("IMR","teacher")]:
                candidates=[v for v in orig.method.unique() if (("mean" in str(v).lower()) if arm=="Raw" else ("teacher" in str(v).lower()))]
                assert len(candidates)==1,(arm,orig.method.unique())
                st=orig[orig.method==candidates[0]].set_index("canonical_compound")
                ids_ok=np.array([i for i,n in enumerate(ids) if n in st.index]); names=ids[ids_ok]; st=st.reindex(names)
                x=arr[key][ids_ok].astype(float); rr=pcc(x,y[ids_ok])
                assert np.max(np.abs(rr-st.raw_pcc))<2e-5
                pieces.append(pd.DataFrame(dict(compound=names,arm=arm,r=rr,
                    RMSE=np.sqrt(np.mean((x-y[ids_ok])**2,axis=1)),z=st.model_z.to_numpy(),E=st.model_excess_z.to_numpy())))
        report("2b",f"BBBC047 GE {k}R",pd.concat(pieces),[("IMR","Raw")])
    components=pd.read_csv(next(individual.rglob("DIRECT_CFRA_COMPONENT_PER_COMPOUND.csv")))
    for k,ds in components.groupby("budget"):
        pieces=[]
        for name,arm in [("Raw","Raw"),("IMR","IMR"),("LSO","Aggregated-target IMR"),("IMCEB","EB")]:
            pieces.append(pd.DataFrame(dict(compound=ds.compound,arm=arm,z=ds[name+"_z_same"],E=ds[name+"_E"])))
        report("2c",f"BBBC047 CP {k}R",pd.concat(pieces),[(a,"Raw") for a in ("IMR","Aggregated-target IMR","EB")])
    native=pd.read_csv(next(individual.rglob("NATIVE_TEST_PER_CONDITION_METRICS.csv")))
    arch=pd.read_csv(next(individual.rglob("TEST_PER_CONDITION_METRICS.csv")))
    data=pd.concat([native,arch[arch.method=="MLP-control"]])
    for k,ds in data.groupby("budget"):
        frames=ds.rename(columns=dict(compound_id="compound",method="arm",pcc="r",z_same="z"))
        method=sorted(frames.arm.unique())
        report("2d",f"BBBC047 CP {k}R",frames,[(a,b) for i,a in enumerate(method) for b in method[:i]])
    retrieval=pd.read_csv(next(individual.rglob("TEST_RETRIEVAL_PER_CONDITION.csv")))
    for k,ds in retrieval.groupby("budget"):
        fr=ds.rename(columns=dict(compound_id="compound"));fr["arm"]=fr.arm.replace({"CFRA":"ReCA","RawMean":"Raw"})
        report("2e",f"BBBC047 CP {k}R retrieval",fr,[("ReCA","Raw"),("cpDistiller-C","Raw"),("ReCA","cpDistiller-C")])

    p=bundle/"figure_3"; cross=[];joint=[];seq=[]
    pooled=pd.read_csv(p/"figure3_paired_ge_scores.csv")
    for seed in (3407,42,2025):
        orig=pd.read_csv(p/f"conditioned_residual/seed_{seed}/per_molecule_scores.csv")
        temp=orig.rename(columns=dict(canonical_compound="compound",method="arm",raw_pcc="r",model_z="z",model_excess_z="E"))
        cross.append(temp)
        joint.append(temp[temp.arm.isin(["frozen_P0","correct_CP"])].copy())
        ds=pd.read_csv(p/f"inputs/cross_modal/direct_fusion/formal/seed_{seed}/per_molecule_scores.csv")
        ds=ds[ds.method=="direct_fusion"].rename(columns=dict(canonical_compound="compound",method="arm",raw_pcc="r",model_z="z",model_excess_z="E"))
        # Independently validate the join and the published paired scores against the figure authoring inputs.
        check=pooled[pooled.seed==seed].set_index("canonical_compound").sort_index()
        for col,t in [("fusion",ds),("update",temp[temp.arm=="correct_CP"]),("p0",temp[temp.arm=="frozen_P0"])]:
            vals=t.set_index("compound").reindex(check.index).E
            assert len(vals)==3691 and np.nanmax(np.abs(vals-check[col]))<2e-6 and not vals.isna().any(),col
        joint.append(ds)
        ds=pd.read_csv(p/f"inputs/cross_modal/sequential_evidence/formal/seed{seed}/per_molecule_scores.csv")
        seq.append(ds.rename(columns=dict(canonical_smiles="compound",method="arm",held_delta_pcc="r",model_z="z",model_excess_z="E")))
    report("3a","CP to GE; conditioned update",pd.concat(cross),[("correct_CP",b) for b in ("frozen_P0","shuffled_CP","matched_foreign_CP")])
    report("3b","CP to GE; same held GE",pd.concat(joint),[("direct_fusion","frozen_P0"),("correct_CP","frozen_P0"),("correct_CP","direct_fusion")])
    report("3c","Sequential additions; same held CP",pd.concat(seq),[("P1_GE","P1"),("P2_GE","P2"),("P2","P1"),("P2_GE","P1_GE")])


if __name__=="__main__":
    load_scores()
    out=pd.DataFrame(summary,columns="panel setting metric arm comparator n statistic point lo hi".split())
    out.to_csv(root/"fig23_metrics.csv",index=False)
    pd.concat(pair_rows,ignore_index=True).to_csv(root/"fig23_per_compound.csv.gz",index=False,compression="gzip")
    print(out.groupby("panel").size().to_string())
