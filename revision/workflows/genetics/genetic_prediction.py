"""Target-OOF prediction with frozen gene annotations and globally held destination R2."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LINES = ("K562", "HEK293FT")
ARMS = ("TrainMean", "Raw", "EB", "IMR", "RePert_genetic")
LIBRARY_SHA = "4be7e1b5ed62ab3a8a4837743fa8c9520fc572c5d28dcad8478ed136189908b9"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_folds(names, k, salt):
    def order(value):
        h = 0
        for byte in f"20260909|{salt}|{value}".encode():
            h = (h * 131 + byte) % 2147483629
        return h, value
    lookup = {n: i % k for i, n in enumerate(sorted(names, key=order))}
    return np.array([lookup[n] for n in names])


def prepare(folder):
    names = np.array((folder / "LOCKED32.txt").read_text().splitlines())
    assert len(set(names)) == 32
    lib = folder / "gobp_2023.gmt"
    assert sha(lib) == LIBRARY_SHA
    terms = []
    for line in lib.read_text().splitlines():
        items = line.rstrip().split("\t")
        genes = set(items[2:])
        terms.append([int(n in genes) for n in names])
    x = np.array(terms, dtype=float).T
    nterms = x.sum(axis=1).astype(int)
    x = x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
    fold = group_folds(names, 5, "outer")
    pd.DataFrame({"target":names,"outer_fold":fold+1,"GO_terms":nterms}).to_csv(folder/"folds.csv", index=False)
    np.save(folder/"target_kernel.npy", x @ x.T, allow_pickle=False)
    protocol = dict(targets=names.tolist(), annotation="Enrichr GO_Biological_Process_2023",
        annotation_sha256=LIBRARY_SHA, split="historical 5 target folds; held gene excluded in both cell lines",
        deployment="target identity to fixed binary GO membership; no treated inputs at prediction",
        main="within destination: R1 training labels; all destination R2 sealed; donor line R1 to R2 on training genes only",
        outer="same five target partitions for both lines, independent fits in each direction",
        teacher="historical genetic standardized dual ridge IMR alpha 10; featurewise EB; source-only nested calibration",
        label_oof="four subfolds exclude each supervised gene from donor fitting and weight calibration",
        selection="max mean E over four source-only inner folds, ties to lower IMR; lambda 0 to 1 in 0.05 increments",
        predictor="common centered target-kernel ridge, regularizer 1, no tuning; Raw-training-mean control",
        metric="query mean Pearson, feature RMSE, Fisher-z, E relative to other held genes in same fold and line",
        sensitivity="exclude the perturbed transcript coordinate; observed destination R1/R2 is a scoring-only repeat benchmark",
        uncertainty="10000 paired bootstrap draws of 32 gene targets, shared across arms, folds and both lines; conditional on fitted folds")
    protocol["folds_sha256"] = sha(folder/"folds.csv")
    protocol["kernel_sha256"] = sha(folder/"target_kernel.npy")
    protocol["script_sha256"] = sha(Path(__file__))
    (folder/"protocol.json").write_text(json.dumps(protocol, indent=2))


class Acquisition:
    def __init__(self, folder, line, rep, genes):
        local = (folder/f"{line}_genes.txt").read_text().splitlines()
        by_name = {n:i for i,n in enumerate(local)}
        self.index = np.array([by_name[n] for n in genes])
        self.count = np.memmap(folder/f"{line}_{rep}_counts.f64", dtype="<f8", mode="r", shape=(33,len(local)))

    def get(self, which):
        def norm(v):
            totals = v.sum(axis=1,keepdims=True)
            assert (totals>0).all()
            return np.log1p(1e4*v/totals)
        x = norm(self.count[np.ix_(which,self.index)]) - norm(self.count[np.ix_([32],self.index)])
        return torch.tensor(x, device="cuda", dtype=torch.float64)


def centered(x):
    y=x-x.mean(dim=-1,keepdim=True)
    return y / torch.linalg.vector_norm(y,dim=-1,keepdim=True).clamp_min(1e-24)


def estimates(x,y,query):
    mu=x.mean(0); scale=x.std(0,unbiased=False).clamp_min(1e-6)
    z=(x-mu)/scale
    gram=z@z.T; coef=torch.linalg.solve(gram+10*torch.eye(len(x),device=x.device,dtype=x.dtype),y-y.mean(0))
    imr=(((query-mu)/scale)@z.T)@coef+y.mean(0)
    # Standardizing the output features cancels algebraically in the dual prediction.
    between=((x+y)/2).var(0,unbiased=False); within=((x-y)**2).mean(0)/4
    eb=query*(between/(between+within+1e-8))
    return eb,imr


def calibrate(x,y,names,salt):
    groups=group_folds(names,4,salt); scores=[]
    weights=torch.arange(21,device=x.device,dtype=x.dtype)/20
    for group in range(4):
        keep=groups!=group; hold=~keep
        eb,imr=estimates(x[keep],y[keep],x[hold])
        pred=eb[None]+weights[:,None,None]*(imr-eb)[None]
        z=torch.atanh((centered(pred)@centered(y[hold]).T).clamp(-.999999,.999999))
        same=z.diagonal(dim1=1,dim2=2)
        scores.append((same-(z.sum(2)-same)/(hold.sum()-1)).mean(1))
    return int(torch.stack(scores).mean(0).argmax())/20


def genes_in_common(folder):
    sets=[set((folder/f"{line}_genes.txt").read_text().splitlines()) for line in LINES]
    genes=sorted(set.intersection(*sets))
    assert len(genes)==36601, len(genes)
    return genes


def fit(folder):
    lock=json.loads((folder/"protocol.json").read_text())
    assert sha(folder/"folds.csv")==lock["folds_sha256"] and sha(folder/"target_kernel.npy")==lock["kernel_sha256"]
    assert sha(Path(__file__))==lock["script_sha256"]
    folds=pd.read_csv(folder/"folds.csv"); names=folds.target.to_numpy()
    kg=np.load(folder/"target_kernel.npy"); genes=genes_in_common(folder); records=[]
    for dest, donor in (LINES,LINES[::-1]):
        d=Acquisition(folder,dest,"R1",genes)
        s1=Acquisition(folder,donor,"R1",genes); s2=Acquisition(folder,donor,"R2",genes)
        out=np.full((len(ARMS),len(names),len(genes)),np.nan,dtype=np.float32)
        for f in range(1,6):
            tr=np.flatnonzero(folds.outer_fold.to_numpy()!=f); te=np.flatnonzero(folds.outer_fold.to_numpy()==f)
            assert not set(tr)&set(te)
            raw=d.get(tr); a=s1.get(tr); b=s2.get(tr)
            labels={arm:torch.empty_like(raw) for arm in ARMS[2:]}
            part=group_folds(names[tr],4,f"pseudo|{f}")
            for i in range(4):
                p=part==i; other=~p
                w=calibrate(a[other],b[other],names[tr][other],f"cal|{f}|{i}|{donor}")
                eb,imr=estimates(a[other],b[other],raw[p])
                labels["EB"][p]=eb; labels["IMR"][p]=imr; labels["RePert_genetic"][p]=eb+w*(imr-eb)
                records.append(dict(destination=dest,donor=donor,outer_fold=f,pseudo_fold=i+1,w_imr=w,
                    w_eb=1-w,donor_fit="|".join(names[tr][other]),label_recipients="|".join(names[tr][p]),
                    held="|".join(names[te])))
            kernel=kg[np.ix_(tr,tr)]; cross=kg[np.ix_(te,tr)]
            kc=kernel-kernel.mean(0)-kernel.mean(1,keepdims=True)+kernel.mean()
            kq=cross-kernel.mean(0)-cross.mean(1,keepdims=True)+kernel.mean()
            H=torch.as_tensor(np.linalg.solve(kc+np.eye(len(tr)),kq.T).T,device="cuda")
            labels["Raw"]=raw
            out[0,te]=raw.mean(0).cpu().numpy()
            for j,arm in enumerate(ARMS[1:],1):
                yy=labels[arm]
                out[j,te]=(yy.mean(0)+H@(yy-yy.mean(0))).cpu().numpy()
        assert np.isfinite(out).all()
        np.save(folder/f"{dest}_frozen.npy",out,allow_pickle=False)
    pd.DataFrame(records).to_csv(folder/"teacher_weights_and_roles.csv",index=False)
    (folder/"freeze.json").write_text(json.dumps({f:sha(folder/f) for f in [
        "protocol.json","folds.csv","teacher_weights_and_roles.csv",*[f"{l}_frozen.npy" for l in LINES]]},indent=2))


def score(folder):
    hashes=json.loads((folder/"freeze.json").read_text())
    assert all(sha(folder/f)==h for f,h in hashes.items())
    fold=pd.read_csv(folder/"folds.csv"); names=fold.target.to_numpy()
    genes=genes_in_common(folder); idx={k:i for i,k in enumerate(genes)}; records=[]
    for line in LINES:
        ref=Acquisition(folder,line,"R2",genes).get(np.arange(32)).cpu().numpy()
        rep=Acquisition(folder,line,"R1",genes).get(np.arange(32)).cpu().numpy()
        pred=np.load(folder/f"{line}_frozen.npy")
        for j,arm in enumerate((*ARMS,"Observed_R1")):
            for h,name in enumerate(names):
                valid=(fold.outer_fold==fold.outer_fold[h]).to_numpy()
                same_pos=list(np.flatnonzero(valid)).index(h)
                for scope in ("all_genes","omit_target_transcript"):
                    coordinate=np.ones(len(genes),bool)
                    if scope=="omit_target_transcript" and name in idx: coordinate[idx[name]]=False
                    query=(pred[j,h] if arm!="Observed_R1" else rep[h])[coordinate].astype(float)
                    y=ref[valid][:,coordinate]; qc=query-query.mean()
                    yc=y-y.mean(1,keepdims=True)
                    corr=(yc@qc)/(np.linalg.norm(yc,axis=1)*np.linalg.norm(qc))
                    assert np.isfinite(corr).all()
                    z=np.arctanh(np.clip(corr,-.999999,.999999))
                    records.append((name,line,arm,scope,int(fold.outer_fold[h]),len(z)-1,int(coordinate.sum()),
                        corr[same_pos],np.sqrt(np.mean((query-y[same_pos])**2)),z[same_pos],z[same_pos]-np.delete(z,same_pos).mean()))
    df=pd.DataFrame(records,columns="target cell arm scope fold n_foreign n_features r RMSE z E".split())
    df.to_csv(folder/"per_target.csv",index=False)
    rng=np.random.default_rng(20261203); draw=rng.integers(0,32,(10000,32)); rows=[]
    for scope,sd in df.groupby("scope"):
        for line in (*LINES,"pooled"):
            sub=sd if line=="pooled" else sd[sd.cell==line]
            for met in ("r","RMSE","z","E"):
                wide=sub.pivot_table(index="target",columns="arm",values=met).reindex(names)
                for arm in (*ARMS,"Observed_R1"):
                    for base in ["absolute"]+([] if arm=="Observed_R1" else [b for b in ("Raw","TrainMean","EB") if b!=arm]):
                        v=(wide[arm] if base=="absolute" else wide[arm]-wide[base]).to_numpy()
                        lo,hi=np.quantile(v[draw].mean(1),[.025,.975])
                        rows.append((scope,line,met,arm,base,len(v),v.mean(),lo,hi))
    pd.DataFrame(rows,columns="scope cell metric arm comparator n point lo hi".split()).to_csv(folder/"summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("prepare","fit","score"));p.add_argument("folder",type=Path)
    args=p.parse_args(); {"prepare":prepare,"fit":fit,"score":score}[args.stage](args.folder)
