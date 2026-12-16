"""Historical fits with shared physical plates and compound-disjoint supervision."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def disjoint(groups):
    names = list(groups)
    assert all(not (set(groups[a]) & set(groups[b])) for i,a in enumerate(names) for b in names[:i])
    return {s:len(set(compounds)) for s,compounds in groups.items()}


def bbbc(a, out):
    base=a.archive/"MVC_BBBC047/PlateMedian_v1_training"
    sys.path.insert(0,str(base/"repro_effect_information_budget_20260829"))
    import repro_effect_information_budget as I
    lock=json.loads((a.archive/"MVCPert_5_27/source/baseline/artifacts/split_locks/BBBC047_smiles_split_seed3407_official_v1.json").read_text())
    ns=SimpleNamespace(**vars(a),teacher_folds=5,teacher_epochs=80)
    identities={s:lock[s+"_smiles"] for s in ("train","valid","test")}
    counts=disjoint(identities)
    def get(split):
        rows=I.C.BASE.read_rows(base/"crossmodal_cm0"/f"{split}_cp_plate_rows.npz",split)
        assert set(rows.groups)==set(identities[split])
        return I.pairs(rows,split,1).evidence
    train=get("train")
    # The original OOF routine uses only the official training SMILES from its virtual input.
    _,states,meta=I.B.fit_oof_teachers(train,SimpleNamespace(smiles=identities["train"]),ns,a.device)
    ckpt=dict(teacher_states=[dict(state_dict=s.model.state_dict(),mean=s.mean,scale=s.scale) for s in states])
    torch.save(ckpt,out/"model.pt")
    ckhash=sha(out/"model.pt")
    test=get("test")
    pred=I.B.teacher_ensemble(states,test,a.batch_size,a.device)
    return dict(prediction=pred,compound=np.array(test.smiles),held=test.held_rows), dict(
        hyperparameters=meta,model_sha256=ckhash,counts=counts,source_sha256=sha(Path(I.__file__)),
        teacher_source_sha256=sha(Path(I.B.__file__)),base_source_sha256=sha(Path(I.C.BASE.__file__)))


def fusion(a,out):
    base=a.archive/"MVC_BBBC047/PlateMedian_v1_training/crossmodal_cm0"
    sys.path.insert(0,str(a.root/"original_figures/cross_modal/direct_fusion"))
    import direct_fusion as F
    agg=F.C.load_aggregates(base/"molecule_aggregates.npz")
    def get(split):
        rows=F.T.load_split_rows(base,split)
        pairs=F.T.build_pairs(rows,split,1)
        cp=F.C.aggregate_map(agg,split)
        x=np.concatenate([pairs.support,np.stack([cp[k] for k in pairs.compound])],axis=1).astype(np.float32)
        return pairs,x
    train,x=get("train")
    valid,v=get("valid")
    ids={s:agg[s]["smiles"] for s in ("train","valid","test")}
    counts=disjoint(ids)
    assert set(train.compound)<=set(ids["train"]) and set(valid.compound)<=set(ids["valid"])
    model,xm,xs,ym,ys,epoch,loss=F.fit_model(x,train.target,v,valid.target,a.seed,a,a.device)
    torch.save(dict(state=model.state_dict(),x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys),out/"model.pt")
    ckhash=sha(out/"model.pt")
    test,xt=get("test")
    assert set(test.compound)<=set(ids["test"])
    pred=F.predict(model,xt,xm,xs,ym,ys,a.batch_size,a.device)
    return dict(prediction=pred,compound=np.array(test.compound),held=test.held_rows,dose=np.array(test.dose)),dict(
        model_sha256=ckhash,counts=counts,best_epoch=epoch,best_validation_mse=loss,source_sha256=sha(Path(F.__file__)))


def lincs(a,out):
    import run_cp_repeat_benchmark as L
    path=Path(__file__).parent/"cp_plate_rows.npz"
    assert sha(path)=="f9d9d046b7b1fd2569f212d5b3d320968b3fa1dd86cf5c903af15cca771d3a58"
    rows=L.load_rows(path)
    groups={s:set(rows.compound[rows.split==s]) for s in ("train","valid","test")}
    counts=disjoint(groups)
    pairs=L.make_pairs(rows,a.budget,"all")
    train=L.subset_pairs(pairs,groups["train"])
    valid=L.subset_pairs(pairs,groups["valid"])
    model,stats,meta=L.fit_teacher(train,valid,a,a.device)
    torch.save(dict(state=model.state_dict(),stats=stats),out/"model.pt")
    ckhash=sha(out/"model.pt")
    test=L.subset_pairs(pairs,groups["test"])
    pred=L.predict(model,test,stats,a.device)
    return dict(prediction=pred,compound=test.compound,held=test.held_index,dose=test.dose),dict(
        model_sha256=ckhash,counts=counts,source_sha256=sha(Path(L.__file__)),**meta)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["bbbc","fusion","lincs"])
    p.add_argument("seed",type=int,choices=(3407,42,2025))
    p.add_argument("budget",type=int,choices=(1,2,3))
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    assert a.arm=="lincs" or a.budget==1
    a.device=torch.device("cuda")
    a.epochs=80
    a.hidden_dim=128
    a.latent_dim=32
    a.batch_size=256
    a.learning_rate=3e-4
    a.weight_decay=1e-5
    a.smoke=False
    out=a.root/f"original_cohort_refit/fits/{a.arm}_{a.budget}r_seed{a.seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"freeze.json").exists():
        record=json.loads((out/"freeze.json").read_text())
        assert all(sha(out/f)==record[k] for f,k in [("predictions.npz","prediction_sha256"),("model.pt","model_sha256")])
        sys.exit(0)
    values,record={"bbbc":bbbc,"lincs":lincs,"fusion":fusion}[a.arm](a,out)
    assert np.isfinite(values["prediction"]).all()
    np.savez_compressed(out/"predictions.npz",**values)
    record.update(seed=a.seed,budget=a.budget,arm=a.arm,torch_version=torch.__version__,
                  cuda=torch.version.cuda,device=torch.cuda.get_device_name(),n=len(values["prediction"]),
                  prediction_sha256=sha(out/"predictions.npz"))
    (out/"freeze.tmp").write_text(json.dumps(record,indent=2))
    os.replace(out/"freeze.tmp",out/"freeze.json")
    print("Frozen",out.name,record["prediction_sha256"],flush=True)
