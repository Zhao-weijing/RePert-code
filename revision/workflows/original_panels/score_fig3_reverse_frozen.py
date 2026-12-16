"""Restore original Figure 3a CP→GE predictions with the frozen mapper and beta."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import torch


MAPPERS = {
    3407: "083c2279db6559ed1d5f96409d2406cf55bfc1ac38a1aa9e17b4e05f203666c8",
    42: "af64c249ddd17477694df88cc57c326649bcb54326a68b89ca81fcbcc0ce13c9",
    2025: "41d61a54f8a6583f63f3be01c63c9c2b7f02836ee8f2d350dd84a5dc1e34ba7d",
}
BETA_RECORDS = {
    3407: ("b6a1bd45148fcdeb6f69b06e959f1081ef9d693e0a74e026b146bb0f3eb4deab", "FIT_COMPLETE.json"),
    42: ("f075abd60d294b75ec187d0dd9add6c6db3aad643ffef35d09f5d7219c6b31ab", "TEST_COMPLETE.json"),
    2025: ("dcea2ec57bbfb779f62d388b585e7d7f4fd8fcf7750d2b438ea554398f20fa29", "FIT_COMPLETE.json"),
}
PROFILES_SHA256 = "07dbe6af590edd57bf05326109c1e1b6b23d78d49605e2c24698e6b8727e00f2"
P0_SHA256 = {
    3407: "a25caa6327f560b60292602a75ef7f1a8415c753eb7184a60d908a4b6e2c4f79",
    42: "d963a7c62101da3f5de5e3dccfa6f1c2074ee4fde1b85b20d72ae3e9a35ea7b5",
    2025: "d3c0e36b7306f1c6f69aa783bae498e78bd020aa056335021d95fd1b97bb959a",
}


def verified_path(path, expected):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(data)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Unexpected historical input: {path}")
    return path


def verified(root, expected, name):
    return verified_path(root / f"{expected[:12]}_{name}", expected)


def archived_pairs(path, source):
    with np.load(path, allow_pickle=False) as payload:
        compounds = source.T.decode(payload["compound"]).tolist()
        doses = source.T.decode(payload["dose"]).tolist()
        if len(set(compounds)) != len(compounds):
            raise ValueError(f"Non-unique original chemicals: {path}")
        return source.T.BudgetPairs(
            support=payload["support_mean"],
            target=payload["target"],
            compound=compounds,
            dose=doses,
            held_rows=payload["held_rows"],
            support_rows=[],
            manifest=[{"canonical_compound": c, "dose": d} for c, d in zip(compounds, doses, strict=True)],
        )


def confirm_identical_reference(expected, current):
    for field in ("compound", "dose", "held_rows", "support", "target"):
        if not np.array_equal(getattr(expected, field), getattr(current, field)):
            raise ValueError(f"Frozen reference changed across seeds: {field}")


def check(pairs, reference, predictions, archived, source):
    compound_index = {name: i for i, name in enumerate(pairs.compound)}
    parts, audit = [], []
    for method, prediction in predictions.items():
        rows = source.C.records_for(prediction, pairs, reference, method)
        scores = pd.DataFrame(rows.values()).set_index("canonical_compound").sort_index()
        expected = archived[archived.method == method].set_index("canonical_compound").sort_index()
        if len(expected) != 3691 or not expected.index.equals(scores.index):
            raise ValueError(f"Original {method} cohort did not reproduce")
        if not np.array_equal(expected.dose.astype(float), scores.dose.astype(float)):
            raise ValueError(f"Original dose did not reproduce for {method}")
        fields = ["raw_pcc","model_z","null_z","model_excess_z","replicate_excess_z"]
        errors = (scores[fields] - expected[fields]).abs().max()
        if errors["raw_pcc"] > 5e-6 or errors["model_excess_z"] > 1e-5 or errors["null_z"] > 2e-9:
            raise ValueError(f"Historical {method} replay did not match: {errors.to_dict()}")
        scores["RMSE"] = np.sqrt(np.mean(np.square(np.stack([prediction[c] for c in scores.index]).astype(float)
                                       - pairs.target[[compound_index[c] for c in scores.index]].astype(float)), axis=1))
        scores.index.name = "compound"
        parts.append(scores.reset_index())
        audit.append(dict(arm=method,n=len(scores),maximum_error=errors.to_dict()))
    return parts, audit


def main(args):
    sys.path.insert(0, str(args.code / "control_conditioned_residual"))
    import run_p0_conditioned_cp_residual as source

    output, audits = [], []
    archived_test = args.archived_reference
    if archived_test:
        pairs = None
    else:
        if args.rows is None or args.split_lock is None:
            raise ValueError("--rows and --split-lock are required when rebuilding the reference")
        test = source.T.load_split_rows(args.rows, "test")
        source.assert_official_split(args, "test", test)
        pairs = source.T.build_pairs(test, "test", 1)
    device = source.T.choose_device("cpu" if args.baseline_only else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    if not args.baseline_only:
        profiles = args.aggregates
        if profiles is None:
            if args.rows is None:
                raise ValueError("--aggregates is required for full archived-reference replay")
            profiles = args.rows / "molecule_aggregates.npz"
        verified_path(profiles, PROFILES_SHA256)
        cp_test = source.load_cp_split(profiles, "test")
        cp_train = source.load_cp_split(profiles, "train")
        test_map = source.cp_map(cp_test)
    expected_root = args.published or args.root / "published/figure_3/conditioned_residual"
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        archive = pd.read_csv(expected_root / f"seed_{seed}/per_molecule_scores.csv")
        p0_path = verified_path(args.root / "historical" / f"seed_{seed}/budget1_predictions.npz", P0_SHA256[seed])
        if archived_test:
            original = archived_pairs(p0_path, source)
            if pairs is None:
                pairs = original
            else:
                confirm_identical_reference(pairs, original)
            ref = archive.loc[archive.method == "frozen_P0"].set_index("canonical_compound").to_dict("index")
        else:
            ref = source.T.strict_reference(test, pairs, 32, seed)
        p0 = source.p0_artifact(p0_path, pairs.compound)
        predictions = {"frozen_P0": dict(zip(pairs.compound,p0))}
        beta = None
        if not args.baseline_only:
            fit_sha, fit_name = BETA_RECORDS[seed]
            record = json.loads(verified(args.backup,fit_sha,fit_name).read_text())
            if record["seed"] != seed or record["version"] != source.VERSION:
                raise ValueError("Frozen coefficient source identity changed")
            beta = float(record["selected_beta"])
            if beta <= 0:
                raise ValueError("Unexpected frozen beta")
            path = verified(args.backup,MAPPERS[seed],"residual_mapper.pt")
            payload = torch.load(path,map_location="cpu",weights_only=False)
            if payload["version"] != source.VERSION:
                raise ValueError("Wrong frozen mapper")
            model = source.P0CPResidualNet().to(device)
            model.load_state_dict(payload["state_dict"])
            normal = {key:np.asarray(payload[key],dtype=np.float32) for key in ("x_mean","x_scale","y_mean","y_scale")}
            maps = {"correct_CP":None, "shuffled_CP":source.C.derangement(pairs.compound,seed,"test"),
                    "matched_foreign_CP":source.C.matched_foreign(pairs.manifest,cp_test,cp_train,seed,"test")}
            for arm, donors in maps.items():
                predictions[arm] = source.prediction_map(pairs,p0,test_map,donors,model,normal,beta,
                                                         SimpleNamespace(batch_size=256),device)
        parts, checks = check(pairs,ref,predictions,archive,source)
        output.extend(part.assign(seed=seed) for part in parts)
        audit = dict(seed=seed, beta=beta, p0_sha256=P0_SHA256[seed], checks=checks)
        audits.append(audit)
        print(json.dumps(audit),flush=True)
    result = pd.concat(output,ignore_index=True)
    result.to_csv(args.out / "fig3a_reverse_per_compound.csv",index=False)
    (args.out / "replay_audit.json").write_text(json.dumps(dict(
        reference="archived_teacher_test" if archived_test else "original_plate_rows",
        device=str(device), cp_aggregates_sha256=None if args.baseline_only else PROFILES_SHA256, seeds=audits,
    ), indent=2) + "\n")
    if sorted(args.seeds) == [42,2025,3407] and not args.baseline_only:
        grouped = result.groupby(["compound","method"]).RMSE.mean().unstack()
        names = list(grouped.columns)
        if grouped.isna().any().any() or grouped.shape != (3691,4):
            raise ValueError("Different compound cohort in original arms")
        rows = []
        for arm, comparator in ([(name,"absolute") for name in names] +
                                 [("correct_CP",name) for name in names if name != "correct_CP"]):
            values = grouped[arm].to_numpy() if comparator == "absolute" else (grouped[arm]-grouped[comparator]).to_numpy()
            rng = np.random.default_rng(20261203)
            draws = np.concatenate([values[rng.integers(len(values),size=(100,len(values)),dtype=np.int32)].mean(axis=1) for _ in range(100)])
            lo,hi = np.quantile(draws,[.025,.975])
            rows.append(("3a","CP to GE; conditioned update","RMSE",arm,comparator,len(values),"mean",values.mean(),lo,hi))
        pd.DataFrame(rows,columns=["panel","setting","metric","arm","comparator","n","statistic","point","lo","hi"]).to_csv(
            args.out / "fig3a_reverse_rmse.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","backup","code","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("rows", "split-lock", "aggregates", "published"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[3407,42,2025])
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--baseline-only",action="store_true")
    parser.add_argument("--archived-reference", action="store_true")
    main(parser.parse_args())
