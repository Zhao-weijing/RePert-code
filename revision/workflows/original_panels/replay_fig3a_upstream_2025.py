"""Rebuild the seed 2025 upstream profile from the frozen CM-D2b model without fitting."""

import argparse
import ast
import csv
import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def archived_definition(path, name):
    return next(node for node in ast.parse(path.read_text(encoding="utf-8-sig")).body
                if getattr(node, "name", None) == name)


def compile_definition(node, filename, scope):
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(filename), "exec"), scope)


def replay(args):
    data = args.aidd / "MVC_BBBC047/PlateMedian_v1_training"
    source = args.aidd / "MVCPert_5_27/source/baseline"
    launcher = data / "crossmodal_cmd2b_ge_to_cp/cmd2b_launcher.py"
    aggregates = data / "crossmodal_cm0/molecule_aggregates.npz"
    lock = source / "artifacts/split_locks/BBBC047_smiles_split_seed3407_official_v1.json"
    checkpoint = args.work / "best_model.pt"
    summary_path = args.work / "run_summary.json"
    metrics_path = args.work / "test_restruction_result_mean.csv"
    expected = {
        launcher: "73ffc48f8a2d0afcc06b708ac99395d3567194ba196980e80c787e4b9bcb891a",
        aggregates: "07dbe6af590edd57bf05326109c1e1b6b23d78d49605e2c24698e6b8727e00f2",
        lock: "812d457a697727822b4ec3ea4fc9156cc4828462f303ad5e1bb8063906679369",
        checkpoint: "286152c44b655dd58bf15d1134cd9d3b55872aaa889de2190a64887374202d93",
        args.template: "420ffbd93362ad00364db4d7d9ed5de2a3d77d146e56e526f02bf7ab79a022fd",
        summary_path: "b30cb618cefc74b8be368ac93e05f3262a21f1008c6ae1cf56da7da1a9ac4f1c",
        metrics_path: "f5b1f91a740e83e35430a883072f8dc74cdc8c9f5cc77273e58999d57166a385",
    }
    for path, value in expected.items():
        if digest(path) != value:
            raise ValueError(f"Archive mismatch for {path}")
    summary = json.loads(summary_path.read_text())
    if summary["cm_d2b"]["ge_source"] != "true" or summary["best_epoch"] != 8:
        raise ValueError("Unexpected upstream run")
    batch_size = summary["hyperparameters"]["batch_size"]
    # The archived launcher constructs training sidecars at import. Load just its
    # original forward method. All learned layers and buffers come from the pickle.
    net = archived_definition(launcher, "CMD2BMVCModel")
    net.bases = [ast.parse("torch.nn.Module", mode="eval").body]
    net.body = [fn for fn in net.body if getattr(fn, "name", "") == "forward"]
    for name, node, path in (("cmd2b_launcher", net, launcher),
                             ("model_MVC", archived_definition(source / "src/model_MVC.py", "TaskWeight"),
                              source / "src/model_MVC.py")):
        module = types.ModuleType(name)
        module.__dict__.update(torch=torch, nn=torch.nn)
        sys.modules[name] = module
        compile_definition(node, path, module.__dict__)
    model = torch.load(checkpoint, map_location="cpu", weights_only=False).to("cuda").eval()
    fp_scope = dict(Chem=Chem, np=np, rdFingerprintGenerator=rdFingerprintGenerator)
    dataset = source / "src/dataset.py"
    compile_definition(archived_definition(dataset, "compute_rdkit_ecfp4_embedding"), dataset, fp_scope)
    split = json.loads(lock.read_text())
    with h5py.File(args.template) as template:
        smiles = template["smiles"].asstr()[:].tolist()
        ccp, cge = (template[k][:].astype(np.float32) for k in ("control_cp", "control_ge"))
    if len(set(smiles)) != 4060 or set(smiles) != set(split["test_smiles"]):
        raise ValueError("Archived control rows do not match the official test split")
    with np.load(aggregates) as agg:
        def take(part, order):
            ids = agg[f"{part}_smiles"].astype(str)
            idx = dict(zip(ids, range(len(ids))))
            if len(idx) != len(ids) or set(idx) != set(order):
                raise ValueError(f"GE input membership differs for {part}")
            return agg[f"{part}_ge"][[idx[s] for s in order]].astype(np.float32)
        train = take("train", split["train_smiles"])
        observed = take("test", smiles)
    if set(split["train_smiles"]) & set(smiles):
        raise ValueError("GE normalization training cohort overlaps the test cohort")
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    observed = (observed - mean) / std
    fingerprints = np.stack([fp_scope["compute_rdkit_ecfp4_embedding"](s) for s in smiles])
    rows = range(0, len(smiles), batch_size)
    cp_output, ge_output = [], []
    with torch.inference_mode():
        for start in rows:
            batch = slice(start, start + batch_size)
            inputs = [torch.as_tensor(a[batch], device="cuda") for a in (ccp, cge, fingerprints, observed)]
            cp, ge = model(*inputs)
            cp_output.append(cp.cpu().numpy().astype(float))
            ge_output.append(ge.cpu().numpy().astype(float))
    original = next(csv.DictReader(metrics_path.open()))
    out = args.work / "replayed_profile.h5"
    shutil.copyfile(args.template, out)
    upstream = {}
    with h5py.File(out, "r+") as h:
        for name, chunks in (("cp", cp_output), ("ge", ge_output)):
            prediction = np.concatenate(chunks)
            h[f"{name}_pred"][:] = prediction
            target = h[f"target_{name}"][:]
            measured = float(np.sqrt(np.mean((target - prediction)**2, axis=1)).mean())
            historical = float(original[f"{name}_pred_rmse_mean"])
            upstream[name] = {"historical": historical, "replayed": measured, "abs_error": abs(historical-measured)}
    receipt = {"seed": 2025, "checkpoint_sha256": expected[checkpoint], "best_epoch": 8,
               "test_rows": len(smiles), "training_ge_normalization_rows": len(train),
               "profile_sha256": digest(out), "original_profile_sha256":
               "7f60425cd5dbaef86b081669fdf602c3d193a08bb240d023726c7478a804e019",
               "upstream_rmse": upstream, "source_hashes": {str(p): v for p, v in expected.items()}}
    print(json.dumps(receipt, indent=2), flush=True)
    if max(x["abs_error"] for x in upstream.values()) > 2e-6:
        raise ValueError("Upstream predicted amplitude failed the archive check")
    (args.work / "upstream_replay_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("aidd", "work", "template"):
        parser.add_argument("--" + key, type=Path, required=True)
    replay(parser.parse_args())
