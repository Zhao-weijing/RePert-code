"""Trace identical Fig. 5 predictor inputs back to their frozen split records."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from audit_splits import keys
from run_fig5 import BUDGETS, Experiment


@lru_cache(maxsize=None)
def without_stereo(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def input_keys(document):
    return {name: (fp.tobytes(), control.tobytes())
            for name, fp, control in zip(document.smiles, document.fingerprint, document.control)}


def index_inputs(names, values):
    index = defaultdict(list)
    for name in sorted(names):
        index[values[name]].append(name)
    return index


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    root = args.root
    exp = Experiment(root / "frozen", args.output.parent / "fig5_overlap",
                     root / "code/fig5_attribution_symmetric_20261126/support")
    values = {role: input_keys(document) for role, document in exp.features(("train", "valid", "test")).items()}
    with (exp.frozen / "STRICT_SELECTED_MANIFEST.csv").open(newline="") as fh:
        dev = list(csv.DictReader(fh))
    output = {}
    for budget in BUDGETS:
        train, valid = (
            {r["compound_id"]: r["selected_plates"].split("|") for r in dev
             if r["split"] == role and int(r["budget"]) == budget}
            for role in ("train", "valid")
        )
        frozen = next((exp.frozen / f"budget{budget}").glob("seed3407_M0_*_test_predictions.npz"))
        with np.load(frozen, allow_pickle=False) as f:
            test_names = f["compound"].tolist()
            test = dict(zip(test_names, f["selected_plates"].tolist()))
            test_targets = dict(zip(test_names, f["raw_k_aggregate"]))
        with np.load(root / f"results_symmetric_20261126/budget{budget}/ATTRIBUTION_TARGETS.npz",
                     allow_pickle=False) as f:
            raw_targets = {role: dict(zip(f[f"{role}_compound"].tolist(), f[f"raw_{role}"]))
                           for role in ("train", "valid")}
        dev_target_bytes = {role: {x.tobytes() for x in targets.values()} for role, targets in raw_targets.items()}
        ti, vi = index_inputs(train, values["train"]), index_inputs(valid, values["valid"])
        dev_plates = train | valid
        test_match = {name: (ti.get(values["test"][name], []), vi.get(values["test"][name], [])) for name in test}
        shared = [name for name, (ts, vs) in test_match.items() if ts or vs]
        combined = {name: set(test_match[name][0] + test_match[name][1]) for name in shared}
        same_stereo_stripped = {
            name: [d for d in sorted(combined[name]) if without_stereo(d) == without_stereo(name)]
            for name in shared
        }
        same_plate_set = {name: [d for d in sorted(combined[name]) if set(test[name]) == set(dev_plates[d])]
                          for name in shared}
        representative = []
        for role, role_index, locations in (("train", 0, train), ("valid", 1, valid)):
            pairs = [(len(q) + len(d), q, d) for q in shared for d in test_match[q][role_index]
                     if d in same_plate_set[q] and d in same_stereo_stripped[q]
                     and keys(q)[0] != keys(d)[0]]
            if pairs:
                _, q, d = min(pairs)
                y, z = test_targets[q], raw_targets[role][d]
                representative.append({
                    "test_smiles": q, "test_inchi_key": keys(q)[0], "counterpart_split": role,
                    "counterpart_smiles": d, "counterpart_inchi_key": keys(d)[0],
                    "test_plate_ids": test[q], "counterpart_plate_ids": locations[d],
                    "raw_target_identical": bool(np.array_equal(y, z)),
                    "raw_target_pearson_r": float(np.corrcoef(y, z)[0, 1]),
                    "raw_target_rmse": float(np.sqrt(np.square(y.astype(np.float64) - z).mean())),
                })
        exact_train, exact_valid = ({keys(name)[0]: name for name in role} for role in (train, valid))
        shared_identity = sorted(exact_train.keys() & exact_valid.keys())
        output[str(budget)] = {
            "test_n": len(test),
            "train_valid_same_original_smiles": len(set(train) & set(valid)),
            "train_test_same_original_smiles": len(set(train) & set(test)),
            "valid_test_same_original_smiles": len(set(valid) & set(test)),
            "validation_inputs_identical_to_training": sum(values["valid"][name] in ti for name in valid),
            "validation_n": len(valid),
            "test_identical_input_in_train_only": sum(bool(ts) and not vs for ts, vs in test_match.values()),
            "test_identical_input_in_valid_only": sum(bool(vs) and not ts for ts, vs in test_match.values()),
            "test_identical_input_in_both": sum(bool(ts) and bool(vs) for ts, vs in test_match.values()),
            "test_identical_input_in_either": len(shared),
            "test_identical_raw_target_in_train": sum(
                t.tobytes() in dev_target_bytes["train"] for t in test_targets.values()),
            "test_identical_raw_target_in_valid": sum(
                t.tobytes() in dev_target_bytes["valid"] for t in test_targets.values()),
            "identical_input_with_same_nonstereochemical_smiles": sum(map(bool, same_stereo_stripped.values())),
            "identical_input_with_same_connectivity_key": sum(
                any(keys(name)[1] == keys(d)[1] for d in combined[name]) for name in shared),
            "identical_input_with_same_selected_plate_set": sum(map(bool, same_plate_set.values())),
            "identical_input_with_any_shared_selected_plate": sum(
                any(set(test[name]).intersection(dev_plates[d]) for d in combined[name]) for name in shared),
            "identical_input_examples": representative,
            "full_inchi_key_crossing_train_valid": [
                {"key": k, "train_smiles": exact_train[k], "valid_smiles": exact_valid[k]} for k in shared_identity],
        }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
