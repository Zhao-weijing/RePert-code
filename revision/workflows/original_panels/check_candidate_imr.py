"""Verify frozen BBBC047 IMR models against the original per-compound scoring files."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


def pearson_rows(prediction, target):
    a = prediction - prediction.mean(axis=1, keepdims=True)
    b = target - target.mean(axis=1, keepdims=True)
    return np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def replay(root, archive, budget, seeds):
    source = next(archive.rglob("PlateMedian_v1_training/repro_effect_information_budget_20260829/repro_effect_information_budget.py"))
    sys.path.insert(0, str(source.parent))
    import repro_effect_information_budget as original

    control, base = original.C, original.B
    lock = next(archive.rglob("BBBC047_smiles_split_seed3407_official_v1.json"))
    data = control.BASE.load_splits(source.parent.parent / "crossmodal_cm0", lock)["test"]
    pairs = original.pairs(data, "test", budget).evidence
    device = torch.device("cuda")
    target = pairs.target.astype(float)
    raw = pairs.support.astype(float)
    raw_r = pearson_rows(raw, target)
    raw_rmse = np.sqrt(np.mean((raw - target) ** 2, axis=1))
    receipts, per_seed = [], []
    for seed in seeds:
        path = root / "candidate" / f"seed{seed}" / f"budget{budget}_teacher_states.pt"
        models = []
        for saved in torch.load(path, map_location="cpu", weights_only=False)["teacher_states"]:
            model = control.BASE.CrossFitEffectNet(control.CP_DIM, 256, 32).to(device)
            model.load_state_dict(saved["state_dict"])
            models.append(base.TeacherState(model, np.asarray(saved["mean"], dtype=np.float32),
                                            np.asarray(saved["scale"], dtype=np.float32)))
        prediction = base.teacher_ensemble(models, pairs, 256, device).astype(float)
        scores_path = next((root / "individual").rglob(
            f"bbbc047_information_budget_20260829/seed{seed}/budget{budget}_per_molecule_scores.csv"))
        scores = pd.read_csv(scores_path)
        reference = scores[scores.method == f"{budget}R_teacher"].set_index("canonical_smiles")
        raw_reference = scores[scores.method == f"{budget}R_mean"].set_index("canonical_smiles")
        if not (reference.index.is_unique and raw_reference.index.is_unique
                and set(reference.index) == set(raw_reference.index)):
            raise ValueError(f"Original method cohorts differ at {budget}R, seed {seed}")
        missing = set(reference.index) - set(pairs.smiles)
        if missing:
            raise ValueError(f"{len(missing)} of {len(reference)} original compounds absent from {len(pairs.smiles)} reconstructed cases at {budget}R, seed {seed}")
        scores = pd.DataFrame(dict(compound=pairs.smiles, r=pearson_rows(prediction, target),
            RMSE=np.sqrt(np.mean((prediction - target) ** 2, axis=1)), Raw_RMSE=raw_rmse, Raw_r=raw_r)
        ).set_index("compound").loc[reference.index]
        score_error = (scores.r - np.tanh(reference.model_z)).abs()
        raw_error = (scores.Raw_r - np.tanh(raw_reference.loc[reference.index].model_z)).abs()
        passed = bool(score_error.max() < 5e-5 and raw_error.max() < 5e-5)
        receipts.append(dict(seed=seed, n=len(score_error), maximum=float(score_error.max()),
            mean=float(score_error.mean()), raw_maximum=float(raw_error.max()), passed=passed))
        if passed:
            scores.index.name = "compound"
            per_seed.append(scores.reset_index())
        print(receipts[-1], flush=True)
    audit = "candidate_identity.json" if budget == 3 and len(seeds) == 3 else f"candidate_identity_{budget}r_{'_'.join(map(str,seeds))}.json"
    (root / audit).write_text(json.dumps(receipts, indent=2) + "\n")
    if len(seeds) == 3 and all(row["passed"] for row in receipts):
        pd.concat(per_seed).groupby("compound").mean().to_csv(root / f"fig2b_{budget}r_frozen_imr.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=(3407, 42, 2025))
    args = parser.parse_args()
    replay(args.root, args.archive, args.budget, args.seeds)
