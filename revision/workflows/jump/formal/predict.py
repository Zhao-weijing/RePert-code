"""Fit equal-capacity, chirality-aware structure predictors from OOF supervision."""

from pathlib import Path
import argparse
import csv
import gzip

import numpy as np
import torch
from torch import nn

from data import BUDGETS, PREDICTORS, SEEDS, Inputs, code_id, device_setup, digest, layout, load, read, save, write
from estimators import network, scaler


ARMS = {
    "Raw": ("Raw", False),
    "EB+Res": ("EB", True), "IMR+Res": ("IMR", True), "ReCA+Res": ("ReCA", True),
    "EB-direct": ("EB", False), "IMR-direct": ("IMR", False), "ReCA-direct": ("ReCA", False),
}
BITS = 1024
EPOCHS = 40
BATCH = 256


def chemistry_path(base):
    return base.parent / "r3_revision_20261126" / "metadata" / "compound.csv.gz"


def fingerprints(cases, chemistry):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    rows = {}
    wanted = {c["compound"] for c in cases}
    with gzip.open(chemistry, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = row["Metadata_JCP2022"]
            if name in wanted:
                value = (row["Metadata_InChIKey"], row["Metadata_InChI"], row["Metadata_SMILES"])
                if name in rows and rows[name] != value:
                    raise ValueError(f"Ambiguous structural annotation for {name}")
                rows[name] = value
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS, includeChirality=True)
    x = np.zeros((len(cases), BITS), dtype=np.uint8)
    valid = np.zeros(len(cases), dtype=bool)
    missing = []
    weak = 0
    relaxed = 0
    relaxed_flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
    for i, c in enumerate(cases):
        key, inchi, smiles = rows.get(c["compound"], ("", "", ""))
        if key[:14] != c["structure"]:
            raise ValueError(f"Chemical metadata no longer matches {c['structure']}")
        fallback = None
        for spelling, parse in ((inchi, Chem.MolFromInchi), (smiles, Chem.MolFromSmiles)):
            mol = parse(spelling) if spelling else None
            if mol is None:
                continue
            derived = Chem.MolToInchiKey(mol)
            if derived == key:
                break
            if derived[:14] == c["structure"] and fallback is None:
                fallback = mol
        else:
            mol = fallback
            weak += mol is not None
        if mol is None:
            # Some published hypervalent graphs fail RDKit's strict valence
            # check. Accept a relaxed parse only if the full key round-trips.
            for spelling, parse in ((inchi, Chem.MolFromInchi), (smiles, Chem.MolFromSmiles)):
                candidate = parse(spelling, sanitize=False) if spelling else None
                if candidate is None:
                    continue
                try:
                    candidate.UpdatePropertyCache(strict=False)
                    Chem.SanitizeMol(candidate, sanitizeOps=relaxed_flags)
                    Chem.AssignStereochemistry(candidate, cleanIt=True, force=True)
                    if Chem.MolToInchiKey(candidate) == key:
                        fingerprint.GetFingerprint(candidate)
                        mol = candidate
                        relaxed += 1
                        break
                except (ValueError, RuntimeError):
                    continue
        if mol is None:
            missing.append(c["compound"])
        else:
            DataStructs.ConvertToNumpyArray(fingerprint.GetFingerprint(mol), x[i])
            valid[i] = True
    return torch.from_numpy(x).cuda().float(), torch.from_numpy(valid).cuda(), {
        "n": len(x), "unique_fingerprints": int(len(np.unique(x[valid], axis=0))),
        "topology_only_match": int(weak), "relaxed_full_key_match": relaxed, "missing": len(missing),
        "missing_compounds": missing,
        "Morgan_radius": 2, "bits": BITS, "includeChirality": True,
    }


class TwoBranches(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.a = network(BITS, outputs)
        self.b = network(BITS, outputs)

    def forward(self, x):
        return torch.stack((self.a(x), self.b(x)), dim=0)


def fit_arm(x, vx, y, reference, decomposed, seed):
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    center, scale = (torch.stack(z) for z in zip(*(scaler(target) for target in y)))
    z = (torch.stack(y) - center[:, None]) / scale[:, None]
    model = TwoBranches(reference.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5, fused=True)
    best_loss = float("inf")
    best = None
    reduction = 1 if decomposed else 2
    for epoch in range(1, EPOCHS + 1):
        for ix in torch.randperm(len(x), generator=rng, device=x.device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x[ix]) - z[:, ix]).square().mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            v = model(vx) * scale[:, None] + center[:, None]
            valid = float((v.sum(0) / reduction - reference).square().mean())
        if not np.isfinite(valid):
            raise FloatingPointError("Non-finite structure predictor calibration score")
        if valid < best_loss:
            best_loss = valid
            best = {k: t.detach().clone() for k, t in model.state_dict().items()}
            best_epoch = epoch
    return {
        "state": {k: t.cpu() for k, t in best.items()}, "center": center.cpu(), "scale": scale.cpu(),
        "reduction": reduction, "best_epoch": best_epoch, "cal_MSE": best_loss,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def structure_prediction(state, x):
    model = TwoBranches(state["center"].shape[-1]).cuda()
    model.load_state_dict(state["state"])
    result = model(x) * state["scale"][:, None] + state["center"][:, None]
    return result.sum(0) / state["reduction"]


def fit(base, route, budget):
    inputs = Inputs(base, route)
    directory = layout(base, route) / f"budget{budget}"
    estimator_receipt = directory / "ESTIMATION_FIT_COMPLETE.json"
    ledger = read(estimator_receipt)
    teacher_file = directory / "oof_teachers.pt"
    if ledger["provenance"]["inputs"] != inputs.provenance() or ledger["uses_test_profiles"]:
        raise ValueError("The predictor was given an unapproved estimator fit")
    if digest(teacher_file) != ledger["outputs"][teacher_file.name]:
        raise ValueError("OOF labels changed")
    chemistry = chemistry_path(base)
    source = {"estimation_receipt": digest(estimator_receipt), "chemistry": digest(chemistry),
              "inputs": inputs.provenance(), "code": code_id()}
    ready = directory / "PREDICTION_FIT_COMPLETE.json"
    if ready.exists():
        old = read(ready)
        if old["provenance"] != source or any(digest(directory / p) != h for p, h in old["states"].items()):
            raise ValueError("Existing prediction fit failed provenance verification")
        return

    (x, train_valid, train_audit), (dx, cal_valid, cal_audit) = (
        fingerprints(inputs.lock["roles"][role], chemistry) for role in ("train", "cal"))
    x, dx = x[train_valid], dx[cal_valid]
    reference = inputs.profiles("cal").ref[cal_valid]
    teachers = load(teacher_file)
    raw = teachers["Raw"]
    checkpoint_dir = directory / "student"
    checkpoint_dir.mkdir(exist_ok=True)
    mean = checkpoint_dir / "Mean.pt"
    save(mean, raw.mean(0).cpu())
    states = {mean.relative_to(directory).as_posix(): digest(mean)}
    fits = []
    for seed in SEEDS:
        for method, (supervisor, uses_residual) in ARMS.items():
            teacher = teachers[supervisor]
            y = (teacher, raw - teacher if uses_residual else teacher)
            if uses_residual:
                torch.testing.assert_close(y[0] + y[1], raw, rtol=1e-5, atol=1e-6)
            checkpoint = checkpoint_dir / f"{method}_{seed}.pt"
            checkpoint_receipt = checkpoint.with_suffix(".json")
            if checkpoint_receipt.exists():
                event = read(checkpoint_receipt)
                if event["provenance"] != source or event["checkpoint_sha256"] != digest(checkpoint):
                    raise ValueError("A prediction checkpoint audit changed")
            else:
                model = fit_arm(x, dx, tuple(target[train_valid] for target in y), reference, uses_residual, seed)
                save(checkpoint, model)
                event = {
                    "provenance": source, "method": method, "seed": seed, "supervisor": supervisor,
                    "uses_residual": uses_residual, "checkpoint_sha256": digest(checkpoint),
                    **{k: model[k] for k in ("best_epoch", "cal_MSE", "parameters")},
                }
                write(checkpoint_receipt, event)
                print(f"Route {route} {budget}R {method} seed={seed} epoch={event['best_epoch']} cal MSE={event['cal_MSE']:.6f}",
                      flush=True)
            fits.append({k: v for k, v in event.items() if k != "provenance"})
            states[checkpoint.relative_to(directory).as_posix()] = event["checkpoint_sha256"]
    if len({run["parameters"] for run in fits}) != 1:
        raise RuntimeError("Predictor capacity differs between compared arms")
    write(ready, {"provenance": source, "states": states, "uses_test_profiles": False, "seeds": SEEDS,
                  "arms": PREDICTORS, "fingerprint_train": train_audit, "fingerprint_cal": cal_audit, "fits": fits,
                  "validation": "end-to-end prediction MSE on the same independent calibration references",
                  "fingerprint_missing": "exclude from structure MLP fitting; training Raw mean at inference for every arm",
                  "OOF_teacher_recipient_excluded": True, "observed_training_target": "mean of fixed first k support profiles"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("route", type=int, choices=(1, 2))
    parser.add_argument("budget", type=int, choices=BUDGETS)
    args = parser.parse_args()
    device_setup()
    fit(args.base, args.route, args.budget)


if __name__ == "__main__":
    main()
