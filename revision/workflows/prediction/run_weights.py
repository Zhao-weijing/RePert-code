"""Fit Fig. 5 students on mixtures of the frozen ReCA and historical IMR targets."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from rdkit import RDLogger
import torch

import run_fig5 as fig
from run_chirality import baseline_results, experiment, link_to


MODES = ("off", "on")
MIXTURES = ("IMR25+Residual", "IMR50+Residual", "IMR75+Residual")
MIX_KEYS = dict(zip(MIXTURES, ("imr25", "imr50", "imr75")))
ARMS = ("Raw", "ReCA+Residual", *MIXTURES, "IMR+Residual")
ALPHA = dict(zip(ARMS[1:], (0., .25, .50, .75, 1.)))


def setup_runtime():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    RDLogger.DisableLog("rdApp.*")


def fit_directory(output, mode, budget, seed):
    return output / "fits" / mode / f"{budget}R_{seed}"


def checkpoint_root(source, chiral, output, mode, budget, method, seed):
    if method in MIX_KEYS:
        root = fit_directory(output, mode, budget, seed)
    else:
        root = baseline_results(source) if mode == "off" else chiral
    return root / f"budget{budget}"


def seed_for(exp, budget, seed, method, branch):
    old_method = exp.legacy.M0 if method == "Raw" else exp.legacy.M2
    return fig.stable_seed(exp, seed, f"{fig.VERSION}|b{budget}|{old_method}|{branch}")


def source_weights(exp, ledger, names, budget):
    scopes = []
    for row in ledger:
        if row["fold"] == "validation":
            assignment = exp.legacy.BASE.LEGACY.fold_assignment(names.tolist())
            for fold, weights in enumerate(row["crossfit_weights_on_valid"]):
                scopes.append(("valid", fold, list(assignment.values()).count(fold), weights))
        else:
            scopes.append(("train", row["fold"], row["generated_compounds"], row["weights_imr_lso_eb"]))
    records = []
    for role, fold, n, weights in scopes:
        if not np.isclose(sum(weights), 1) or min(weights) < 0:
            raise ValueError(f"Invalid source weights at {budget}R {role} fold {fold}")
        imr, aggregate_imr, eb = weights
        plain_imr = imr + aggregate_imr if budget == 2 else imr
        for alpha in ALPHA.values():
            records.append(dict(
                budget=budget, role=role, fold=fold, n_compounds=n, alpha=alpha,
                weight_imr=imr * (1 - alpha) + alpha,
                weight_aggregate_imr=aggregate_imr * (1 - alpha),
                weight_eb=eb * (1 - alpha),
                effective_weight_single_imr=plain_imr * (1 - alpha) + alpha))
    return records


def prepare(source, chiral, output):
    exp = experiment(source, output, False)
    fig.audit(exp)
    original = baseline_results(source)
    chiral_inputs = fig.read_json(chiral / "CHIRALITY_INPUTS.json")
    assert fig.read_json(chiral / "TEST_COMPLETE.json")["status"] == "PASS"
    src_code = Path(fig.__file__)
    if (fig.sha256(src_code) != chiral_inputs["fig5_runner_sha256"]
            or fig.sha256(src_code.with_name("training.py")) != chiral_inputs["training_sha256"]):
        raise ValueError("Original training code differs from the chirality study")
    write_records, provenance = [], {}
    for budget in fig.BUDGETS:
        archive = original / f"budget{budget}"
        old_file = archive / "ATTRIBUTION_TARGETS.npz"
        target_info = fig.read_json(archive / "TARGETS_READY.json")
        digest = fig.sha256(old_file)
        if (target_info["status"] != "PASS" or target_info["test_profiles_used"]
                or target_info["sha256"] != digest or chiral_inputs["source_target_sha256"][str(budget)] != digest):
            raise ValueError(f"Archived targets changed at {budget}R")
        directory = output / "prepared" / f"budget{budget}"
        directory.mkdir(parents=True, exist_ok=True)
        with np.load(old_file, allow_pickle=False) as archive_targets:
            arrays = {}
            imr_diff = {}
            for role in ("train", "valid"):
                raw = archive_targets[f"raw_{role}"]
                reca = archive_targets[f"reca_{role}"]
                imr = archive_targets[f"imr_{role}"]
                reconstructed = archive_targets[f"imr_reproduced_{role}"]
                arrays[f"{role}_compound"] = archive_targets[f"{role}_compound"]
                arrays[f"raw_{role}"] = raw
                imr_diff[role] = float(np.sqrt(np.square(imr - reconstructed, dtype=np.float64).mean()))
                for method, key in MIX_KEYS.items():
                    alpha = np.float32(ALPHA[method])
                    arrays[f"{key}_{role}"] = (np.float32(1) - alpha) * reca + alpha * imr
        write_records.extend(source_weights(exp, target_info["teacher_folds"], arrays["valid_compound"], budget))
        new_file = directory / "ATTRIBUTION_TARGETS.npz"
        ledger_file = directory / "TARGETS_READY.json"
        if ledger_file.is_file():
            record = fig.read_json(ledger_file)
            if (record["sha256"] != fig.sha256(new_file) or record["archive_sha256"] != digest
                    or record["weights"] != ALPHA or record["imr_target_rmse"] != imr_diff):
                raise ValueError(f"Existing mixtures differ at {budget}R")
        else:
            fig.write_arrays(new_file, **arrays)
            record = {"status": "PASS", "sha256": fig.sha256(new_file), "archive_sha256": digest,
                      "test_profiles_used": False, "weights": ALPHA, "imr_target_rmse": imr_diff}
            fig.write_json(ledger_file, record)
        provenance[str(budget)] = record
    fig.write_csv(output / "SOURCE_WEIGHTS.csv", write_records)
    fig.write_json(output / "WEIGHT_EXPERIMENT.json", {
        "status": "PASS", "test_profiles_used": False, "modes": list(MODES), "budgets": list(fig.BUDGETS),
        "seeds": list(fig.SEEDS), "alpha": ALPHA, "targets": provenance,
        "selection": "Smallest mean compound RMSE on validation after averaging original seeds; ties prefer lower alpha",
    })


def fit(source, output, mode, budget, seed):
    protocol = fig.read_json(output / "WEIGHT_EXPERIMENT.json")
    if protocol["status"] != "PASS" or protocol["test_profiles_used"]:
        raise ValueError("Require preparation using development data only")
    exp = experiment(source, fit_directory(output, mode, budget, seed), mode == "on")
    directory = exp.directory(budget)
    for name in ("ATTRIBUTION_TARGETS.npz", "TARGETS_READY.json"):
        link_to(directory / name, output / "prepared" / f"budget{budget}" / name)
    config = {"mode": mode, "budget": budget, "seed": seed, "protocol_sha256": fig.sha256(output / "WEIGHT_EXPERIMENT.json")}
    config_path = exp.output / "CONFIG.json"
    if config_path.exists() and fig.read_json(config_path) != config:
        raise ValueError(f"Fit configuration changed at {exp.output}")
    fig.write_json(config_path, config)
    # One original seed per process. Reuse the exact historical student routine.
    fig.METHODS = {method: (target, True) for method, target in MIX_KEYS.items()}
    fig.SEEDS = (seed,)
    fig.fit(exp, budget)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit"))
    parser.add_argument("source", type=Path)
    parser.add_argument("chiral", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--budget", type=int, choices=fig.BUDGETS)
    parser.add_argument("--seed", type=int, choices=fig.SEEDS)
    args = parser.parse_args()
    setup_runtime()
    source, chiral, output = args.source.resolve(), args.chiral.resolve(), args.output.resolve()
    if args.phase == "prepare":
        prepare(source, chiral, output)
    else:
        if None in (args.mode, args.budget, args.seed):
            parser.error("--mode, --budget and --seed are required for fit")
        fit(source, output, args.mode, args.budget, args.seed)


if __name__ == "__main__":
    main()
