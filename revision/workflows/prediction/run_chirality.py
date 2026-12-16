"""Toggle Morgan chirality while reusing the frozen Fig. 5 predictor protocol."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import AllChem
import torch

import run_fig5 as fig


@dataclass
class ChiralityExperiment(fig.Experiment):
    use_chirality: bool = True

    def features(self, split_names):
        data = super().features(split_names)
        if not self.use_chirality:
            return data
        return {role: replace(split, fingerprint=fingerprints(split.smiles, True, split.fingerprint.shape[1]))
                for role, split in data.items()}


def fingerprints(smiles, chirality, size):
    result = np.empty((len(smiles), size), dtype=np.float32)
    for index, name in enumerate(smiles):
        molecule = Chem.MolFromSmiles(name)
        if molecule is None:
            raise ValueError(f"Invalid canonical SMILES {name}")
        bit_vector = AllChem.GetMorganFingerprintAsBitVect(molecule, radius=2, nBits=size, useChirality=chirality)
        DataStructs.ConvertToNumpyArray(bit_vector, result[index])
    return result


def experiment(source, output, chirality=True):
    return ChiralityExperiment(source / "frozen", output,
                               source / "code/fig5_attribution_symmetric_20261126/support", chirality)


def baseline_results(source):
    return source / "results_symmetric_20261126"


def shard(output, budget, seed, chirality=True):
    return output / ("workers" if chirality else "replay_control") / f"{budget}R_{seed}"


def preflight(source, output):
    exp = experiment(source, output)
    fig.audit(exp)
    previous = baseline_results(source)
    targets = {}
    for budget in fig.BUDGETS:
        directory = previous / f"budget{budget}"
        manifest = fig.read_json(directory / "TARGETS_READY.json")
        digest = fig.sha256(directory / "ATTRIBUTION_TARGETS.npz")
        if manifest["status"] != "PASS" or manifest["test_profiles_used"] or manifest["sha256"] != digest:
            raise ValueError(f"Previous fit targets failed verification at {budget}R")
        targets[str(budget)] = digest
    features = {}
    for role, data in experiment(source, output, False).features(("train", "valid")).items():
        size = data.fingerprint.shape[1]
        off = fingerprints(data.smiles, False, size)
        np.testing.assert_array_equal(off, data.fingerprint)
        on = fingerprints(data.smiles, True, size)
        features[role] = {
            "n": len(on), "changed_fingerprints": int(np.any(on != off, axis=1).sum()),
            "old_sha256": hashlib.sha256(off.tobytes()).hexdigest(),
            "chiral_sha256": hashlib.sha256(on.tobytes()).hexdigest(),
        }
    fig.write_json(output / "CHIRALITY_INPUTS.json", {
        "status": "PASS", "test_profiles_used": False,
        "feature_change": "Morgan radius 2 / 2048 bits: useChirality=False to True",
        "budgets": list(fig.BUDGETS), "seeds": list(fig.SEEDS), "methods": list(fig.METHODS),
        "source_target_sha256": targets, "development_fingerprints": features,
        "fig5_runner_sha256": fig.sha256(Path(fig.__file__)),
        "training_sha256": fig.sha256(Path(fig.__file__).with_name("training.py")),
        "baseline_test_per_compound_sha256": fig.sha256(previous / "TEST_PER_COMPOUND.csv"),
        "torch": torch.__version__, "rdkit": rdBase.rdkitVersion,
    })


def link_to(link, target):
    if not target.exists():
        raise FileNotFoundError(target)
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    link.symlink_to(target, target_is_directory=target.is_dir())


def use_frozen_targets(exp, source, budget):
    original = baseline_results(source) / f"budget{budget}"
    for name in ("ATTRIBUTION_TARGETS.npz", "TARGETS_READY.json"):
        link_to(exp.directory(budget) / name, original / name)


def fit_shard(source, output, budget, seed, chirality):
    manifest = fig.read_json(output / "CHIRALITY_INPUTS.json")
    if manifest["status"] != "PASS" or manifest["test_profiles_used"]:
        raise ValueError("Preflight is unavailable or has accessed test profiles")
    exp = experiment(source, shard(output, budget, seed, chirality), chirality)
    use_frozen_targets(exp, source, budget)
    config = {"use_chirality": chirality, "budget": budget, "seed": seed,
              "preflight_sha256": fig.sha256(output / "CHIRALITY_INPUTS.json")}
    config_file = exp.output / "CONFIG.json"
    if config_file.exists() and fig.read_json(config_file) != config:
        raise ValueError(f"Incompatible fit shard {exp.output}")
    fig.write_json(config_file, config)
    # A worker sees one original master seed. The legacy fit and seed derivation
    # run unchanged inside that process.
    fig.SEEDS = (seed,)
    if not chirality:
        fig.METHODS = {name: fig.METHODS[name] for name in ("Raw", "IMR+Residual")}
    fig.fit(exp, budget)


def check_control(source, output):
    budget, seed = 3, 3407
    directory = shard(output, budget, seed, False) / f"budget{budget}"
    fit = fig.read_json(directory / "FIT_FROZEN.json")
    previous = baseline_results(source) / f"budget{budget}"
    rows = []
    for event in fit["branches"]:
        tail = Path("checkpoints") / event["method"] / str(seed) / (event["branch"] + ".pt")
        a = torch.load(previous / tail, weights_only=False, map_location="cpu")
        b = torch.load(directory / tail, weights_only=False, map_location="cpu")
        old_event = fig.read_json((previous / tail).with_suffix(".json"))
        if any(event[k] != old_event[k] for k in ("initialization_seed", "targets_sha256", "best_epoch")):
            raise ValueError(f"Control replay changed seed, target or validation epoch: {tail}")
        for name in a["stats"]:
            np.testing.assert_array_equal(a["stats"][name], b["stats"][name])
        diff = max(float((a["state_dict"][key] - b["state_dict"][key]).abs().max()) for key in a["state_dict"])
        if diff > 1e-6 or abs(event["valid_mse"] - old_event["valid_mse"]) > 1e-7:
            raise ValueError(f"Replaying the nonchiral fit changed weights: {tail} ({diff})")
        rows.append({"method": event["method"], "branch": event["branch"], "weight_max_abs_diff": diff,
                     "old_valid_mse": old_event["valid_mse"], "replay_valid_mse": event["valid_mse"]})
    if len(rows) != 4:
        raise ValueError("Incomplete nonchiral replay")
    fig.write_json(output / "NONCHIRAL_REPLAY.json", {"status": "PASS", "budget": budget, "seed": seed, "branches": rows})


def merge(source, output):
    exp = experiment(source, output)
    prior = baseline_results(source)
    input_file = output / "CHIRALITY_INPUTS.json"
    manifest = fig.read_json(input_file)
    for budget in fig.BUDGETS:
        directory = exp.directory(budget)
        original = {(e["method"], e["seed"], e["branch"]): e
                    for e in fig.read_json(prior / f"budget{budget}" / "FIT_FROZEN.json")["branches"]}
        events = []
        for seed in fig.SEEDS:
            worker = shard(output, budget, seed)
            config = fig.read_json(worker / "CONFIG.json")
            if config != {"use_chirality": True, "budget": budget, "seed": seed,
                          "preflight_sha256": fig.sha256(input_file)}:
                raise ValueError(f"Invalid fit configuration from {worker}")
            worker_dir = worker / f"budget{budget}"
            results = fig.read_json(worker_dir / "FIT_FROZEN.json")
            if results["status"] != "PASS" or results["test_profiles_used"]:
                raise ValueError(f"Invalid fit status from {worker}")
            keys = [(e["method"], e["seed"], e["branch"]) for e in results["branches"]]
            if set(keys) != {key for key in original if key[1] == seed} or len(keys) != 2 * len(fig.METHODS):
                raise ValueError(f"Incomplete fit from {worker}")
            for key, event in zip(keys, results["branches"]):
                old = original[key]
                if (event["initialization_seed"] != old["initialization_seed"]
                        or event["targets_sha256"] != old["targets_sha256"]
                        or event["targets_sha256"] != manifest["source_target_sha256"][str(budget)]):
                    raise ValueError(f"Seed or target changed at {budget}R {key}")
                method = event["method"]
                link = directory / "checkpoints" / method / str(seed)
                link.parent.mkdir(parents=True, exist_ok=True)
                link_to(link, worker_dir / "checkpoints" / method / str(seed))
                events.append(event)
        fig.write_json(directory / "FIT_FROZEN.json", {"status": "PASS", "test_profiles_used": False, "branches": events})
    return exp


def score(source, output):
    check_control(source, output)
    exp = merge(source, output)
    old_measures = fig.measures

    def with_fisher(legacy, prediction, examples, controls):
        values = old_measures(legacy, prediction, examples, controls)
        values["fisher_z"] = np.arctanh(np.clip(values["delta_pcc"], -.999999, .999999))
        return values

    fig.ENDPOINTS = (*fig.ENDPOINTS, "fisher_z")
    fig.measures = with_fisher
    fig.score(exp)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "fit", "control", "score"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, choices=fig.BUDGETS)
    parser.add_argument("--seed", type=int, choices=fig.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    RDLogger.DisableLog("rdApp.*")
    source, output = args.source.resolve(), args.output.resolve()
    if args.phase == "preflight":
        preflight(source, output)
    elif args.phase == "score":
        score(source, output)
    else:
        if args.budget is None or args.seed is None:
            parser.error("--budget and --seed are required for fit and control")
        fit_shard(source, output, args.budget, args.seed, args.phase == "fit")


if __name__ == "__main__":
    main()
