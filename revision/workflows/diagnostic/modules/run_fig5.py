"""BBBC047 Figure 5 attribution with frozen sample selection and test references."""

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training import Settings, fit_student, fit_teacher, predict_teacher


VERSION = "BBBC047-strict-selected-repeat-1R-CFRA-M2-v2-2026-09-16"
BUDGETS = (2, 3, 4)
SEEDS = (3407, 42, 2025, 1337, 7331)
EXPECTED_TEST = {2: (4040, 3915), 3: (4000, 3874), 4: (3606, 3478)}
RANKS = (16, 32, 64, 128, 256, 512)
RIDGE = 1e-6
SETTINGS = Settings()
METHODS = {
    "Raw": ("raw", False),
    "IMR+Residual": ("imr", True),
    "EB+Residual": ("eb", True),
    "ReCA+Residual": ("reca", True),
    "PCA": ("pca", False),
    "EB": ("eb", False),
    "ReCA": ("reca", False),
    "PCA+Residual": ("pca", True),
    "IMR": ("imr", False),
}
ENDPOINTS = ("full_target_pcc", "delta_pcc", "rmse", "E")
PAIRS = (
    ("EB+Residual", "Raw"), ("ReCA+Residual", "Raw"), ("IMR+Residual", "Raw"),
    ("ReCA+Residual", "EB+Residual"), ("EB+Residual", "IMR+Residual"),
    ("ReCA+Residual", "IMR+Residual"), ("PCA", "Raw"), ("EB", "Raw"),
    ("ReCA", "Raw"), ("ReCA", "EB"), ("EB+Residual", "EB"), ("ReCA+Residual", "ReCA"),
    ("PCA+Residual", "Raw"), ("IMR", "Raw"), ("IMR+Residual", "PCA+Residual"),
    ("IMR+Residual", "IMR"), ("PCA+Residual", "PCA"), ("IMR", "PCA"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_arrays(path, **arrays):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None or not file.is_file():
        raise FileNotFoundError(file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class Experiment:
    bundle: Path
    output: Path
    support: Path

    def __post_init__(self):
        source = self.bundle / "project"
        project = source / "MVCPert_5_27"
        plate = source / "MVC_BBBC047/PlateMedian_v1_training"
        self.rows = plate / "crossmodal_cm0"
        self.h5 = plate / "Paired_CP_GE_PlateMedian_v1_model_compat.h5"
        self.lock = project / "source/baseline/artifacts/split_locks/BBBC047_smiles_split_seed3407_official_v1.json"
        self.frozen = project / "runs/bbbc047_strict_selected_repeat_m2_v2_20260916_v1"
        runner_dir = project / "experiments/bbbc047_strict_selected_repeat_m2_v2_20260916"
        self.wrapper = load_module("archived_fig5_v2", runner_dir / "run_strict_selected_repeat_m2_v2.py")
        self.legacy = self.wrapper.RUN
        if (self.legacy.VERSION, self.legacy.BUDGETS, self.legacy.SEEDS) != (VERSION, BUDGETS, SEEDS):
            raise RuntimeError("Historical selection configuration differs from the Figure 5 run")
        if self.output == self.bundle or self.bundle in self.output.parents:
            raise ValueError("Use an output directory outside the frozen bundle")

    def reference(self, budget):
        return self.frozen / f"budget{budget}" / "TARGETS.npz"

    def directory(self, budget):
        path = self.output / f"budget{budget}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def examples(self, split_names, budget):
        rows = self.legacy.BASE.load_rows(self.rows, split_names)
        self.legacy.BASE.assert_lock(rows, self.lock)
        return {name: self.legacy.select_examples(rows[name], budget, name, name == "test") for name in split_names}

    def features(self, split_names):
        return self.legacy.BASE.load_virtual_splits(self.h5, self.rows / "molecule_aggregates.npz", self.lock, split_names)


def check_archived_targets(exp, budget, examples, manifest, references):
    legacy = exp.legacy
    manifest_rows = legacy.manifest_rows({name: {budget: ex} for name, ex in examples.items()})
    reconstructed = [{key: str(value) for key, value in row.items()} for row in manifest_rows]
    if reconstructed != [row for row in manifest if int(row["budget"]) == budget]:
        raise RuntimeError(f"{budget}R train/valid manifest differs from the frozen selection")
    target_file = exp.reference(budget)
    if sha256(target_file) != references[str(budget)]["sha256"]:
        raise RuntimeError(f"{budget}R archived target hash differs from original ledger")
    with np.load(target_file, allow_pickle=False) as target:
        for name, ex in examples.items():
            np.testing.assert_array_equal(target[f"{name}_compound"], ex.compound)
            np.testing.assert_array_equal(target[f"raw_{name}"], ex.raw)
            if target[f"cfra_{name}"].shape != ex.raw.shape or not np.isfinite(target[f"cfra_{name}"]).all():
                raise RuntimeError(f"Invalid archived M2 {name} targets at {budget}R")
    return {name: len(ex.compound) for name, ex in examples.items()}


def audit(exp):
    freeze = read_json(exp.frozen / "SELECTION_FREEZE.json")
    manifest_file = exp.frozen / "STRICT_SELECTED_MANIFEST.csv"
    manifest_hash = sha256(manifest_file)
    if freeze["version"] != VERSION or not freeze["selection_frozen"] or freeze["test_loaded"]:
        raise RuntimeError("Archived experiment has incompatible freeze metadata")
    if freeze["manifest_sha256"] != manifest_hash:
        raise RuntimeError("Archived selection manifest hash mismatch")
    build = inspect.getsource(exp.legacy.build_targets)
    teacher = inspect.getsource(exp.legacy.BASE.LEGACY.EFFECT.fit_encoder)
    if "EFFECT.fit_encoder" not in build or "CrossFitEffectNet" not in teacher:
        raise RuntimeError("Inspect historical M2: its source differs from the IMR implementation")
    if any(name in build.lower() for name in ("rceb", "simplex", "covariance", "fit_cfra")):
        raise RuntimeError("Inspect historical M2: it may include ensemble components")
    manifest = read_csv(manifest_file)
    references = read_json(exp.frozen / "TARGET_REFERENCES.json")
    counts = {
        str(b): check_archived_targets(exp, b, exp.examples(("train", "valid"), b), manifest, references)
        for b in BUDGETS
    }
    exp.output.mkdir(parents=True, exist_ok=True)
    write_json(exp.output / "INPUT_AUDIT.json", {
        "status": "PASS", "version": VERSION, "frozen_manifest_sha256": manifest_hash,
        "official_split_sha256": sha256(exp.lock), "train_valid_counts": counts,
        "historical_m2_role": "single IMR MLP per compound fold, mean per selected view, plus residual",
        "historical_target_sha256": {b: item["sha256"] for b, item in references.items()},
        "m2_target_builder_source": inspect.getfile(exp.legacy.build_targets),
        "m2_teacher_source": inspect.getfile(exp.legacy.BASE.LEGACY.EFFECT.fit_encoder),
        "test_profiles_used": False,
    })


def stable_seed(exp, master, label):
    return int(exp.legacy.BASE.LEGACY.stable_int(master, label) % (2**32 - 1))


def flatten(views):
    return views.reshape(-1, views.shape[-1])


def pca_basis(train, valid_x, valid_y):
    x = np.array(train, dtype=np.float64, copy=True)
    mean = x.mean(axis=0)
    x -= mean
    _, vectors = np.linalg.eigh(x.T @ x)
    vectors = vectors[:, ::-1].copy()
    x_val = (valid_x - mean) @ vectors
    y_val = (valid_y - mean) @ vectors
    loss = np.cumsum((x_val * (x_val - 2.0 * y_val)).sum(axis=0))
    rank = min(RANKS, key=lambda r: (float(loss[r - 1]), r))
    return mean, vectors[:, :rank], rank


def source_models(exp, b, fold, train, valid, fit_indices, evaluation, eb, calibration, device):
    fit_views = train.views[fit_indices]
    train_x = flatten(fit_views)
    train_y = flatten(np.roll(fit_views, -1, axis=1))
    validation_x = flatten(valid.views)
    validation_y = flatten(np.roll(valid.views, -1, axis=1))
    eval_x = flatten(evaluation)
    if fold == "validation":
        seed = stable_seed(exp, 3407, f"{VERSION}|teacher|b{b}|validation")
    else:
        seed = stable_seed(exp, 3407, f"{VERSION}|teacher|b{b}|fold{fold}")
    effect = exp.legacy.BASE.LEGACY.EFFECT
    imr, center, scale, imr_mse, imr_epoch = fit_teacher(
        effect, train_x, train_y, validation_x, validation_y, seed, SETTINGS, device
    )
    imr_val = predict_teacher(imr, center, scale, validation_x, SETTINGS.batch_size, device)
    imr_eval = predict_teacher(imr, center, scale, eval_x, SETTINGS.batch_size, device)
    lso_val, lso_eval = imr_val, imr_eval
    lso_mse, lso_epoch = imr_mse, imr_epoch
    if b > 2:
        other_plates = (fit_views.sum(axis=1, keepdims=True) - fit_views) / np.float32(b - 1)
        lso, center, scale, lso_mse, lso_epoch = fit_teacher(
            effect, train_x, flatten(other_plates), validation_x, validation_y, seed, SETTINGS, device
        )
        lso_val = predict_teacher(lso, center, scale, validation_x, SETTINGS.batch_size, device)
        lso_eval = predict_teacher(lso, center, scale, eval_x, SETTINGS.batch_size, device)

    rows = eb.Rows(
        "BBBC047", "CP", "train", np.repeat(train.compound[fit_indices], b),
        np.repeat(train.dose[fit_indices], b), np.asarray(train.plates)[fit_indices].reshape(-1), train_x,
    )
    shrinkage, _ = eb.fit_rceb(rows, RIDGE)
    eb_val = eb.rceb_predict(shrinkage, validation_x, 1)
    eb_eval = eb.rceb_predict(shrinkage, eval_x, 1)
    mean, vectors, rank = pca_basis(train_x, validation_x, validation_y)
    pca_eval = (mean + ((eval_x - mean) @ vectors) @ vectors.T).astype(np.float32)

    candidates_val = np.stack((imr_val, lso_val, eb_val), axis=1)
    weights = calibration.simplex_mse_weights(candidates_val, validation_y)
    score = np.stack((imr_eval, lso_eval, eb_eval), axis=1)
    if fold == "validation":
        # Keep the recipient validation compound out of its own weight fit.
        valid_fold = exp.legacy.BASE.LEGACY.fold_assignment(valid.compound.tolist())
        valid_folds = np.repeat([valid_fold[str(compound)] for compound in valid.compound], b)
        reca_eval = np.empty_like(eb_eval)
        validation_weights = []
        for held in range(exp.legacy.FOLDS):
            is_held = valid_folds == held
            weight = calibration.simplex_mse_weights(candidates_val[~is_held], validation_y[~is_held])
            reca_eval[is_held] = np.einsum("nkd,k->nd", score[is_held], weight, optimize=True)
            validation_weights.append(weight.tolist())
    else:
        reca_eval = np.einsum("nkd,k->nd", score, weights, optimize=True).astype(np.float32)
        validation_weights = []

    def aggregate(p):
        return p.reshape(len(evaluation), b, p.shape[-1]).mean(axis=1).astype(np.float32)

    outputs = {key: aggregate(value) for key, value in (
        ("imr_reproduced", imr_eval), ("eb", eb_eval), ("pca", pca_eval), ("reca", reca_eval),
    )}
    ledger = {
        "budget": b, "fold": fold, "fit_compounds": int(len(fit_indices)), "generated_compounds": int(len(evaluation)),
        "weights_imr_lso_eb": weights.tolist(), "crossfit_weights_on_valid": validation_weights, "pca_rank": rank,
        "imr_valid_mse": imr_mse, "imr_epoch": imr_epoch, "lso_valid_mse": lso_mse, "lso_epoch": lso_epoch,
    }
    return outputs, ledger


def targets(exp, budget):
    if read_json(exp.output / "INPUT_AUDIT.json")["status"] != "PASS":
        raise RuntimeError("Input audit is required before constructing targets")
    directory = exp.directory(budget)
    if (directory / "TARGETS_READY.json").exists():
        return
    device = torch.device("cuda")
    eb = load_module("covariance_eb", exp.support / "analysis/repeat_calibration/run_rceb_screen.py")
    calibration = load_module("reca_simplex", exp.support / "analysis/repeat_calibration/run_validation_calibrated_ensemble.py")
    examples = exp.examples(("train", "valid"), budget)
    train, valid = examples["train"], examples["valid"]
    assignment = exp.legacy.BASE.LEGACY.fold_assignment(train.compound.tolist())
    train_fold = np.asarray([assignment[str(name)] for name in train.compound])
    train_results = {method: np.empty_like(train.raw) for method in ("imr_reproduced", "eb", "pca", "reca")}
    ledger = []
    with np.load(exp.reference(budget), allow_pickle=False) as historical:
        output = {name: historical[name] for name in historical.files}
    for fold in (*range(exp.legacy.FOLDS), "validation"):
        trace = directory / f"source_fold_{fold}.npz"
        held = np.flatnonzero(train_fold == fold) if fold != "validation" else np.arange(len(valid.compound))
        fit = np.flatnonzero(train_fold != fold) if fold != "validation" else np.arange(len(train.compound))
        evaluation = valid.views if fold == "validation" else train.views[held]
        if trace.exists():
            with np.load(trace, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["held"], held)
                record = json.loads(saved["ledger"].item())
                values = {method: saved[method] for method in train_results}
        else:
            values, record = source_models(exp, budget, fold, train, valid, fit, evaluation, eb, calibration, device)
            write_arrays(trace, held=held, ledger=json.dumps(record), **values)
        print(json.dumps(record), flush=True)
        ledger.append(record)
        if fold == "validation":
            output.update({f"{method}_valid": value for method, value in values.items()})
        else:
            for method, value in values.items():
                train_results[method][held] = value
    output.update({f"{method}_train": value for method, value in train_results.items()})
    for name in ("train", "valid"):
        output[f"imr_{name}"] = output.pop(f"cfra_{name}")
    comparisons = {}
    for name in ("train", "valid"):
        reference, regenerated = output[f"imr_{name}"], output[f"imr_reproduced_{name}"]
        comparisons[name] = {"rmse": float(np.sqrt(np.mean((reference - regenerated) ** 2))),
                             "mean_pcc": float(exp.legacy.BASE.LEGACY.rowwise_corr(reference, regenerated).mean())}
    target_file = directory / "ATTRIBUTION_TARGETS.npz"
    write_arrays(target_file, **output)
    write_json(directory / "TARGETS_READY.json", {"status": "PASS", "sha256": sha256(target_file),
                 "test_profiles_used": False, "reconstructed_imr_vs_frozen": comparisons, "teacher_folds": ledger})


def fit(exp, budget):
    directory = exp.directory(budget)
    target_file = directory / "ATTRIBUTION_TARGETS.npz"
    target_audit = read_json(directory / "TARGETS_READY.json")
    if target_audit["sha256"] != sha256(target_file) or target_audit["test_profiles_used"]:
        raise RuntimeError("Attribution target freeze mismatch")
    legacy = exp.legacy
    examples = exp.examples(("train", "valid"), budget)
    inputs = exp.features(("train", "valid"))
    with np.load(target_file, allow_pickle=False) as z:
        target = {key: z[key] for key in z.files if not key.startswith("imr_reproduced_")}
    tr, va = (legacy.split(inputs[name], examples[name], target[f"raw_{name}"]) for name in ("train", "valid"))
    device = torch.device("cuda")
    events = []
    for method, (kind, decomposed) in METHODS.items():
        training = target[f"{kind}_train"]
        validation = target[f"{kind}_valid"]
        if decomposed:
            branches = (("cfra_base", training, validation),
                        ("raw_minus_cfra", target["raw_train"] - training, target["raw_valid"] - validation))
            seed_method = legacy.M2
        else:
            branches = (("raw_a", training, validation), ("raw_b", training, validation))
            seed_method = legacy.M0
        for master in SEEDS:
            for branch, train_y, valid_y in branches:
                seed = stable_seed(exp, master, f"{VERSION}|b{budget}|{seed_method}|{branch}")
                file = directory / "checkpoints" / method / str(master) / (branch + ".pt")
                audit_file = file.with_suffix(".json")
                if audit_file.exists() and file.exists():
                    event = read_json(audit_file)
                    if event["checkpoint_sha256"] != sha256(file) or event["targets_sha256"] != target_audit["sha256"]:
                        raise RuntimeError(f"Checkpoint changed: {file}")
                else:
                    file.parent.mkdir(parents=True, exist_ok=True)
                    trained, mse, epoch = fit_student(legacy, tr, va, train_y, valid_y, seed, SETTINGS, device)
                    parameter_count = sum(t.numel() for t in trained["state_dict"].values())
                    if parameter_count != legacy.BRANCH_PARAMETERS:
                        raise RuntimeError("Unexpected predictor parameter count")
                    torch.save(trained, file.with_suffix(".tmp"))
                    os.replace(file.with_suffix(".tmp"), file)
                    event = {"method": method, "budget": budget, "seed": master, "branch": branch,
                             "initialization_seed": seed, "valid_mse": mse, "best_epoch": epoch,
                             "checkpoint_sha256": sha256(file), "targets_sha256": target_audit["sha256"]}
                    write_json(audit_file, event)
                events.append(event)
                print(json.dumps(event), flush=True)
    write_json(directory / "FIT_FROZEN.json", {"status": "PASS", "test_profiles_used": False, "branches": events})


def measures(legacy, prediction, examples, controls):
    corr = legacy.BASE.LEGACY.rowwise_corr
    same = corr(prediction, examples.raw)
    foreign = corr(prediction, examples.foreign)
    squared = np.square(prediction.astype(np.float64) - examples.raw.astype(np.float64))
    return {"full_target_pcc": corr(prediction + controls, examples.raw + controls), "delta_pcc": same,
            "rmse": np.sqrt(squared.mean(axis=1)),
            "E": np.arctanh(np.clip(same, -0.999999, 0.999999)) - np.arctanh(np.clip(foreign, -0.999999, 0.999999))}


def fixed_test_audit(exp, budget, examples, controls, historical_csv):
    legacy = exp.legacy
    expected_total, expected_specificity = EXPECTED_TEST[budget]
    if (len(examples.compound), int(examples.foreign_ok.sum())) != (expected_total, expected_specificity):
        raise RuntimeError(f"Frozen test eligibility mismatch for {budget}R")
    archive = {}
    for method, name in ((legacy.M0, "Raw"), (legacy.M2, "IMR+Residual")):
        archive[name] = []
        for seed in SEEDS:
            path = exp.frozen / f"budget{budget}" / f"seed{seed}_{method}_test_predictions.npz"
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["compound"], examples.compound)
                np.testing.assert_array_equal(z["selected_plates"], np.asarray(examples.plates))
                np.testing.assert_array_equal(z["raw_k_aggregate"], examples.raw)
                scores = measures(legacy, z["prediction"], examples, controls)
            old = historical_csv[method, seed]
            for score in ("full_target_pcc", "delta_pcc", "E"):
                expect = np.asarray([float(old[str(x)][score]) for x in examples.compound])
                np.testing.assert_allclose(scores[score], expect, atol=4e-6, rtol=0, equal_nan=True)
            archive[name].append(scores)
    return archive


def bootstrap(values, seed):
    generator = np.random.default_rng(seed)
    chunks = []
    for start in range(0, 10000, 200):
        sample = generator.integers(0, len(values), size=(min(200, 10000 - start), len(values)), dtype=np.int32)
        chunks.append(values[sample].mean(axis=1))
    return np.concatenate(chunks, axis=0)


def summary(exp, budget, values):
    absolute, contrasts = [], []
    names = list(values)
    for endpoint in ENDPOINTS:
        matrix = np.column_stack([np.stack([x[endpoint] for x in values[name]]).mean(axis=0) for name in names])
        mask = np.isfinite(matrix).all(axis=1)
        matrix = matrix[mask].astype(np.float64)
        n = len(matrix)
        if n != EXPECTED_TEST[budget][int(endpoint == "E")]:
            raise RuntimeError(f"Scoring unexpectedly excluded samples from {budget}R {endpoint}")
        point = matrix.mean(axis=0)
        draws = bootstrap(matrix, stable_seed(exp, 3407, f"{VERSION}|b{budget}|attribution|{endpoint}"))
        for index, method in enumerate(names):
            low, high = np.quantile(draws[:, index], [0.025, 0.975])
            absolute.append(dict(budget=budget, method=method, metric=endpoint, mean=point[index],
                                 ci_low=low, ci_high=high, n_compounds=n))
        for method, baseline in PAIRS:
            i, j = names.index(method), names.index(baseline)
            low, high = np.quantile(draws[:, i] - draws[:, j], [0.025, 0.975])
            contrasts.append(dict(budget=budget, method=method, baseline=baseline, metric=endpoint,
                                  difference=point[i] - point[j], ci_low=low, ci_high=high, n_compounds=n))
    return absolute, contrasts


def score(exp):
    legacy = exp.legacy
    for budget in BUDGETS:
        fit_audit = read_json(exp.directory(budget) / "FIT_FROZEN.json")
        if fit_audit["status"] != "PASS" or fit_audit["test_profiles_used"]:
            raise RuntimeError("All settings must be fitted before reading test profiles")
        expected = {(m, s, b) for m, (_, res) in METHODS.items() for s in SEEDS
                    for b in (("cfra_base", "raw_minus_cfra") if res else ("raw_a", "raw_b"))}
        observed = {(x["method"], x["seed"], x["branch"]) for x in fit_audit["branches"]}
        if observed != expected or len(fit_audit["branches"]) != len(expected):
            raise RuntimeError(f"Incomplete fit freeze for {budget}R")
        for row in fit_audit["branches"]:
            path = exp.directory(budget) / "checkpoints" / row["method"] / str(row["seed"]) / (row["branch"] + ".pt")
            if sha256(path) != row["checkpoint_sha256"]:
                raise RuntimeError(f"Frozen student checkpoint changed: {path}")
    original = read_csv(exp.frozen / "TEST_PER_COMPOUND.csv")
    input_data = exp.features(("test",))["test"]
    device = torch.device("cuda")
    absolute, contrasts, baseline_audit, compound_results = [], [], [], []
    for budget in BUDGETS:
        directory = exp.directory(budget)
        examples = exp.examples(("test",), budget)["test"]
        test_input = legacy.split(input_data, examples, examples.raw)
        historical_csv = {(m, seed): {} for m in (legacy.M0, legacy.M2) for seed in SEEDS}
        for row in original:
            if int(row["budget"]) == budget:
                historical_csv[row["method"], int(row["seed"])][row["compound_id"]] = row
        archive = fixed_test_audit(exp, budget, examples, test_input.control, historical_csv)
        values = {}
        for method, (_, decomposed) in METHODS.items():
            values[method] = []
            branches = ("cfra_base", "raw_minus_cfra") if decomposed else ("raw_a", "raw_b")
            for seed in SEEDS:
                prediction = []
                for branch in branches:
                    path = directory / "checkpoints" / method / str(seed) / (branch + ".pt")
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    model = legacy.BASE.CAP.StudentWidth(*legacy.DIMS).to(device)
                    model.load_state_dict(checkpoint["state_dict"])
                    prediction.append(legacy.BASE.CAP.predict_single(model, test_input, checkpoint["stats"], SETTINGS.batch_size, device))
                combined = prediction[0] + prediction[1]
                if not decomposed:
                    combined /= 2
                scores = measures(legacy, combined, examples, test_input.control)
                values[method].append(scores)
                for index, compound in enumerate(examples.compound):
                    compound_results.append({"budget": budget, "method": method, "seed": seed, "compound_id": str(compound),
                                             **{endpoint: v[index] for endpoint, v in scores.items()}})
        for method in archive:
            for metric in ENDPOINTS:
                ref_values = np.stack([x[metric] for x in archive[method]])
                new_values = np.stack([x[metric] for x in values[method]])
                baseline_audit.append(dict(budget=budget, method=method, metric=metric, frozen_mean=float(np.nanmean(ref_values)),
                                           rerun_mean=float(np.nanmean(new_values))))
        aa, cc = summary(exp, budget, values)
        absolute.extend(aa)
        contrasts.extend(cc)
        print(f"{budget}R scored on {len(examples.compound)} matched test compounds", flush=True)
    write_csv(exp.output / "TEST_METHOD_SUMMARY.csv", absolute)
    write_csv(exp.output / "TEST_PAIRED_CONTRASTS.csv", contrasts)
    write_csv(exp.output / "TEST_PER_COMPOUND.csv", compound_results)
    write_csv(exp.output / "HISTORICAL_PREDICTION_AUDIT.csv", baseline_audit)
    write_json(exp.output / "TEST_COMPLETE.json", {"status": "PASS", "seeds": list(SEEDS), "methods": list(METHODS),
                "counts": EXPECTED_TEST, "archived_test_ids_plates_targets_and_scores_verified": True,
                "bootstrap_draws": 10000, "bootstrap_unit": "compound after seed mean", "matched_per_budget": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "targets", "fit", "score"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    args = parser.parse_args()
    if args.phase in ("targets", "fit") and args.budget is None:
        parser.error("--budget is required for targets and fit")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    exp = Experiment(args.bundle.resolve(), args.output.resolve(), args.support.resolve())
    if args.phase == "audit":
        audit(exp)
    elif args.phase == "targets":
        targets(exp, args.budget)
    elif args.phase == "fit":
        fit(exp, args.budget)
    else:
        score(exp)


if __name__ == "__main__":
    main()
