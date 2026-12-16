"""Replay the frozen Figure 3a GE-to-CP update on its original one-to-one reference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


COUNTS = {"original": 4023, "matched_foreign": 3538}
RESULT_FIELDS = ["panel", "setting", "metric", "arm", "comparator", "n", "statistic", "point", "lo", "hi"]
SETTINGS = {"original": "BBBC047 GE to CP original matched reference, 4,023",
            "matched_foreign": "BBBC047 GE to CP original matched foreign reference, 3,538"}
LABELS = {"p0": "P0", "correct_ge": "Correct GE", "shuffled_ge": "Shuffled GE",
          "matched_foreign_ge": "Condition-matched foreign GE"}


def validate(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Archive SHA-256 mismatch: {path}")
    return path


def archived_path(args, index, seed, role, name):
    path = args.restored / role / f"seed{seed}" / name
    return validate(path, index[seed, role, name])


def ge_profile(args, index, seed, role):
    name = "test_prediction_profile.h5"
    if args.checkpoint_replay is None or seed != 2025:
        return archived_path(args, index, seed, role, name)
    directory = args.checkpoint_replay
    receipt = json.loads((directory / "upstream_replay_audit.json").read_text())
    if (seed != 2025 or receipt["seed"] != seed or receipt["test_rows"] != 4060
            or receipt["original_profile_sha256"] != index[seed, role, name]
            or receipt["checkpoint_sha256"] != "286152c44b655dd58bf15d1134cd9d3b55872aaa889de2190a64887374202d93"
            or max(receipt["upstream_rmse"][k]["abs_error"] for k in ("cp", "ge")) > 2e-6):
        raise ValueError("Checkpoint replay provenance differs from the frozen upstream experiment")
    return validate(directory / "replayed_profile.h5", receipt["profile_sha256"])


def frozen_states(args, index, seed, device, source, weights, evidence):
    teacher_path = archived_path(args, index, seed, weights, "one_to_one_teacher_states.pt")
    prior_path = archived_path(args, index, seed, weights, "c0_train_only.pt")
    if seed != 42:
        archived_path(args, index, seed, weights, "metrics.json")
        states, prior, normalizers, lam, frozen = source.load_states(args.restored / weights, seed, device)
        if frozen["version"] != source.O.VERSION or frozen["seed"] != seed:
            raise ValueError("Unexpected archived posterior version or seed")
        return states, prior, normalizers, lam

    # The final 42 update records the same frozen posterior coefficient and source version.
    frozen = json.loads(archived_path(args, index, seed, evidence, "metrics.json").read_text(encoding="utf-8"))
    if frozen["version"] != source.VERSION or frozen["frozen_cp_version"] != source.O.VERSION or frozen["seed"] != seed:
        raise ValueError("Unexpected final 42 coefficient provenance")
    states = []
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
    for record in teacher["teacher_states"]:
        model = source.C.BASE.CrossFitEffectNet(source.C.CP_DIM, 256, 32).to(device)
        model.load_state_dict(record["state_dict"])
        states.append(source.B.TeacherState(model, np.asarray(record["mean"], dtype=np.float32),
                                            np.asarray(record["scale"], dtype=np.float32)))
    prior_data = torch.load(prior_path, map_location="cpu", weights_only=False)
    prior = source.C.Student().to(device)
    prior.load_state_dict(prior_data["state_dict"])
    return states, prior, prior_data["stats"], float(frozen["frozen_cp_lambda"])


def score(source, rows, reference, predictions, score_path, cohort):
    base = source.C.BASE
    archived = pd.read_csv(score_path)
    output = []
    errors = {}
    expected_columns = ["model_z", "model_excess_z", "null_z", "replicate_z", "replicate_excess_z"]
    for method, response in predictions.items():
        scored = pd.DataFrame.from_dict(base.method_stats(response, reference, rows), orient="index").sort_index()
        expected = archived.loc[archived.method == method].set_index("canonical_smiles").sort_index()
        if len(expected) != COUNTS[cohort] or not expected.index.equals(scored.index):
            raise ValueError(f"Historical cohort differs for {cohort}/{method}")
        for field in ("support_row", "n_plates", "null_draw_count", "used_holdout_plates"):
            if not np.array_equal(scored[field], expected[field]):
                raise ValueError(f"Historical {field} differs for {cohort}/{method}")
        error = (scored[expected_columns] - expected[expected_columns]).abs().max()
        if error[["model_z", "model_excess_z"]].max() > 5e-6 or error[expected_columns[2:]].max() > 1e-9:
            raise ValueError(f"Historical scoring failed for {cohort}/{method}: {error.to_dict()}")
        held = [reference[compound]["held_rows"][0] for compound in scored.index]
        support = scored.support_row.to_numpy()
        if np.any(rows.plate[held] == rows.plate[support]):
            raise ValueError("Held and support plates intersect within a query")
        vectors = np.stack([response[row] for row in held]).astype(np.float64)
        rmse = np.sqrt(np.mean(np.square(vectors - rows.delta[held]), axis=1))
        actual_r = [base.pcc(vector, target) for vector, target in zip(vectors, rows.delta[held], strict=True)]
        errors[method] = error.to_dict()
        output.append(pd.DataFrame({"compound": scored.index, "cohort": cohort, "arm": method,
                                    "support_row": support, "held_row": held, "RMSE": rmse, "r": actual_r,
                                    "z": scored.model_z.to_numpy(), "E": scored.model_excess_z.to_numpy()}))
    return pd.concat(output, ignore_index=True), errors


def summarize(scores):
    results = []
    if scores.duplicated(["seed", "cohort", "compound", "arm"]).any():
        raise ValueError("Repeated seed, cohort, compound and arm combination")
    seed_count = scores.seed.nunique()
    for cohort, rows in scores.groupby("cohort"):
        paired = rows.groupby(["compound", "arm"])
        if (paired.seed.nunique() != seed_count).any() or (paired[["held_row", "support_row"]].nunique() != 1).any().any():
            raise ValueError(f"Seed membership or physical reference differs across seeds in {cohort}")
        values = rows.groupby(["compound", "arm"]).RMSE.mean().unstack()
        if values.isna().any().any() or len(values) != COUNTS[cohort]:
            raise ValueError(f"Unpaired compounds in {cohort}")
        pairs = [(arm, "absolute") for arm in values.columns]
        comparators = ("p0", "shuffled_ge") if cohort == "original" else ("matched_foreign_ge",)
        if "correct_ge" in values:
            pairs.extend(("correct_ge", name) for name in comparators)
        for arm, comparator in pairs:
            delta = values[arm] if comparator == "absolute" else values[arm] - values[comparator]
            data = delta.to_numpy()
            n = len(data)
            rng = np.random.default_rng(20261203)
            draws = np.concatenate([data[rng.integers(n, size=(100, n), dtype=np.int32)].mean(axis=1)
                                    for _ in range(100)])
            lo, hi = np.quantile(draws, [0.025, 0.975])
            results.append(("3a", SETTINGS[cohort], "RMSE", LABELS[arm], LABELS.get(comparator, comparator),
                            n, "mean", data.mean(), lo, hi))
    return pd.DataFrame(results, columns=RESULT_FIELDS)


def main(args):
    sys.path[:0] = [str(args.code / name) for name in ("single_repeat_expression_residual", "virtual_control_reproducibility")]
    import evaluate_1r_ge_residual as source

    with args.index.open(encoding="utf-8", newline="") as handle:
        index = {(int(row["seed"]), row["role"].removeprefix("3a GE to CP ").replace(" ", "_"), row["file"]):
                 row["file_sha256"] for row in csv.DictReader(handle)}
    genes = "original_GE-derived_predictions"
    weights = "starting_prediction_and_prior"
    evidence = "original_matched_queries_and_frozen_coefficients"
    rows = source.C.BASE.read_rows(args.rows / "test_cp_plate_rows.npz", "test")
    lock = json.loads(args.split_lock.read_text(encoding="utf-8"))
    if set(rows.groups) != set(lock["test_smiles"]) or set(rows.groups) & set(lock["train_smiles"]):
        raise ValueError("Original test compound split does not match the lock")
    pairs, _ = source.O.one_to_one_pairs(rows, "test")
    virtual = source.C.load_virtual(args.model_h5, args.rows / "molecule_aggregates.npz", args.split_lock)["test"]
    device = source.C.select_device(args.device)
    if not args.baseline_only:
        frozen = json.loads(archived_path(args, index, 42, evidence, "metrics.json").read_text(encoding="utf-8"))
        beta = float(frozen["common_beta_override"])
        if frozen["version"] != source.VERSION or beta != float(frozen["selected_beta"]) or beta != 0.3:
            raise ValueError("Original common validation coefficient could not be verified")
        stats = source.cp_normalization(args.model_h5, args.split_lock)
        cp_target = dict(zip(virtual.smiles, virtual.delta, strict=True))
        metadata = source.ge_metadata(args.model_h5, args.rows / "test_ge_plate_rows.npz", pairs.smiles)
    all_scores = []
    checks = []
    for seed in args.seeds:
        states, prior_model, normalizers, lam = frozen_states(args, index, seed, device, source, weights, evidence)
        teacher = source.teacher_prediction(states, pairs, 256, device)
        prior = source.C.predict_student(prior_model, virtual, normalizers, 256, device)
        prior_array = np.stack([prior[compound] for compound in pairs.smiles])
        p0 = ((1.0 - lam) * teacher + lam * prior_array).astype(np.float32)
        predictions = {"p0": dict(zip(pairs.held_rows.tolist(), p0, strict=True))}
        reference = source.O.selected_reference_stats(rows, pairs, 32, seed)
        references = {"original": reference}
        matched_foreign = {}
        if not args.baseline_only:
            g = source.load_g(ge_profile(args, index, seed, genes), pairs.smiles, stats, cp_target)
            original_p0, residual = source.p0_and_residual(pairs, teacher, prior, g, lam)
            if not np.array_equal(p0, original_p0):
                raise ValueError("Historical starting estimate changed during update")
            shuffled = source.derangement(pairs.smiles, seed, "ge-residual-shuffled-test")
            donors, _ = source.matched_foreign(pairs, rows, metadata, seed, False)
            predictions["correct_ge"] = source.prediction_map(pairs, p0, residual, beta)
            predictions["shuffled_ge"] = source.prediction_map(pairs, p0, residual, beta, shuffled)
            matched_foreign = {**predictions, "matched_foreign_ge": source.prediction_map(pairs, p0, residual, beta, donors)}
            references["matched_foreign"] = {compound: value for compound, value in reference.items() if compound in donors}
        audit = {"seed": seed, "lambda": lam, "beta": None if args.baseline_only else beta, "cohorts": {},
                 "ge_source": "none" if args.baseline_only else
                 ("frozen checkpoint replay" if args.checkpoint_replay and seed == 2025 else "archived prediction file")}
        for cohort, ref in references.items():
            file = "per_molecule_scores.csv" if cohort == "original" else "matched_foreign_common_scores.csv"
            expected = archived_path(args, index, seed, evidence, file)
            methods = predictions if cohort == "original" else matched_foreign
            scores, errors = score(source, rows, ref, methods, expected, cohort)
            all_scores.append(scores.assign(seed=seed))
            audit["cohorts"][cohort] = errors
        print(json.dumps(audit), flush=True)
        checks.append(audit)
    result = pd.concat(all_scores, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "fig3a_forward_per_compound.csv", index=False)
    summarize(result).to_csv(args.out / "fig3a_forward_rmse.csv", index=False)
    if len(args.seeds) > 1:
        per_seed = pd.concat([summarize(block).assign(seed=seed) for seed, block in result.groupby("seed")],
                             ignore_index=True)
        per_seed.to_csv(args.out / "fig3a_forward_rmse_by_seed.csv", index=False)
    (args.out / "replay_audit.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "rows", "model-h5", "split-lock", "restored", "index", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(3407, 42, 2025), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--checkpoint-replay", type=Path)
    main(parser.parse_args())
