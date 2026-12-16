"""Choose the IMR share on validation and score the frozen choices."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np
import torch

import run_fig5 as fig
from run_chirality import baseline_results, experiment
from run_weights import ALPHA, ARMS, MIX_KEYS, MODES, checkpoint_root, fit_directory, seed_for, setup_runtime


METRICS = (*fig.ENDPOINTS, "fisher_z")
ANCHORS = ("Raw", "ReCA+Residual", "IMR+Residual")


def split_examples(exp, stage, budget):
    if stage == "test":
        return exp.examples(("test",), budget)["test"]
    base = exp.legacy.BASE
    rows = base.load_rows(exp.rows, ("valid",))
    base.assert_lock(rows, exp.lock)
    return exp.legacy.select_examples(rows["valid"], budget, "valid", True)


def stage_path(output, stage, mode, budget):
    return output / stage / mode / f"budget{budget}.npz"


def method_prediction(exp, source, chiral, output, mode, budget, method, seed, sample, protocol):
    directory = checkpoint_root(source, chiral, output, mode, budget, method, seed)
    target = protocol["targets"][str(budget)]
    target_hash = target["sha256"] if method in MIX_KEYS else target["archive_sha256"]
    branch_tags = ("raw_a", "raw_b") if method == "Raw" else ("cfra_base", "raw_minus_cfra")
    outputs = []
    for branch in branch_tags:
        file = directory / "checkpoints" / method / str(seed) / (branch + ".pt")
        artifact = fig.read_json(file.with_suffix(".json"))
        if (artifact["initialization_seed"] != seed_for(exp, budget, seed, method, branch)
                or artifact["targets_sha256"] != target_hash or artifact["checkpoint_sha256"] != fig.sha256(file)):
            raise ValueError(f"Checkpoint, seed or target changed for {file}")
        checkpoint = torch.load(file, weights_only=False, map_location="cpu")
        model = exp.legacy.BASE.CAP.StudentWidth(*exp.legacy.DIMS).to("cuda")
        model.load_state_dict(checkpoint["state_dict"])
        prediction = exp.legacy.BASE.CAP.predict_single(
            model, sample, checkpoint["stats"], fig.SETTINGS.batch_size, torch.device("cuda"))
        outputs.append(prediction)
    value = outputs[0] + outputs[1]
    if method == "Raw":
        value /= 2
    return value


def stage_methods(stage, output, mode, budget):
    if stage == "validation":
        return ARMS
    seal = fig.read_json(output / "VALIDATION_SELECTION.json")
    summary = output / "VALIDATION_SUMMARY.csv"
    if (seal["status"] != "PASS" or seal["test_profiles_used"]
            or seal["validation_summary_sha256"] != fig.sha256(summary)
            or seal["protocol_sha256"] != fig.sha256(output / "WEIGHT_EXPERIMENT.json")):
        raise ValueError("Validation choices must be frozen before scoring test examples")
    selected = seal["choices"][mode][str(budget)]["method"]
    return (*ANCHORS, selected) if selected not in ANCHORS else ANCHORS


def audit_fits(output, mode, budget):
    protocol_hash = fig.sha256(output / "WEIGHT_EXPERIMENT.json")
    expected = {(m, branch) for m in MIX_KEYS for branch in ("cfra_base", "raw_minus_cfra")}
    for seed in fig.SEEDS:
        worker = fit_directory(output, mode, budget, seed)
        config = fig.read_json(worker / "CONFIG.json")
        if config != {"mode": mode, "budget": budget, "seed": seed, "protocol_sha256": protocol_hash}:
            raise ValueError(f"Unexpected fit configuration for {worker}")
        frozen = fig.read_json(worker / f"budget{budget}" / "FIT_FROZEN.json")
        seen = {(e["method"], e["branch"]) for e in frozen["branches"] if e["seed"] == seed}
        if frozen["status"] != "PASS" or frozen["test_profiles_used"] or seen != expected:
            raise ValueError(f"Missing or unsealed checkpoints for {worker}")


def score_group(source, chiral, output, stage, mode, budget):
    methods = stage_methods(stage, output, mode, budget)
    protocol = fig.read_json(output / "WEIGHT_EXPERIMENT.json")
    audit_fits(output, mode, budget)
    exp = experiment(source, output, mode == "on")
    role = "valid" if stage == "validation" else "test"
    examples = split_examples(exp, stage, budget)
    sample = exp.legacy.split(exp.features((role,))[role], examples, examples.raw)
    if stage == "test":
        archived = {(m, seed): {} for m in (exp.legacy.M0, exp.legacy.M2) for seed in fig.SEEDS}
        for row in fig.read_csv(exp.frozen / "TEST_PER_COMPOUND.csv"):
            if int(row["budget"]) == budget:
                archived[row["method"], int(row["seed"])][row["compound_id"]] = row
        fig.fixed_test_audit(exp, budget, examples, sample.control, archived)
    else:
        archive_file = output / "prepared" / f"budget{budget}" / "ATTRIBUTION_TARGETS.npz"
        with np.load(archive_file, allow_pickle=False) as archive:
            np.testing.assert_array_equal(examples.compound, archive["valid_compound"])
            np.testing.assert_array_equal(examples.raw, archive["raw_valid"])
    scores = []
    for method in methods:
        repeated = []
        for seed in fig.SEEDS:
            query = method_prediction(exp, source, chiral, output, mode, budget, method, seed, sample, protocol)
            record = fig.measures(exp.legacy, query, examples, sample.control)
            record["fisher_z"] = np.arctanh(np.clip(record["delta_pcc"], -.999999, .999999))
            repeated.append(np.column_stack([record[m] for m in METRICS]))
        scores.append(repeated)
    destination = stage_path(output, stage, mode, budget)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_arrays(destination, methods=np.asarray(methods), seeds=np.asarray(fig.SEEDS),
                     compound=examples.compound, foreign_ok=examples.foreign_ok, scores=np.asarray(scores),
                     raw_sha256=np.asarray(hashlib.sha256(examples.raw.tobytes()).hexdigest()),
                     plates=np.asarray(examples.plates))
    print(f"{stage} {mode} {budget}R: {len(methods)} methods, {len(examples.compound)} compounds", flush=True)


def check_anchors(source, chiral, mode, budget, rows):
    directory = baseline_results(source) if mode == "off" else chiral
    old = {(r["method"], r["metric"]): float(r["mean"])
           for r in fig.read_csv(directory / "TEST_METHOD_SUMMARY.csv") if int(r["budget"]) == budget}
    for row in rows:
        key = row["method"], row["metric"]
        if row["method"] in ANCHORS and key in old:
            np.testing.assert_allclose(row["mean"], old[key], atol=2e-7, rtol=0)


def collect(source, chiral, output, stage):
    exp = experiment(source, output, False)
    summary, contrasts = [], []
    reference = {}
    choices = {mode: {} for mode in MODES}
    for mode in MODES:
        for budget in fig.BUDGETS:
            file = stage_path(output, stage, mode, budget)
            with np.load(file, allow_pickle=False) as archive:
                methods = list(archive["methods"])
                compound, plates, foreign_ok = archive["compound"], archive["plates"], archive["foreign_ok"]
                signature = (compound, plates, foreign_ok, archive["raw_sha256"])
                if mode == MODES[0]:
                    reference[budget] = signature
                else:
                    for x, y in zip(reference[budget], signature):
                        np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(archive["seeds"], fig.SEEDS)
                if methods != list(stage_methods(stage, output, mode, budget)):
                    raise ValueError(f"Unexpected methods in {file}")
                data = archive["scores"].mean(axis=1)
            subset = []
            for index, metric in enumerate(METRICS):
                matrix = data[:, :, index].T
                eligible = foreign_ok if metric == "E" else np.ones(len(compound), dtype=bool)
                np.testing.assert_array_equal(np.isfinite(matrix).all(axis=1), eligible)
                values = matrix[eligible]
                if stage == "test" and len(values) != fig.EXPECTED_TEST[budget][int(metric == "E")]:
                    raise ValueError("Test score coverage changed")
                rng = fig.stable_seed(exp, 3407, f"{fig.VERSION}|{stage}|{mode}|b{budget}|imr-weight|{metric}")
                bootstrap = fig.bootstrap(values, rng)
                mean = values.mean(axis=0)
                low, high = np.quantile(bootstrap, [.025, .975], axis=0)
                for i, method in enumerate(methods):
                    subset.append(dict(mode=mode, budget=budget, method=method, alpha=ALPHA.get(method, ""),
                                       metric=metric, mean=mean[i], ci_low=low[i], ci_high=high[i],
                                       n_compounds=len(values)))
                    for base in ANCHORS[1:]:
                        j = methods.index(base)
                        if i == j:
                            continue
                        delta = bootstrap[:, i] - bootstrap[:, j]
                        lower, upper = np.quantile(delta, [.025, .975])
                        contrasts.append(dict(mode=mode, budget=budget, method=method, baseline=base,
                                              alpha=ALPHA.get(method, ""), metric=metric, difference=mean[i] - mean[j],
                                              ci_low=lower, ci_high=upper, n_compounds=len(values)))
            if stage == "validation":
                preferred = min((row for row in subset if row["metric"] == "rmse" and row["method"] in ALPHA),
                                key=lambda row: (row["mean"], row["alpha"]))
                choices[mode][str(budget)] = {k: preferred[k] for k in ("method", "alpha", "mean")}
            else:
                check_anchors(source, chiral, mode, budget, subset)
            summary.extend(subset)
    results = output / f"{stage.upper()}_SUMMARY.csv"
    paired = output / f"{stage.upper()}_PAIRED.csv"
    fig.write_csv(results, summary)
    fig.write_csv(paired, contrasts)
    if stage == "validation":
        fig.write_json(output / "VALIDATION_SELECTION.json", {
            "status": "PASS", "test_profiles_used": False, "criterion": "Minimum paired-cohort mean validation RMSE",
            "choices": choices, "validation_summary_sha256": fig.sha256(results),
            "protocol_sha256": fig.sha256(output / "WEIGHT_EXPERIMENT.json"),
        })
    else:
        fig.write_json(output / "WEIGHT_TEST_COMPLETE.json", {
            "status": "PASS", "archived_anchor_scores_reproduced": True, "test_scope": "Previously scored Fig. 5 split",
            "validation_selection_sha256": fig.sha256(output / "VALIDATION_SELECTION.json"),
            "test_summary_sha256": fig.sha256(results), "test_paired_sha256": fig.sha256(paired),
            "bootstrap_draws": 10000, "bootstrap_unit": "condition after seed mean",
        })


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("score", "collect"))
    p.add_argument("stage", choices=("validation", "test"))
    p.add_argument("source", type=Path)
    p.add_argument("chiral", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--budget", type=int, choices=fig.BUDGETS)
    args = p.parse_args()
    setup_runtime()
    source, chiral, output = args.source.resolve(), args.chiral.resolve(), args.output.resolve()
    if args.phase == "score":
        if args.mode is None or args.budget is None:
            p.error("--mode and --budget are required for scoring")
        score_group(source, chiral, output, args.stage, args.mode, args.budget)
    else:
        collect(source, chiral, output, args.stage)


if __name__ == "__main__":
    main()
