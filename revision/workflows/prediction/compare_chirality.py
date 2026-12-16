"""Pair the new chiral scores with the archived nonchiral scores."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

import run_fig5 as fig
from run_chirality import baseline_results, experiment, fingerprints


ENDPOINTS = (*fig.ENDPOINTS, "fisher_z")
KEYS = ["budget", "method", "seed", "compound_id"]


def read_scores(file):
    rows = pd.read_csv(file, dtype={"compound_id": str}, float_precision="round_trip")
    fisher = np.arctanh(np.clip(rows["delta_pcc"], -.999999, .999999))
    if "fisher_z" in rows:
        np.testing.assert_allclose(rows["fisher_z"], fisher, atol=1e-12, rtol=0, equal_nan=True)
    else:
        rows["fisher_z"] = fisher
    return rows.set_index(KEYS, verify_integrity=True).sort_index()[list(ENDPOINTS)]


def score_tables(before, after, budget):
    off, on = [table.loc[budget].groupby(level=["method", "compound_id"], sort=True).mean().unstack(level="method")
               for table in (before, after)]
    if len(off) != fig.EXPECTED_TEST[budget][0]:
        raise ValueError(f"Unexpected fixed test cohort at {budget}R")
    return off, on


def audit_inputs(exp, previous, cohorts):
    entries = {}
    for role, data in exp.features(("train", "valid", "test")).items():
        old = data.fingerprint.astype(np.uint8, copy=False)
        new = fingerprints(data.smiles, True, old.shape[1]).astype(np.uint8, copy=False)
        old, new = np.packbits(old, axis=1), np.packbits(new, axis=1)
        entries[role] = {
            name: ((a.tobytes(), c.tobytes()), (b.tobytes(), c.tobytes()))
            for name, a, b, c in zip(data.smiles, old, new, data.control)
        }
    summaries, selectors = [], {}
    for budget, names in cohorts.items():
        archive = previous / f"budget{budget}" / "ATTRIBUTION_TARGETS.npz"
        with np.load(archive, allow_pickle=False) as saved:
            dev = [entries[role][name] for role in ("train", "valid") for name in saved[f"{role}_compound"]]
        dev_off = {old for old, _ in dev}
        dev_on = {new for _, new in dev}
        test = [entries["test"][name] for name in names]
        old_shared = np.asarray([a in dev_off for a, _ in test])
        new_shared = np.asarray([b in dev_on for _, b in test])
        resolved = old_shared & ~new_shared
        summaries.append({
            "budget": budget, "n_test": len(test), "n_changed_fingerprints": sum(a != b for a, b in test),
            "n_identical_fp_and_control_off": int(old_shared.sum()),
            "n_identical_fp_and_control_on": int(new_shared.sum()),
            "n_old_input_overlap_resolved": int(resolved.sum()),
            "n_new_input_overlap": int((new_shared & ~old_shared).sum()),
        })
        selectors[budget] = resolved
    return summaries, selectors


def paired(exp, budget, off, on, rows, scope):
    results, contrasts = [], []
    methods = list(fig.METHODS)
    for metric in ENDPOINTS:
        a = off[metric][methods].to_numpy()[rows]
        b = on[metric][methods].to_numpy()[rows]
        mask = np.isfinite(a).all(axis=1)
        np.testing.assert_array_equal(mask, np.isfinite(b).all(axis=1))
        a, b = a[mask], b[mask]
        if scope == "all_test_compounds" and len(a) != fig.EXPECTED_TEST[budget][int(metric == "E")]:
            raise ValueError(f"Metric-specific test roster changed at {budget}R {metric}")
        if not len(a):
            continue
        delta = b - a
        seed = fig.stable_seed(exp, 3407, f"{fig.VERSION}|b{budget}|chirality|{scope}|{metric}")
        draws = fig.bootstrap(delta, seed)
        interval = np.quantile(draws, [.025, .975], axis=0)
        for i, method in enumerate(methods):
            results.append(dict(
                budget=budget, scope=scope, method=method, metric=metric, n_compounds=len(a),
                nonchiral_mean=a[:, i].mean(), chiral_mean=b[:, i].mean(), difference=delta[:, i].mean(),
                ci_low=interval[0, i], ci_high=interval[1, i]))
        if scope == "all_test_compounds":
            for method, baseline in fig.PAIRS:
                i, j = methods.index(method), methods.index(baseline)
                lo, hi = np.quantile(draws[:, i] - draws[:, j], [.025, .975])
                contrasts.append(dict(
                    budget=budget, method=method, baseline=baseline, metric=metric, n_compounds=len(a),
                    nonchiral_gap=(a[:, i] - a[:, j]).mean(), chiral_gap=(b[:, i] - b[:, j]).mean(),
                    gap_change=(delta[:, i] - delta[:, j]).mean(), ci_low=lo, ci_high=hi))
    return results, contrasts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    output = args.output
    status = fig.read_json(output / "TEST_COMPLETE.json")
    inputs = fig.read_json(output / "CHIRALITY_INPUTS.json")
    if status["status"] != "PASS" or fig.read_json(output / "NONCHIRAL_REPLAY.json")["status"] != "PASS":
        raise ValueError("Require a complete test seal and nonchiral replay")
    previous = baseline_results(args.source)
    original_file = previous / "TEST_PER_COMPOUND.csv"
    if fig.sha256(original_file) != inputs["baseline_test_per_compound_sha256"]:
        raise ValueError("Archived nonchiral scores changed after preflight")
    before, after = [read_scores(f) for f in (original_file, output / "TEST_PER_COMPOUND.csv")]
    pd.testing.assert_index_equal(before.index, after.index)
    np.testing.assert_array_equal(np.isfinite(before), np.isfinite(after))
    keys = before.index.to_frame(index=False)
    counts = keys.groupby(["budget", "method", "compound_id"])["seed"].nunique()
    if not counts.eq(len(fig.SEEDS)).all():
        raise ValueError("A test compound lacks one of the paired seeds")
    pools = {budget: score_tables(before, after, budget) for budget in fig.BUDGETS}
    exp = experiment(args.source, output, False)
    input_audit, resolved = audit_inputs(exp, previous, {b: pools[b][0].index for b in fig.BUDGETS})
    results, contrasts = [], []
    for budget, (off, on) in pools.items():
        masks = {"all_test_compounds": np.ones(len(off), dtype=bool),
                 "previously_identical_input_now_distinct": resolved[budget]}
        for scope, mask in masks.items():
            measurements, gaps = paired(exp, budget, off, on, mask, scope)
            results.extend(measurements)
            contrasts.extend(gaps)
    fig.write_csv(output / "CHIRALITY_INPUT_OVERLAP.csv", input_audit)
    fig.write_csv(output / "CHIRALITY_PAIRED.csv", results)
    fig.write_csv(output / "CHIRALITY_METHOD_CONTRASTS.csv", contrasts)
    fig.write_json(output / "CHIRALITY_COMPARISON_COMPLETE.json", {
        "status": "PASS", "test_keys_paired": len(before), "budgets": list(fig.BUDGETS), "seeds": list(fig.SEEDS),
        "reference_selection": "Archived per-budget test compounds, plates, Raw-k arrays and same-dose foreign pools",
        "bootstrap_draws": 10000, "bootstrap_unit": "compound after pairing seeds and averaging their scores",
        "change_sign": "useChirality=True minus original; negative RMSE changes indicate improvement",
        "paired_rows": len(results), "method_contrast_rows": len(contrasts),
        "score_files": {name: fig.sha256(output / name) for name in (
            "CHIRALITY_INPUT_OVERLAP.csv", "CHIRALITY_PAIRED.csv", "CHIRALITY_METHOD_CONTRASTS.csv")},
    })


if __name__ == "__main__":
    main()
