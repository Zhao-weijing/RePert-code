"""Score the Figure 2d arms on the original BBBC047 test roles."""

import csv
import hashlib
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_external_validation import assemble, load_profiles, rowwise_corr


OWN = ("Mean", "PCA", "Noise2Self", "CFRA")
NEURAL = ("FT-Transformer-5block-default", "ResNet-wide512", "TabM-native-k32", "MLP-control")
LABELS = dict(zip(OWN + NEURAL, ("Raw", "PCA", "Noise2Self", "ReCA", "FT-Transformer", "ResNet", "TabM", "MLP")))
COHORTS = {1: 3149, 2: 3124, 3: 2832}
COLUMNS = dict(pcc="r", z_same="z", E="E", RMSE="RMSE")


def verify(path, digest):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f"Unexpected historical input: {path}")
    return path


def read_arms(root, backup):
    archived = pd.read_csv(backup / "bbdf86ee761b_TEST_PER_CONDITION_METRICS.csv")
    native_file, = root.glob("individual/**/NATIVE_TEST_PER_CONDITION_METRICS.csv")
    architecture_file, = root.glob("individual/experiments/bbbc047_architecture_stress_20260920/**/TEST_PER_CONDITION_METRICS.csv")
    native = pd.read_csv(native_file)
    architecture = pd.read_csv(architecture_file)
    all_arms = pd.concat([archived[archived.method.isin(OWN)],
                          native[native.method.isin(NEURAL)],
                          architecture[architecture.method == "MLP-control"]], ignore_index=True)
    if all_arms.duplicated(["budget", "method", "condition_id"]).any():
        raise ValueError("Duplicate frozen condition")
    metrics = root / "published/figure_2/figure2_panelE.csv"
    published = pd.read_csv(metrics)
    for (budget, method), group in all_arms.groupby(["budget", "method"]):
        public_label = LABELS[method] if method in NEURAL else method
        public = published[(published.budget == budget) & (published.method == public_label)]
        if len(public) != 1:
            raise ValueError(f"Could not identify published Figure 2d arm: {budget}, {method}")
        expected = public.point.item()
        actual = group.groupby("compound_id").E.mean()
        if len(actual) != COHORTS[budget] or abs(actual.mean() - expected) > 2e-8:
            raise ValueError(f"Wrong frozen arm at budget {budget}, {method}: {len(actual)}, {actual.mean()}, {expected}")
    return all_arms


def add_rmse(group, profiles, roles, prediction_path):
    support, held, compounds, _, conditions, _ = assemble(roles, profiles, foreign=False)
    with np.load(prediction_path, allow_pickle=False) as frozen:
        if not np.array_equal(frozen["condition"], conditions) or not np.array_equal(frozen["compound"], compounds):
            raise ValueError(f"Condition order in {prediction_path.name} differs from frozen allocation")
        for method in OWN:
            frozen_prediction = np.asarray(frozen[method], dtype=np.float64)
            if method == "Mean" and not np.array_equal(frozen_prediction, support):
                raise ValueError("Original support mean did not reproduce")
            part = group[group.method == method].set_index("condition_id").loc[conditions]
            r = rowwise_corr(frozen_prediction, held)
            if np.max(np.abs(r - part.pcc.to_numpy())) > 2e-7:
                raise ValueError(f"Frozen vector identity check failed for {prediction_path.name}, {method}")
            rmse = np.sqrt(np.mean((frozen_prediction - held) ** 2, axis=1))
            mask = group.method == method
            group.loc[mask, "RMSE"] = group.loc[mask, "condition_id"].map(dict(zip(conditions, rmse)))


def summarize(group, budget):
    rows = []
    for key, metric in COLUMNS.items():
        matrix = group.pivot(index="compound_id", columns="method", values=key).dropna(axis=1, how="all")
        if not len(matrix.columns):
            continue
        if matrix.isna().any().any() or len(matrix) != COHORTS[budget]:
            raise ValueError(f"Nonidentical compound cohorts for {key}, {budget}R")
        names = list(matrix.columns)
        values = matrix.to_numpy()
        rng = np.random.default_rng(20261203)
        n = len(matrix)
        draws = []
        for _ in range(100):
            indices = rng.integers(n, size=(100, n), dtype=np.int32)
            offset = np.arange(100, dtype=np.int32)[:, None] * n
            counts = np.bincount((indices + offset).ravel(), minlength=100*n).reshape(100, n)
            draws.append(counts @ values / n)
        draws = np.vstack(draws)
        means = values.mean(axis=0)
        pairs = [(i, None) for i in range(len(names))] + list(combinations(range(len(names)), 2))
        for i, j in pairs:
            if j is not None and names[j] == "CFRA":
                i, j = j, i
            point, scores = (means[i], draws[:, i]) if j is None else (means[i] - means[j], draws[:, i] - draws[:, j])
            lo, hi = np.quantile(scores, [.025, .975])
            rows.append(("2d", f"BBBC047 CP frozen eight-arm comparison {budget}R", metric,
                         LABELS[names[i]], "absolute" if j is None else LABELS[names[j]],
                         n, "mean", point, lo, hi))
    return rows


def main(root, backup, profiles_path, out):
    data = read_arms(root, backup)
    data["RMSE"] = np.nan
    roles_file = verify(backup / "d72229c2cdb0_FROZEN_ROLE_MANIFEST.csv",
                        "d72229c2cdb060306dffe7f90d8cde9c66f402a91fc1c5250781bf1e5467ace9")
    with roles_file.open(newline="", encoding="utf-8") as handle:
        roles = [row for row in csv.DictReader(handle) if row["split"] == "test" and row["foreign_ok"] == "True"]
    profiles = load_profiles(profiles_path, "test")
    rows, per_compound = [], []
    for budget, original in data.groupby("budget"):
        group = original.copy()
        methods = {m: set(g.condition_id) for m, g in group.groupby("method")}
        expected = methods["Mean"]
        selected_roles = [row for row in roles if int(row["budget"]) == budget]
        if set(methods) != set(OWN + NEURAL) or any(v != expected for v in methods.values()):
            raise ValueError(f"Unequal test conditions among methods, {budget}R")
        if len(selected_roles) != len(expected) or set(r["condition_id"] for r in selected_roles) != expected:
            raise ValueError(f"Unexpected original roles for {budget}R")
        prediction_paths = list(backup.glob(f"*_budget{budget}_TEST_PREDICTIONS.npz"))
        if prediction_paths:
            prediction_path, = prediction_paths
            add_rmse(group, profiles, selected_roles, prediction_path)
        reduced = group.groupby(["method", "compound_id"], as_index=False)[list(COLUMNS)].mean()
        rows.extend(summarize(reduced, budget))
        reduced.insert(0, "budget", budget)
        per_compound.append(reduced)
        print(f"Figure 2d {budget}R: {len(expected)} conditions; frozen RMSE arms {sum(reduced.groupby('method').RMSE.count() > 0)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["panel","setting","metric","arm","comparator","n","statistic","point","lo","hi"]
                 ).to_csv(out / "fig2d_frozen_arms_metrics.csv", index=False)
    pd.concat(per_compound).rename(columns=COLUMNS).to_csv(out / "fig2d_frozen_arms_per_compound.csv", index=False)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
