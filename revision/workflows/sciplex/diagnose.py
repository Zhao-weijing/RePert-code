"""Diagnose a completed path B run without changing the frozen arms."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from fit import ARMS, array_file, gpu, tensor
from prepare import CELLS, H5, SEEDS, digest, read_json, write_json
from score import atomic_csv, infer, response_values, vectors, z


def macro(drugs, values):
    grouped = defaultdict(list)
    for d, v in zip(drugs, values):
        grouped[d].append(float(v))
    return float(np.mean([np.mean(entries) for entries in grouped.values()]))


def independent_bulk(assay, profile, indices):
    pointers = assay["indptr"]
    data = assay["data"]
    cols = assay["indices"]
    counts = np.zeros(int(assay.attrs["shape"][1]), dtype=np.float64)
    for row in profile:
        lo, hi = map(int, pointers[row:row + 2])
        np.add.at(counts, cols[lo:hi], data[lo:hi])
    return np.log1p(counts[indices] * 1e6 / counts.sum()).astype(np.float32)


def raw_reference_check(h5, spec, control, data):
    error = []
    for i in (0, len(data["dose_nm"]) // 2, len(data["dose_nm"]) - 1):
        raw = spec["roles"]["test"][i]
        for j, plate in enumerate(raw["plates"]):
            bulk = independent_bulk(h5["X"], raw["rows"][j], data["gene_idx"])
            baseline = independent_bulk(h5["X"], control[plate], data["gene_idx"])
            error.append(float(np.max(np.abs(baseline - data["rep_control"][i, j]))))
            error.append(float(np.max(np.abs(bulk - baseline - data["rep_delta"][i, j]))))
    if max(error) > 2e-6:
        raise RuntimeError(f"Independent test pseudobulk audit failed: {max(error)}")
    return max(error)


def repeat_reference(data):
    raw = data["rep_delta"]
    row = [vectors(raw[:, k]) for k in (0, 1)]
    match = (data["dose_nm"][:, None] == data["dose_nm"][None, :]) & (data["drugs"][:, None] != data["drugs"][None, :])
    match &= np.all(data["plates"][:, None, :] == data["plates"][None, :, :], axis=2)
    pcc, excess = [], []
    for k in (0, 1):
        r = row[k] @ row[1 - k].T
        pcc.append(r.diagonal())
        excess.append(z(r.diagonal()) - (z(r) * match).sum(axis=1) / match.sum(axis=1))
    return np.mean(pcc, axis=0), np.mean(excess, axis=0)


def report_row(line, role, series, sample, method, predictions):
    estimates = [response_values(x, sample) for x in predictions]
    fields = {}
    y = sample["rep_delta"].mean(axis=1).astype(np.float64)
    for key in ("delta_pcc", "delta_rmse", "delta_mse", "full_pcc", "specificity_E"):
        fields[key] = macro(series, np.mean([r[key] for r in estimates], axis=0))
    fields["prediction_energy"] = macro(series, np.mean([np.mean(p * p, axis=1) for p in predictions], axis=0))
    fields["twice_alignment"] = macro(series, 2 * np.mean([np.mean(p * y, axis=1) for p in predictions], axis=0))
    fields["target_energy"] = macro(series, np.mean(y * y, axis=1))
    if abs(fields["delta_mse"] - (fields["prediction_energy"] - fields["twice_alignment"] + fields["target_energy"])) > 1e-8:
        raise RuntimeError("Squared error decomposition failed")
    return {"line": line, "role": role, "arm": method, **fields}


def dose_rows(test, recorded, line):
    result = []
    for method, traces in zip(ARMS, recorded):
        for dose in sorted(set(test["dose_nm"])):
            is_dose = test["dose_nm"] == dose
            data = [response_values(y.sum(axis=1), test) for y in traces]
            for metric in ("delta_pcc", "delta_rmse", "specificity_E"):
                values = np.mean([v[metric] for v in data], axis=0)
                result.append({"line": line, "arm": method, "dose_nm": int(dose),
                               "metric": metric, "estimate": macro(test["drugs"][is_dose], values[is_dose]),
                               "n_drugs": int(is_dose.sum())})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root, dev = args.root, gpu()
    design = read_json(root / "prepared" / "design.json")
    summary, doses, confirmation = [], [], {}
    with h5py.File(root / "inputs" / H5, "r") as h5:
        for line in CELLS:
            datasets = root / "prepared" / line
            train, valid, test = (array_file(datasets / (r + ".npz")) for r in ("train", "valid", "test"))
            verification = raw_reference_check(h5, design["cells"][line], design["controls"], test)
            ref_pcc, ref_e = repeat_reference(test)
            confirmation[line] = {
                "n_direct_bulk_comparisons": 12, "max_direct_bulk_difference": verification,
                "same_drug_between_ref_reps_Pearson_r": macro(test["drugs"], ref_pcc),
                "same_drug_between_ref_reps_E_matched_plate_pair": macro(test["drugs"], ref_e),
            }
            repeated = array_file(root / "results" / f"predictions_{line}.npz")["heads"]
            train_delta = train["rep_delta"].mean(axis=1).astype(np.float64)
            means = {dose: train_delta[train["dose_nm"] == dose].mean(axis=0) for dose in set(train["dose_nm"])}
            panel = tensor(train["native"][train["native_cond"] == -1], dev)
            for role, data in (("valid", valid), ("test", test)):
                doses_in = data["dose_nm"]
                raw = np.zeros_like(data["rep_delta"][:, 0], dtype=np.float64)
                prior = np.stack([means[d] for d in doses_in])
                for label, output in (("Zero-response", raw), ("Train-dose-mean", prior)):
                    summary.append(report_row(line, role, data["drugs"], data, label, [output]))
                for i, arm in enumerate(ARMS):
                    if role == "test":
                        out = repeated[i]
                    else:
                        out = [infer(root / "fit" / line / str(seed) / (arm + ".pt"), data, panel, dev) for seed in SEEDS]
                    predictions = [v.sum(axis=1).astype(np.float64) for v in out]
                    summary.append(report_row(line, role, data["drugs"], data, arm, predictions))
            doses.extend(dose_rows(test, repeated, line))
    original = list(summary)
    for role in ("valid", "test"):
        for method in ("Zero-response", "Train-dose-mean", *ARMS):
            rr = [r for r in original if r["role"] == role and r["arm"] == method]
            summary.append({"line": "cell_line_macro", "role": role, "arm": method,
                            **{f: float(np.mean([r[f] for r in rr])) for f in rr[0] if f not in ("line", "role", "arm")}})
    out = root / "results"
    atomic_csv(out / "diagnostic_baselines.csv", summary)
    atomic_csv(out / "dose_metrics.csv", doses)
    write_json(out / "diagnostic_audit.json", {
        "scope": "Post-score checks. No predictions, fitted parameters or main cohort modified.",
        "reference_audit": confirmation, "score_notice_sha256": digest(out / "score_complete.json"),
        "tables_sha256": {f: digest(out / f) for f in ("diagnostic_baselines.csv", "dose_metrics.csv")},
    })
    print(confirmation)


if __name__ == "__main__":
    main()
