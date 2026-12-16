"""Check gene structure after removing plate-layout means, with frozen predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from fit import METHODS, device
from prepare import SEED, digest, load_json, save_json
from score import MATRIX_BOOTSTRAPS, intervals, resample, write_csv


@torch.no_grad()
def centered_gene_structure(profiles, weights, blocks, dev):
    x = torch.as_tensor(profiles, dtype=torch.float64, device=dev)
    i, j = torch.triu_indices(x.shape[-1], x.shape[-1], offset=1, device=dev).unbind()
    result, error = [], []
    for first in range(0, len(weights), 12):
        w = torch.as_tensor(weights[first:first + 12], dtype=torch.float64, device=dev)
        residual = torch.empty((len(w), *x.shape), dtype=x.dtype, device=dev)
        for block in blocks:
            wt = w[:, block]
            v = x[:, block]
            mean = torch.einsum("bn,mng->bmg", wt, v) / wt.sum(dim=1).clamp_min(1)[:, None, None]
            residual[:, :, block] = (v - mean[:, :, None]) * wt.sqrt()[:, None, :, None]
        covariance = residual.transpose(-2, -1) @ residual
        variance = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-16).sqrt()
        values = covariance[:, :, i, j] / (variance[:, :, i] * variance[:, :, j])
        error.append((values[:, :-1] - values[:, -1:]).square().mean(dim=-1).sqrt().cpu().numpy())
        values -= values.mean(dim=-1, keepdim=True)
        values /= values.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        result.append((values[:, :-1] * values[:, -1:]).sum(dim=-1).cpu().numpy())
    return {"within_layout_gene_gene_r": np.concatenate(result),
            "within_layout_gene_gene_RMSE": np.concatenate(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    data = root / "results"
    design = load_json(root / "prepared/design.json")
    scored = load_json(data / "score_complete.json")
    if digest(root / "prepared/design.json") != scored["design_sha256"]:
        raise RuntimeError("Scoring design provenance mismatch")
    index = [i for i, name in enumerate(design["feature_map"]["symbols"]) if name]
    dev = device()
    summary, artifacts = [], {}
    for budget in (1, 2):
        file = data / f"predictions_{budget}R.npz"
        artifacts[file.name] = digest(file)
        with np.load(file, allow_pickle=False) as saved:
            if tuple(saved["methods"]) != METHODS:
                raise RuntimeError("Method order drift")
            layouts = saved["layouts"]
            weights = np.vstack((np.ones(len(layouts)), resample(layouts, MATRIX_BOOTSTRAPS, SEED + 100 * budget)))
            blocks = [np.flatnonzero(layouts == label) for label in np.unique(layouts)]
            views = np.concatenate((saved["predictions"], saved["reference"][None]), axis=0)
            results = centered_gene_structure(views[:, :, index], weights, blocks, dev)
        for metric, values in results.items():
            for i, method in enumerate(METHODS):
                diff = values[:, i] - values[:, 0]
                lo, hi = intervals(diff[1:])
                summary.append({"budget": budget, "metric": metric, "method": method,
                                "estimate": values[0, i], "delta_vs_raw": diff[0],
                                "delta_ci_low": lo, "delta_ci_high": hi,
                                "n_layouts": len(blocks), "n_drugs": len(layouts)})
    write_csv(data / "within_layout_sensitivity.csv", summary)
    save_json(data / "within_layout_sensitivity.json", {
        "role": "Post-score diagnostic, frozen predictions and cohorts unchanged",
        "definition": "Within each bootstrap draw subtract a separate weighted layout mean for each gene and view before calculating the gene-gene correlation matrix.",
        "prediction_file_sha256": artifacts, "results_sha256": digest(data / "within_layout_sensitivity.csv"),
    })


if __name__ == "__main__":
    main()
