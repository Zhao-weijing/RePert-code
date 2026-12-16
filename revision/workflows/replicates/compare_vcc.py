"""Compare between-Flex and within-Flex supports on the exact same VCC reference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import stage1_run as same
from stage1_design import digest
from stage2_run import METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--within-arm", default="vcc-within-flex",
                        choices=("vcc-within-flex", "vcc-within-flex-disjoint-ntc"))
    args = parser.parse_args()
    inputs = ("vcc-between-flex-matched", args.within_arm)
    paths = [args.results / name / "per_condition.csv" for name in inputs]
    hashes = [digest(p) for p in paths]
    for path, actual in zip(paths, hashes):
        if same.json_read(path.parent / "SCORE_COMPLETE.json")["outputs"][path.name] != actual:
            raise ValueError(f"Input differs from frozen score snapshot: {path}")
    frames = [pd.read_csv(path).set_index("condition").sort_index() for path in paths]
    if not frames[0].index.equals(frames[1].index):
        raise ValueError("The Flex contrast requires the same test targets")
    for key in ("compound", "context", "dose", "reference_cluster", "foreign_count"):
        if not frames[0][key].equals(frames[1][key]):
            raise ValueError(f"Reference mismatch: {key}")
    scores = {}
    comparisons = []
    for method in METHODS:
        one = [f"1R {method}::{m}" for m in same.METRICS]
        two = [f"2R {method}::{m}" for m in same.METRICS]
        np.testing.assert_allclose(frames[0][one], frames[1][one], atol=2e-6, rtol=2e-6)
        b, w = f"{method}, two Flex groups", f"{method}, one Flex group split"
        scores[b], scores[w] = frames[0][two].to_numpy(), frames[1][two].to_numpy()
        comparisons.append((f"{method}: between Flex minus within Flex", {b: 1, w: -1}))
    r_between, r_within = "ReCA, two Flex groups", "ReCA, one Flex group split"
    raw_between, raw_within = "Raw, two Flex groups", "Raw, one Flex group split"
    comparisons.append(("ReCA minus Raw: between Flex minus within Flex",
                        {r_between: 1, raw_between: -1, r_within: -1, raw_within: 1}))
    clusters = frames[0]["compound"].to_numpy()
    result = same.paired_tables(scores, comparisons, np.ones(len(clusters), dtype=bool), clusters, "all")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "paired.csv"
    pd.DataFrame(result).to_csv(output, index=False)
    same.json_write(args.output / "SCORE_COMPLETE.json", {
        "n_test_targets": len(clusters), "fixed_reference": "Flex_3",
        "cells_per_support_profile": 20, "identical_1R_support_verified": True,
        "inputs": dict(zip(inputs, hashes)), "outputs": {output.name: digest(output)},
    })


if __name__ == "__main__":
    main()
