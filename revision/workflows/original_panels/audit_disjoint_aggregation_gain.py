#!/usr/bin/env python3
"""Fair disjoint 1-to-1 versus 2-to-2 PlateMedian-v1 audit.

For the same compounds with at least four plates, every 2-to-2 comparison
uses disjoint plate sets. The matched null preserves both plate slots and the
aggregation structure: one foreign compound supplies the two left plates and
a different foreign compound supplies the two right plates.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_and_audit_plate_median_v1 import (  # noqa: E402
    PlateRecords,
    reconstruct_plate_records,
    rowwise_pcc,
    stable_seed,
)


VERSION = "PlateMedian-v1-disjoint-aggregation-audit-2026-08-27"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cp-parquet", type=Path, required=True)
    p.add_argument("--ge-parquet", type=Path, required=True)
    p.add_argument("--cp-old-h5", type=Path, required=True)
    p.add_argument("--ge-old-h5", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--null-rounds", type=int, default=16)
    p.add_argument("--bootstrap-rounds", type=int, default=2000)
    p.add_argument("--max-quartets-per-compound", type=int, default=20)
    return p.parse_args()


def group_indices(values: list[str]) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, value in enumerate(values):
        groups[value].append(i)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}


def sample_quartets(n: int, cap: int, label: str) -> tuple[list[tuple[int, int, int, int]], int]:
    total = math.comb(n, 4)
    if total <= cap:
        return list(itertools.combinations(range(n), 4)), total
    rng = np.random.default_rng(stable_seed(f"quartets|{label}"))
    selected: set[tuple[int, int, int, int]] = set()
    while len(selected) < cap:
        selected.add(tuple(sorted(rng.choice(n, size=4, replace=False).tolist())))
    return sorted(selected), total


def scalar_pcc(left: np.ndarray, right: np.ndarray) -> float:
    return float(rowwise_pcc(left[None, :], right[None, :])[0])


def observed_scores(delta: np.ndarray, indices: list[int]) -> tuple[float, float]:
    a, b, c, d = indices
    one = rowwise_pcc(
        np.stack([delta[a], delta[a], delta[b], delta[b]]),
        np.stack([delta[c], delta[d], delta[c], delta[d]]),
    )
    two = scalar_pcc(0.5 * (delta[a] + delta[b]), 0.5 * (delta[c] + delta[d]))
    return float(np.mean(one)), two


def bootstrap_ci(values: np.ndarray, rounds: int, label: str) -> list[float]:
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(stable_seed(f"bootstrap|{label}"))
    medians = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        medians[i] = np.median(values[rng.integers(0, values.size, size=values.size)])
    return [float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))]


def audit_modality(
    modality: str,
    records: PlateRecords,
    null_rounds: int,
    bootstrap_rounds: int,
    max_quartets: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    molecule_groups = group_indices(records.smiles)
    index_by_plate_smiles = {
        (plate, smiles): i for i, (plate, smiles) in enumerate(zip(records.plates, records.smiles))
    }
    compounds_by_plate: dict[str, set[str]] = defaultdict(set)
    for plate, smiles in zip(records.plates, records.smiles):
        compounds_by_plate[plate].add(smiles)
    shared_cache: dict[tuple[str, str], list[str]] = {}

    def shared_compounds(plate_a: str, plate_b: str) -> list[str]:
        key = tuple(sorted((plate_a, plate_b)))
        if key not in shared_cache:
            shared_cache[key] = sorted(compounds_by_plate[plate_a] & compounds_by_plate[plate_b])
        return shared_cache[key]

    delta = records.target.astype(np.float32) - records.control.astype(np.float32)
    rows: list[dict[str, Any]] = []
    eligible_before_null = 0
    candidate_quartets_total = 0
    sampled_quartets_total = 0
    skipped_partitions = 0
    for smiles in sorted(molecule_groups):
        group = molecule_groups[smiles]
        if group.size < 4:
            continue
        eligible_before_null += 1
        quartets, candidate_count = sample_quartets(int(group.size), max_quartets, smiles)
        candidate_quartets_total += candidate_count
        observed_one: list[float] = []
        observed_two: list[float] = []
        null_one: list[float] = []
        null_two: list[float] = []
        valid_quartets = 0
        valid_partitions = 0
        for quartet_local in quartets:
            q = [int(group[i]) for i in quartet_local]
            quartet_had_partition = False
            for left_local, right_local in (
                ((0, 1), (2, 3)),
                ((0, 2), (1, 3)),
                ((0, 3), (1, 2)),
            ):
                left = [q[left_local[0]], q[left_local[1]]]
                right = [q[right_local[0]], q[right_local[1]]]
                left_plates = [records.plates[i] for i in left]
                right_plates = [records.plates[i] for i in right]
                left_candidates = [
                    value for value in shared_compounds(*left_plates) if value != smiles
                ]
                right_candidates = [
                    value for value in shared_compounds(*right_plates) if value != smiles
                ]
                if not left_candidates or not right_candidates:
                    skipped_partitions += 1
                    continue
                possible_distinct = any(a != b for a in left_candidates for b in right_candidates)
                if not possible_distinct:
                    skipped_partitions += 1
                    continue
                rng = np.random.default_rng(
                    stable_seed(
                        f"null|{modality}|{smiles}|{'|'.join(left_plates)}|{'|'.join(right_plates)}"
                    )
                )
                foreign_left: list[str] = []
                foreign_right: list[str] = []
                for _ in range(null_rounds):
                    for _attempt in range(128):
                        a = left_candidates[int(rng.integers(0, len(left_candidates)))]
                        b = right_candidates[int(rng.integers(0, len(right_candidates)))]
                        if a != b:
                            foreign_left.append(a)
                            foreign_right.append(b)
                            break
                    else:
                        raise RuntimeError("Failed to draw distinct foreign compounds")

                obs_one, obs_two = observed_scores(delta, left + right)
                observed_one.append(obs_one)
                observed_two.append(obs_two)
                left_a = np.asarray(
                    [index_by_plate_smiles[(left_plates[0], value)] for value in foreign_left], dtype=np.int64
                )
                left_b = np.asarray(
                    [index_by_plate_smiles[(left_plates[1], value)] for value in foreign_left], dtype=np.int64
                )
                right_a = np.asarray(
                    [index_by_plate_smiles[(right_plates[0], value)] for value in foreign_right], dtype=np.int64
                )
                right_b = np.asarray(
                    [index_by_plate_smiles[(right_plates[1], value)] for value in foreign_right], dtype=np.int64
                )
                null_cross = np.concatenate(
                    [
                        rowwise_pcc(delta[left_a], delta[right_a]),
                        rowwise_pcc(delta[left_a], delta[right_b]),
                        rowwise_pcc(delta[left_b], delta[right_a]),
                        rowwise_pcc(delta[left_b], delta[right_b]),
                    ]
                ).reshape(4, null_rounds).mean(axis=0)
                null_aggregated = rowwise_pcc(
                    0.5 * (delta[left_a] + delta[left_b]),
                    0.5 * (delta[right_a] + delta[right_b]),
                )
                null_one.extend(null_cross[np.isfinite(null_cross)].tolist())
                null_two.extend(null_aggregated[np.isfinite(null_aggregated)].tolist())
                valid_partitions += 1
                quartet_had_partition = True
            if quartet_had_partition:
                valid_quartets += 1
        sampled_quartets_total += valid_quartets
        if not observed_one or not null_one or not null_two:
            continue
        one_same = float(np.mean(observed_one))
        two_same = float(np.mean(observed_two))
        one_null = float(np.mean(null_one))
        two_null = float(np.mean(null_two))
        one_effect = one_same - one_null
        two_effect = two_same - two_null
        rows.append(
            {
                "modality": modality,
                "canonical_smiles": smiles,
                "n_plates": int(group.size),
                "candidate_quartet_count": candidate_count,
                "valid_quartet_count": valid_quartets,
                "valid_partition_count": valid_partitions,
                "one_to_one_same_pcc": one_same,
                "one_to_one_null_pcc": one_null,
                "one_to_one_same_minus_null": one_effect,
                "two_to_two_same_pcc": two_same,
                "two_to_two_null_pcc": two_null,
                "two_to_two_same_minus_null": two_effect,
                "aggregation_gain": two_effect - one_effect,
            }
        )

    def array(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in rows], dtype=np.float64)

    one_same = array("one_to_one_same_pcc")
    one_null = array("one_to_one_null_pcc")
    one_effect = array("one_to_one_same_minus_null")
    two_same = array("two_to_two_same_pcc")
    two_null = array("two_to_two_null_pcc")
    two_effect = array("two_to_two_same_minus_null")
    gain = array("aggregation_gain")
    summary = {
        "modality": modality,
        "eligible_nplates_ge_4_before_null": eligible_before_null,
        "analyzed_compound_count": len(rows),
        "candidate_quartet_count": candidate_quartets_total,
        "sampled_valid_quartet_count": sampled_quartets_total,
        "skipped_partition_count": skipped_partitions,
        "one_to_one": {
            "same_pcc_median": float(np.median(one_same)),
            "matched_null_pcc_median": float(np.median(one_null)),
            "same_minus_null_median": float(np.median(one_effect)),
            "same_minus_null_bootstrap_95ci": bootstrap_ci(
                one_effect, bootstrap_rounds, f"{modality}|1to1"
            ),
        },
        "two_to_two": {
            "same_pcc_median": float(np.median(two_same)),
            "matched_null_pcc_median": float(np.median(two_null)),
            "same_minus_null_median": float(np.median(two_effect)),
            "same_minus_null_bootstrap_95ci": bootstrap_ci(
                two_effect, bootstrap_rounds, f"{modality}|2to2"
            ),
        },
        "aggregation_gain": {
            "median": float(np.median(gain)),
            "bootstrap_95ci": bootstrap_ci(gain, bootstrap_rounds, f"{modality}|gain"),
            "fraction_compounds_gain_gt_0": float(np.mean(gain > 0)),
        },
    }
    return summary, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "version": VERSION,
        "parameters": {
            "null_rounds": args.null_rounds,
            "bootstrap_rounds": args.bootstrap_rounds,
            "max_quartets_per_compound": args.max_quartets_per_compound,
            "eligibility": "same compound with at least four distinct plate-level deltas",
            "two_to_two": "two disjoint plates per side; no plate shared between sides",
            "matched_null": "same four plate slots; one foreign compound per two-plate side; sides use different compounds",
        },
        "modalities": {},
    }
    all_rows: list[dict[str, Any]] = []
    for modality, parquet, old_h5 in (
        ("CP", args.cp_parquet, args.cp_old_h5),
        ("GE", args.ge_parquet, args.ge_old_h5),
    ):
        records, reconstruction = reconstruct_plate_records(modality, parquet, old_h5)
        summary, rows = audit_modality(
            modality,
            records,
            args.null_rounds,
            args.bootstrap_rounds,
            args.max_quartets_per_compound,
        )
        summary["input_reconstruction"] = reconstruction
        metrics["modalities"][modality] = summary
        all_rows.extend(rows)
    with (args.outdir / "aggregation_gain_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    write_csv(args.outdir / "per_compound_aggregation_gain.csv", all_rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
