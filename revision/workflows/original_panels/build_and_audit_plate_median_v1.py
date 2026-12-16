#!/usr/bin/env python3
"""Build BBBC047 PlateMedian-v1 files and audit plate-level repeatability.

The script is versioned and non-destructive: it refuses to overwrite outputs.
It reconstructs the previous cosine-NN controls only for a fair audit; saved
PlateMedian-v1 model files use robust plate controls and equal plate weights.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from sklearn.metrics.pairwise import cosine_similarity


VERSION = "PlateMedian-v1-2026-08-27"
SEED = 20260827


@dataclass
class PlateRecords:
    smiles: list[str]
    plates: list[str]
    profile_count: np.ndarray
    control: np.ndarray
    target: np.ndarray
    old_nn_control: np.ndarray
    dose_values: list[list[str]]


@dataclass
class MoleculeAggregate:
    smiles: list[str]
    control: np.ndarray
    target: np.ndarray
    profile_count: np.ndarray
    plate_count: np.ndarray
    repeat_dispersion: np.ndarray
    dose_count: np.ndarray
    plate_ids: list[list[str]]
    identity_max_abs_error: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cp-parquet", type=Path, required=True)
    p.add_argument("--ge-parquet", type=Path, required=True)
    p.add_argument("--cp-old-h5", type=Path, required=True)
    p.add_argument("--ge-old-h5", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--null-rounds", type=int, default=16)
    p.add_argument("--bootstrap-rounds", type=int, default=2000)
    p.add_argument("--max-pairs-per-compound", type=int, default=200)
    return p.parse_args()


def decode(values: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in values]


def canonicalize(value: Any) -> str:
    text = str(value)
    mol = Chem.MolFromSmiles(text)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else text


def canonicalize_cached(values: pd.Series) -> pd.Series:
    unique = values.astype(str).unique().tolist()
    mapping = {value: canonicalize(value) for value in unique}
    return values.astype(str).map(mapping)


def rowwise_pcc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.einsum("ij,ij->i", ac, bc)
    den = np.sqrt(np.einsum("ij,ij->i", ac, ac) * np.einsum("ij,ij->i", bc, bc))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    valid = np.isfinite(den) & (den > 0)
    out[valid] = num[valid] / den[valid]
    return out


def stable_seed(label: str) -> int:
    digest = hashlib.blake2b(label.encode("utf-8"), digest_size=8).digest()
    return (SEED + int.from_bytes(digest, "little")) % (2**63 - 1)


def sample_pairs(n: int, cap: int, label: str) -> tuple[np.ndarray, np.ndarray, int]:
    left, right = np.triu_indices(n, k=1)
    total = int(left.size)
    if total <= cap:
        return left.astype(np.int64), right.astype(np.int64), total
    rng = np.random.default_rng(stable_seed(label))
    chosen = np.sort(rng.choice(total, size=cap, replace=False))
    return left[chosen].astype(np.int64), right[chosen].astype(np.int64), total


def feature_columns(path: Path, modality: str) -> list[str]:
    columns = pq.ParquetFile(path).schema.names
    excluded = {"SMILES", "CPD_SMILES", "Plate", "Metadata_Plate", "det_plate", "pert_dose"}
    return [column for column in columns if column not in excluded]


def prepare_frame(path: Path, modality: str) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_parquet(path)
    if modality == "CP":
        frame = frame.rename(columns={"Metadata_Plate": "Plate"})
        smiles_column = "SMILES"
    else:
        frame = frame.rename(columns={"det_plate": "Plate", "CPD_SMILES": "SMILES"})
        smiles_column = "SMILES"
    features = [
        c for c in frame.columns
        if c not in {"Plate", smiles_column, "pert_dose"} and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if len(features) != len(feature_columns(path, modality)):
        raise ValueError(f"Unexpected non-numeric feature column in {path}")
    return frame, features


def reconstruct_plate_records(
    modality: str,
    parquet_path: Path,
    old_h5_path: Path,
) -> tuple[PlateRecords, dict[str, Any]]:
    frame, features = prepare_frame(parquet_path, modality)
    plate_smiles: list[str] = []
    plate_ids: list[str] = []
    counts: list[int] = []
    plate_controls: list[np.ndarray] = []
    plate_targets: list[np.ndarray] = []
    plate_old_controls: list[np.ndarray] = []
    plate_dose_values: list[list[str]] = []
    processed_target_rows = 0
    skipped_target_rows = 0
    plates_without_control: list[str] = []
    max_target_diff = 0.0
    max_old_control_diff = 0.0
    smiles_match = True

    with h5py.File(old_h5_path, "r") as old:
        old_smiles = decode(old["canonical_smiles"][:])
        old_row = 0
        for plate, plate_frame in frame.groupby("Plate", sort=True):
            controls = plate_frame[plate_frame["SMILES"] == "DMSO"]
            targets = plate_frame[plate_frame["SMILES"] != "DMSO"].copy()
            if targets.empty:
                continue
            if controls.empty:
                skipped_target_rows += int(len(targets))
                plates_without_control.append(str(plate))
                continue
            targets["_canonical_smiles"] = canonicalize_cached(targets["SMILES"])
            ctrl_mat = controls[features].to_numpy(dtype=np.float32)
            tgt_mat = targets[features].to_numpy(dtype=np.float32)
            if not np.isfinite(ctrl_mat).all() or not np.isfinite(tgt_mat).all():
                raise ValueError(f"Non-finite values in {modality} plate {plate}")
            similarities = cosine_similarity(tgt_mat, ctrl_mat)
            old_matched_ctrl = ctrl_mat[similarities.argmax(axis=1)]
            current_smiles = targets["_canonical_smiles"].astype(str).tolist()
            stop = old_row + len(targets)
            saved_smiles = old_smiles[old_row:stop]
            saved_target = old["target"][old_row:stop].astype(np.float32, copy=False)
            saved_control = old["control"][old_row:stop].astype(np.float32, copy=False)
            smiles_match = smiles_match and current_smiles == saved_smiles
            max_target_diff = max(max_target_diff, float(np.max(np.abs(tgt_mat - saved_target))))
            max_old_control_diff = max(max_old_control_diff, float(np.max(np.abs(old_matched_ctrl - saved_control))))
            old_row = stop
            processed_target_rows += int(len(targets))

            robust_control = np.median(ctrl_mat, axis=0).astype(np.float32)
            target_positions = targets.assign(_position=np.arange(len(targets))).groupby(
                "_canonical_smiles", sort=True
            )["_position"].apply(list)
            for smiles, positions_list in target_positions.items():
                positions = np.asarray(positions_list, dtype=np.int64)
                plate_smiles.append(str(smiles))
                plate_ids.append(str(plate))
                counts.append(int(positions.size))
                plate_controls.append(robust_control)
                plate_targets.append(tgt_mat[positions].mean(axis=0, dtype=np.float64).astype(np.float32))
                plate_old_controls.append(
                    old_matched_ctrl[positions].mean(axis=0, dtype=np.float64).astype(np.float32)
                )
                plate_dose_values.append(
                    sorted({format(float(value), ".8g") for value in targets.iloc[positions]["pert_dose"]})
                )
        if old_row != old["target"].shape[0]:
            raise ValueError(f"{modality}: reconstructed {old_row} old rows, expected {old['target'].shape[0]}")

    records = PlateRecords(
        smiles=plate_smiles,
        plates=plate_ids,
        profile_count=np.asarray(counts, dtype=np.int32),
        control=np.vstack(plate_controls).astype(np.float32),
        target=np.vstack(plate_targets).astype(np.float32),
        old_nn_control=np.vstack(plate_old_controls).astype(np.float32),
        dose_values=plate_dose_values,
    )
    validation = {
        "modality": modality,
        "feature_count": len(features),
        "input_rows": int(len(frame)),
        "input_control_rows": int((frame["SMILES"] == "DMSO").sum()),
        "input_target_rows": int((frame["SMILES"] != "DMSO").sum()),
        "processed_target_rows": processed_target_rows,
        "skipped_target_rows_no_plate_control": skipped_target_rows,
        "plates_without_control": plates_without_control,
        "plate_level_pair_count": len(plate_smiles),
        "old_simmatch_smiles_exact_match": smiles_match,
        "old_simmatch_target_max_abs_diff": max_target_diff,
        "old_simmatch_control_max_abs_diff": max_old_control_diff,
        "old_simmatch_exact_reconstruction": bool(
            smiles_match and max_target_diff == 0.0 and max_old_control_diff == 0.0
        ),
    }
    return records, validation


def group_indices(values: list[str]) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, value in enumerate(values):
        groups[value].append(index)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}


def aggregate_molecules(records: PlateRecords) -> MoleculeAggregate:
    groups = group_indices(records.smiles)
    smiles_out: list[str] = []
    controls: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    profile_counts: list[int] = []
    plate_counts: list[int] = []
    dispersions: list[float] = []
    dose_counts: list[int] = []
    molecule_plate_ids: list[list[str]] = []
    max_error = 0.0
    plate_delta = records.target.astype(np.float64) - records.control.astype(np.float64)
    for smiles in sorted(groups):
        indices = groups[smiles]
        if len(set(records.plates[i] for i in indices.tolist())) != indices.size:
            raise ValueError(f"Duplicate molecule-plate record for {smiles}")
        control = records.control[indices].mean(axis=0, dtype=np.float64)
        target = records.target[indices].mean(axis=0, dtype=np.float64)
        mean_delta = plate_delta[indices].mean(axis=0, dtype=np.float64)
        control32 = control.astype(np.float32)
        target32 = target.astype(np.float32)
        identity_error = float(np.max(np.abs((target32.astype(np.float64) - control32) - mean_delta)))
        max_error = max(max_error, identity_error)
        deviation = plate_delta[indices] - mean_delta
        dispersion = float(np.sqrt(np.mean(deviation * deviation, dtype=np.float64)))
        smiles_out.append(smiles)
        controls.append(control32)
        targets.append(target32)
        profile_counts.append(int(records.profile_count[indices].sum()))
        plate_counts.append(int(indices.size))
        dispersions.append(dispersion)
        dose_counts.append(len({dose for i in indices.tolist() for dose in records.dose_values[i]}))
        molecule_plate_ids.append(sorted(records.plates[i] for i in indices.tolist()))
    return MoleculeAggregate(
        smiles=smiles_out,
        control=np.vstack(controls).astype(np.float32),
        target=np.vstack(targets).astype(np.float32),
        profile_count=np.asarray(profile_counts, dtype=np.int32),
        plate_count=np.asarray(plate_counts, dtype=np.int32),
        repeat_dispersion=np.asarray(dispersions, dtype=np.float32),
        dose_count=np.asarray(dose_counts, dtype=np.int32),
        plate_ids=molecule_plate_ids,
        identity_max_abs_error=max_error,
    )


def write_single_h5(path: Path, modality: str, aggregate: MoleculeAggregate, source: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    with h5py.File(path, "w") as h:
        h.create_dataset("canonical_smiles", data=np.asarray(aggregate.smiles, dtype="S256"))
        h.create_dataset("control", data=aggregate.control)
        h.create_dataset("target", data=aggregate.target)
        h.attrs["preprocessing_version"] = VERSION
        h.attrs["modality"] = modality
        h.attrs["source_parquet"] = str(source)
        h.attrs["control_definition"] = "feature-wise median of all same-plate DMSO profiles"
        h.attrs["target_definition"] = "within-plate target mean, then equal mean across molecule plates"
        h.attrs["delta_stored"] = False
        h.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()


def build_joint_h5(path: Path, cp: MoleculeAggregate, ge: MoleculeAggregate) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    cp_index = {smiles: i for i, smiles in enumerate(cp.smiles)}
    ge_index = {smiles: i for i, smiles in enumerate(ge.smiles)}
    common = sorted(set(cp_index) & set(ge_index))
    cp_rows = np.asarray([cp_index[s] for s in common], dtype=np.int64)
    ge_rows = np.asarray([ge_index[s] for s in common], dtype=np.int64)
    with h5py.File(path, "w") as h:
        h.create_dataset("canonical_smiles", data=np.asarray(common, dtype="S256"))
        h.create_dataset("cp_control", data=cp.control[cp_rows])
        h.create_dataset("cp_target", data=cp.target[cp_rows])
        h.create_dataset("ge_control", data=ge.control[ge_rows])
        h.create_dataset("ge_target", data=ge.target[ge_rows])
        h.create_dataset("cp_profile_count", data=cp.profile_count[cp_rows])
        h.create_dataset("ge_profile_count", data=ge.profile_count[ge_rows])
        h.create_dataset("cp_plate_count", data=cp.plate_count[cp_rows])
        h.create_dataset("ge_plate_count", data=ge.plate_count[ge_rows])
        h.create_dataset("cp_repeat_dispersion", data=cp.repeat_dispersion[cp_rows])
        h.create_dataset("ge_repeat_dispersion", data=ge.repeat_dispersion[ge_rows])
        h.attrs["preprocessing_version"] = VERSION
        h.attrs["alignment_key"] = "canonical_smiles intersection; one molecule per row"
        h.attrs["plate_weighting"] = "equal"
        h.attrs["delta_stored"] = False
        h.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    return {
        "joint_compound_count": len(common),
        "cp_only_compound_count": len(set(cp_index) - set(ge_index)),
        "ge_only_compound_count": len(set(ge_index) - set(cp_index)),
    }


def draw_foreign_index(
    pool: np.ndarray,
    anchor_smiles: str,
    forbidden_smiles: str | None,
    record_smiles: list[str],
    rng: np.random.Generator,
) -> int:
    for _ in range(64):
        index = int(pool[rng.integers(0, pool.size)])
        value = record_smiles[index]
        if value != anchor_smiles and (forbidden_smiles is None or value != forbidden_smiles):
            return index
    eligible = [
        int(index) for index in pool
        if record_smiles[int(index)] != anchor_smiles
        and (forbidden_smiles is None or record_smiles[int(index)] != forbidden_smiles)
    ]
    if not eligible:
        raise RuntimeError("No plate-matched foreign compound")
    return int(eligible[rng.integers(0, len(eligible))])


def build_repeat_specs(
    records: PlateRecords,
    null_rounds: int,
    max_pairs: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    molecule_groups = group_indices(records.smiles)
    plate_groups = group_indices(records.plates)
    specs: list[dict[str, Any]] = []
    unmatchable_pairs = 0
    candidate_pairs = 0
    retained_pairs = 0
    for smiles in sorted(molecule_groups):
        indices = molecule_groups[smiles]
        if indices.size < 2:
            continue
        left_local, right_local, total = sample_pairs(int(indices.size), max_pairs, f"plate-repeat|{smiles}")
        left = indices[left_local]
        right = indices[right_local]
        rng = np.random.default_rng(stable_seed(f"plate-null|{smiles}"))
        used_left: list[int] = []
        used_right: list[int] = []
        null_left: list[int] = []
        null_right: list[int] = []
        for a, b in zip(left.tolist(), right.tolist()):
            pair_null_left: list[int] = []
            pair_null_right: list[int] = []
            try:
                for _ in range(null_rounds):
                    foreign_a = draw_foreign_index(
                        plate_groups[records.plates[a]], smiles, None, records.smiles, rng
                    )
                    foreign_b = draw_foreign_index(
                        plate_groups[records.plates[b]], smiles, records.smiles[foreign_a], records.smiles, rng
                    )
                    pair_null_left.append(foreign_a)
                    pair_null_right.append(foreign_b)
            except RuntimeError:
                unmatchable_pairs += 1
                continue
            used_left.append(a)
            used_right.append(b)
            null_left.extend(pair_null_left)
            null_right.extend(pair_null_right)
        candidate_pairs += total
        retained_pairs += len(used_left)
        if used_left:
            specs.append({
                "smiles": smiles,
                "n_plates": int(indices.size),
                "candidate_pair_count": total,
                "same_left": np.asarray(used_left, dtype=np.int64),
                "same_right": np.asarray(used_right, dtype=np.int64),
                "null_left": np.asarray(null_left, dtype=np.int64),
                "null_right": np.asarray(null_right, dtype=np.int64),
            })
    return specs, {
        "all_molecule_count": len(molecule_groups),
        "eligible_molecule_count": len(specs),
        "candidate_pair_count": candidate_pairs,
        "retained_pair_count": retained_pairs,
        "unmatchable_pair_count": unmatchable_pairs,
        "null_rounds": null_rounds,
    }


def bootstrap_ci(values: np.ndarray, rounds: int, label: str) -> list[float]:
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(stable_seed(f"bootstrap|{label}"))
    medians = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        medians[i] = np.median(values[rng.integers(0, values.size, size=values.size)])
    return [float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))]


def evaluate_repeatability(
    modality: str,
    method: str,
    delta: np.ndarray,
    specs: list[dict[str, Any]],
    bootstrap_rounds: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    same_values: list[float] = []
    null_values: list[float] = []
    differences: list[float] = []
    for spec in specs:
        same = rowwise_pcc(delta[spec["same_left"]], delta[spec["same_right"]])
        null = rowwise_pcc(delta[spec["null_left"]], delta[spec["null_right"]])
        same = same[np.isfinite(same)]
        null = null[np.isfinite(null)]
        if not same.size or not null.size:
            continue
        same_mean = float(same.mean())
        null_mean = float(null.mean())
        difference = same_mean - null_mean
        rows.append({
            "modality": modality,
            "method": method,
            "canonical_smiles": spec["smiles"],
            "n_plates": spec["n_plates"],
            "candidate_pair_count": spec["candidate_pair_count"],
            "sampled_pair_count": int(spec["same_left"].size),
            "same_pcc": same_mean,
            "plate_matched_null_pcc": null_mean,
            "same_minus_null": difference,
        })
        same_values.append(same_mean)
        null_values.append(null_mean)
        differences.append(difference)
    same_array = np.asarray(same_values, dtype=np.float64)
    null_array = np.asarray(null_values, dtype=np.float64)
    diff_array = np.asarray(differences, dtype=np.float64)
    return {
        "modality": modality,
        "method": method,
        "eligible_molecule_count": int(diff_array.size),
        "same_pcc_median": float(np.median(same_array)),
        "plate_matched_null_pcc_median": float(np.median(null_array)),
        "same_minus_null_median": float(np.median(diff_array)),
        "same_minus_null_bootstrap_95ci": bootstrap_ci(
            diff_array, bootstrap_rounds, f"{modality}|{method}"
        ),
        "fraction_molecules_same_gt_null": float(np.mean(diff_array > 0)),
    }, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance_rows(modality: str, aggregate: MoleculeAggregate) -> list[dict[str, Any]]:
    return [
        {
            "modality": modality,
            "canonical_smiles": smiles,
            "profile_count": int(aggregate.profile_count[i]),
            "plate_count": int(aggregate.plate_count[i]),
            "dose_count": int(aggregate.dose_count[i]),
            "plate_ids": ";".join(aggregate.plate_ids[i]),
            "control_method": "same-plate feature-wise DMSO median",
            "aggregation_method": "within-plate target mean, then equal mean across plates",
        }
        for i, smiles in enumerate(aggregate.smiles)
    ]


def validate_h5(path: Path, expected_keys: set[str], unique_smiles: bool = True) -> dict[str, Any]:
    with h5py.File(path, "r") as h:
        keys = set(h.keys())
        if keys != expected_keys:
            raise ValueError(f"{path}: keys {keys}, expected {expected_keys}")
        smiles = decode(h["canonical_smiles"][:])
        if unique_smiles and len(smiles) != len(set(smiles)):
            raise ValueError(f"Duplicate canonical SMILES in {path}")
        finite = {}
        shapes = {}
        dtypes = {}
        for key in sorted(keys):
            shapes[key] = list(h[key].shape)
            dtypes[key] = str(h[key].dtype)
            if h[key].dtype.kind in "f":
                finite[key] = bool(np.isfinite(h[key][:]).all())
                if not finite[key]:
                    raise ValueError(f"Non-finite values in {path}:{key}")
        return {
            "path": str(path),
            "keys": sorted(keys),
            "row_count": len(smiles),
            "canonical_smiles_unique": True,
            "shapes": shapes,
            "dtypes": dtypes,
            "finite_float_datasets": finite,
            "file_size_bytes": path.stat().st_size,
        }


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    outputs = args.outdir / "outputs"
    outputs.mkdir(exist_ok=True)
    cp_path = outputs / "Processed_Paired_CP_PlateMedian_v1.h5"
    ge_path = outputs / "Processed_Paired_GE_PlateMedian_v1.h5"
    joint_path = outputs / "Paired_CP_GE_PlateMedian_v1.h5"
    metrics: dict[str, Any] = {
        "version": VERSION,
        "seed": SEED,
        "parameters": {
            "null_rounds": args.null_rounds,
            "bootstrap_rounds": args.bootstrap_rounds,
            "max_pairs_per_compound": args.max_pairs_per_compound,
        },
        "inputs": {
            "cp_parquet": str(args.cp_parquet),
            "ge_parquet": str(args.ge_parquet),
            "cp_old_h5": str(args.cp_old_h5),
            "ge_old_h5": str(args.ge_old_h5),
        },
        "modalities": {},
    }
    aggregates: dict[str, MoleculeAggregate] = {}
    per_compound_rows: list[dict[str, Any]] = []
    all_provenance_rows: list[dict[str, Any]] = []
    for modality, parquet, old_h5, output in (
        ("CP", args.cp_parquet, args.cp_old_h5, cp_path),
        ("GE", args.ge_parquet, args.ge_old_h5, ge_path),
    ):
        records, reconstruction = reconstruct_plate_records(modality, parquet, old_h5)
        aggregate = aggregate_molecules(records)
        write_single_h5(output, modality, aggregate, parquet)
        specs, coverage = build_repeat_specs(records, args.null_rounds, args.max_pairs_per_compound)
        new_delta = records.target - records.control
        old_delta = records.target - records.old_nn_control
        new_summary, new_rows = evaluate_repeatability(
            modality, "plate_median_equal_plate", new_delta, specs, args.bootstrap_rounds
        )
        old_summary, old_rows = evaluate_repeatability(
            modality, "previous_cosine_nn_same_plate_groups", old_delta, specs, args.bootstrap_rounds
        )
        target_summary, target_rows = evaluate_repeatability(
            modality, "target_only_same_plate_groups", records.target, specs, args.bootstrap_rounds
        )
        per_compound_rows.extend(new_rows)
        per_compound_rows.extend(old_rows)
        per_compound_rows.extend(target_rows)
        all_provenance_rows.extend(provenance_rows(modality, aggregate))
        metrics["modalities"][modality] = {
            "reconstruction": reconstruction,
            "aggregation": {
                "molecule_count": len(aggregate.smiles),
                "profile_count_sum": int(aggregate.profile_count.sum()),
                "plate_pair_count_sum": int(aggregate.plate_count.sum()),
                "plate_count_median": float(np.median(aggregate.plate_count)),
                "plate_count_q25": float(np.quantile(aggregate.plate_count, 0.25)),
                "plate_count_q75": float(np.quantile(aggregate.plate_count, 0.75)),
                "molecules_nplates_ge_2": int((aggregate.plate_count >= 2).sum()),
                "repeat_dispersion_median": float(np.median(aggregate.repeat_dispersion)),
                "molecules_with_multiple_doses": int((aggregate.dose_count > 1).sum()),
                "dose_count_max": int(aggregate.dose_count.max()),
                "delta_identity_max_abs_error": aggregate.identity_max_abs_error,
            },
            "repeatability_coverage": coverage,
            "repeatability": {
                "new_plate_median": new_summary,
                "old_cosine_nn": old_summary,
                "target_only": target_summary,
            },
        }
        aggregates[modality] = aggregate

    metrics["alignment"] = build_joint_h5(joint_path, aggregates["CP"], aggregates["GE"])
    metrics["output_validation"] = {
        "cp": validate_h5(cp_path, {"canonical_smiles", "control", "target"}),
        "ge": validate_h5(ge_path, {"canonical_smiles", "control", "target"}),
        "joint": validate_h5(
            joint_path,
            {
                "canonical_smiles", "cp_control", "cp_target", "ge_control", "ge_target",
                "cp_profile_count", "ge_profile_count", "cp_plate_count", "ge_plate_count",
                "cp_repeat_dispersion", "ge_repeat_dispersion",
            },
        ),
    }
    with (args.outdir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    write_csv(args.outdir / "per_compound_repeatability.csv", per_compound_rows)
    write_csv(args.outdir / "molecule_provenance.csv", all_provenance_rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
