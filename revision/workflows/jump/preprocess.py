"""Fit train-only feature and spatial transforms on public JUMP well profiles."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.linalg import eigh

from fetch_locked import raw_path
from lock_cohort import B, P, S, W, sha, write_json


FEATURE_PREFIXES = ("Cells_", "Nuclei_", "Cytoplasm_")
N_WELLS = 384
MIN_DMSO = 16
MAX_Z = 20.
SHRINK = .25


def well_index(well):
    match = re.fullmatch(r"([A-P])0*(\d{1,2})", str(well).strip().upper())
    if not match or not 1 <= int(match[2]) <= 24:
        raise ValueError(f"Unexpected 384-well position: {well!r}")
    return (ord(match[1]) - ord("A")) * 24 + int(match[2]) - 1


def indexes(wells):
    return np.asarray([well_index(w) for w in wells], dtype=np.int32)


def read_plate(raw, plate, record, features, allowed=None):
    file = pq.ParquetFile(raw_path(raw, plate))
    actual = set(file.schema_arrow.names)
    metadata = [S, P, W]
    if B in actual:
        metadata.append(B)
    cols = [str(f) for f in features if f in actual]
    table = file.read(columns=metadata + cols, use_threads=False)
    for column, expected in ((S, record["source"]), (P, record["barcode"]), (B, record["batch"])):
        if column in metadata and {str(x) for x in table[column].to_pylist()} != {expected}:
            raise ValueError(f"Wrong {column} in downloaded plate {plate}")
    ind = indexes(table[W].to_pylist())
    if len(ind) != len(set(ind)):
        raise ValueError(f"Duplicate raw wells in {plate}")
    if allowed is not None:
        take = np.flatnonzero(np.isin(ind, sorted(allowed)))
        table, ind = table.take(pa.array(take)), ind[take]
    fields = table.select(cols).to_pandas()
    values = np.full((N_WELLS, len(features)), np.nan, dtype=np.float32)
    values[ind] = fields.reindex(columns=features).to_numpy(dtype=np.float32)
    present = np.zeros(N_WELLS, dtype=bool)
    present[ind] = True
    ctrl = indexes(record["dmso"])
    ctrl = ctrl[present[ctrl]]
    if len(ctrl) < MIN_DMSO:
        raise ValueError(f"Insufficient measured DMSO for a locked plate: {plate}, {len(ctrl)}")
    return values, present, ctrl, len(features) - len(cols)


def median(x, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(x, axis=axis)


def location_and_spread(control):
    control = np.where(np.isfinite(control), control, np.nan)
    center = median(control)
    mad = 1.4826 * median(np.abs(control - center))
    return center, mad


def plate_z(values, ctrl, reference_center, reference_scale, clip=True):
    center, scale = location_and_spread(values[ctrl])
    center = np.where(np.isfinite(center), center, reference_center)
    scale = np.where(np.isfinite(scale), scale, reference_scale)
    scale = np.maximum(scale, .10 * reference_scale)
    x = (values - center) / scale
    x = np.where(np.isfinite(x), x, 0.)
    return np.clip(x, -MAX_Z, MAX_Z) if clip else x


def estimate_positions(controls, batches):
    groups = defaultdict(list)
    for plate, (pos, y) in controls.items():
        groups[batches[plate]].append((pos, y))
    fitted = np.zeros((N_WELLS, next(iter(controls.values()))[1].shape[1]), dtype=np.float32)
    for _ in range(4):
        totals = np.zeros_like(fitted)
        totals_n = np.zeros(N_WELLS, dtype=np.int32)
        for data in groups.values():
            batch_sum = np.zeros_like(fitted)
            batch_n = np.zeros(N_WELLS, dtype=np.int32)
            for positions, y in data:
                center = np.median(y - fitted[positions], axis=0)
                batch_sum[positions] += y - center
                batch_n[positions] += 1
            keep = batch_n > 0
            totals[keep] += batch_sum[keep] / batch_n[keep, None]
            totals_n[keep] += 1
        if (totals_n == 0).any():
            raise ValueError("A physical position lacks train DMSO coverage")
        fitted = (totals / totals_n[:, None]).astype(np.float32)
        fitted -= fitted.mean(axis=0)
    return fitted, totals_n


def position_strength(controls, batches):
    numerator = denominator = 0.
    rows = []
    for held in sorted(set(batches.values())):
        fit = {p: data for p, data in controls.items() if batches[p] != held}
        prediction, _ = estimate_positions(fit, batches)
        parts = []
        for p, (pos, y) in controls.items():
            if batches[p] != held:
                continue
            expected = prediction[pos] - prediction[pos].mean(0)
            target = y - y.mean(0)
            parts.append((float(np.mean(target * expected)), float(np.mean(expected * expected))))
        n, d = np.asarray(parts).mean(axis=0)
        numerator += n
        denominator += d
        rows.append({"held_training_batch": held, "covariance": n, "template_second_moment": d})
    return float(np.clip(numerator / max(denominator, 1e-12), 0., 1.5)), rows


def remove_position(z, ctrl, offset):
    result = z - offset
    return result - np.median(result[ctrl], axis=0)


def training_wells(lock):
    allowed = defaultdict(set)
    for row in lock["roles"]["train"]:
        for rep in (*row["support"], row["reference"]):
            allowed[rep["plate"]].update(indexes(rep["wells"]).tolist())
    for role in ("cal", "test"):
        for row in lock["roles"][role]:
            for rep in (*row["support"], row["reference"]):
                if set(indexes(rep["wells"]).tolist()) & allowed.get(rep["plate"], set()):
                    raise ValueError("Training treatment wells overlap a withheld structure")
    return allowed


def read_inputs(manifest, raw):
    lock = json.loads(manifest.read_text(encoding="utf-8"))
    log = json.loads((raw / "TRANSFER.json").read_text(encoding="utf-8"))
    if (log["status"] != "PASS" or log["cohort_sha256"] != sha(manifest)
            or set(log["files"]) != set(lock["files"])):
        raise ValueError("Require complete downloads for this locked manifest")
    return lock, log


def verify(raw, plates, transfer):
    for p in plates:
        if transfer["files"][p]["sha256"] != sha(raw_path(raw, p)):
            raise ValueError(f"Raw file checksum failed: {p}")


def fit(manifest, raw, out):
    lock, transfer = read_inputs(manifest, raw)
    allowed = training_wells(lock)
    plates = sorted(set(allowed) | set(lock["full_dmso_train"]))
    if set(allowed) != set(lock["plate_sets"]["train"]):
        raise ValueError("Metadata and training treatment plate whitelist differ")
    batches = {p: lock["files"][p]["batch"] for p in plates}
    if set(batches.values()) & set(lock["held_batches"]):
        raise ValueError("A test batch entered the preprocessor")
    verify(raw, plates, transfer)
    schemas = [pq.read_schema(raw_path(raw, p)) for p in plates]
    features = sorted(set.intersection(*[
        {field.name for field in schema if field.name.startswith(FEATURE_PREFIXES)
         and (pa.types.is_floating(field.type) or pa.types.is_integer(field.type))}
        for schema in schemas]))
    feature_count = len(features)
    control_data, centers, spreads = {}, [], []
    finite_control = np.zeros(feature_count, dtype=np.int64)
    finite_treated = np.zeros(feature_count, dtype=np.int64)
    n_controls = n_treated = 0
    for p in plates:
        allowed_rows = allowed.get(p, set()) | set(indexes(lock["files"][p]["dmso"]).tolist())
        x, present, ctrl, _ = read_plate(raw, p, lock["files"][p], features, allowed_rows)
        keep = np.asarray(sorted(allowed.get(p, set())), dtype=np.int32)
        keep = keep[present[keep]]
        if set(keep) & set(ctrl):
            raise ValueError("Training treatment is annotated as DMSO")
        y = x[ctrl]
        control_data[p] = ctrl, y
        m, a = location_and_spread(y)
        centers.append(m)
        spreads.append(a)
        finite_control += np.isfinite(y).sum(0)
        finite_treated += np.isfinite(x[keep]).sum(0)
        n_controls += len(ctrl)
        n_treated += len(keep)
    center = median(centers)
    scale = median(spreads)
    finite = ((finite_control / n_controls >= .98) & (finite_treated / n_treated >= .98))
    variable = (np.isfinite(center) & np.isfinite(scale) & (scale > 1e-7 * np.maximum(1., np.abs(center))))
    keep = finite & variable
    subset = np.flatnonzero(keep)
    if len(subset) < 64:
        raise ValueError("Few observed variable features in training")
    extremes = np.zeros(len(subset), dtype=np.int64)
    scaled = {}
    for p, (pos, y) in control_data.items():
        z = plate_z(y[:, subset], np.arange(len(y)), center[subset], scale[subset], clip=False)
        extremes += (np.abs(z) > MAX_Z).sum(0)
        scaled[p] = pos, np.clip(z, -MAX_Z, MAX_Z)
    stable = extremes / n_controls <= .02
    selected = subset[stable]
    if len(selected) < 64:
        raise ValueError("Too few features survived training DMSO QC")
    controls = {p: (pos, z[:, stable]) for p, (pos, z) in scaled.items()}
    strength, loo = position_strength(controls, batches)
    offset, n_batches = estimate_positions(controls, batches)
    offset *= np.float32(strength)
    fit_z = np.concatenate([remove_position(z, np.arange(len(pos)), offset[pos]) for pos, z in controls.values()])
    loc = fit_z.mean(axis=0, dtype=np.float64)
    sd = np.maximum(fit_z.std(axis=0, dtype=np.float64, ddof=1), 1e-4)
    q = (fit_z.astype(np.float64) - loc) / sd
    correlation = (q.T @ q) / (len(q) - 1)
    eigenvalue, vector = eigh(correlation, check_finite=False)
    whitening = (vector * (SHRINK + (1. - SHRINK) * np.maximum(eigenvalue, 0.)) ** -.5) @ vector.T
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "PREPROCESSOR.npz", features=np.asarray(features)[selected], center=center[selected],
             scale=scale[selected], position=offset, sphere_center=loc.astype(np.float32),
             sphere_scale=sd.astype(np.float32), whitening=whitening.astype(np.float32))
    write_json(out / "PREPROCESSING_LOCK.json", {
        "status": "PASS", "cohort_sha256": sha(manifest), "arrays_sha256": sha(out / "PREPROCESSOR.npz"),
        "training_plates": plates, "held_batches_excluded": lock["held_batches"],
        "training_controls": n_controls, "training_treatment_wells_used_for_filtering": n_treated,
        "common_numeric_features": feature_count, "retained_features": len(selected),
        "filtered_missing": int((~finite).sum()), "filtered_constant_after_missing": int((finite & ~variable).sum()),
        "filtered_extreme_control_after_variance": int((~stable).sum()),
        "required_finite_fraction": .98, "outlier_z": MAX_Z, "outlier_fraction_limit": .02,
        "position_coefficient": strength, "train_only_leave_batch_out_position_calibration": loo,
        "position_train_batches_min": int(n_batches.min()),
        "whitening": "ZCA-cor on post-position training DMSO", "correlation_shrinkage_to_identity": SHRINK,
        "test_treatments_used_for_fit": False, "held_reference_objects_opened_in_fit": False,
        "calibration_treatments_used_for_fit": False,
    })
    print(f"Locked training-only recipe: {len(plates)} plates, {n_controls} DMSO, {len(selected)}/{feature_count} features, position coefficient {strength:.4f}", flush=True)


def transform(values, ctrl, params):
    z = plate_z(values, ctrl, params["center"], params["scale"])
    deconfounded = remove_position(z, ctrl, params["position"])
    x = (deconfounded - params["sphere_center"]) / params["sphere_scale"]
    return z, deconfounded, x @ params["whitening"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    fit(args.manifest, args.raw, args.out)


if __name__ == "__main__":
    main()
