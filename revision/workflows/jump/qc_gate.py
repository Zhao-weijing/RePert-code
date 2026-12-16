"""Score structure, nuisance and Raw gates with the frozen preprocessor."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from lock_cohort import key, sha, write_json
from preprocess import indexes, median, read_inputs, read_plate, transform, verify


STAGES = ("raw", "plate_mad", "position", "zca_cor")
METRICS = ("Pearson_r", "RMSE", "Fisher_z", "E")


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    v = x - x.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def corr(a, b):
    return np.sum(unit(a) * unit(b), axis=-1)


def fisher(r):
    return np.arctanh(np.clip(r, -.999999, .999999))


def unique_pairs(cases):
    return sorted({(x["plate"], c["reference"]["plate"]) for c in cases for x in c["support"]})


def measured_wells(wells, present):
    ind = indexes(wells)
    return ind[present[ind]]


def select_observed(cases, available):
    kept, removed = [], []
    for row in cases:
        reps = [*row["support"], row["reference"]]
        missing = [r["plate"] for r in reps if not len(measured_wells(r["wells"], available[r["plate"]]))]
        if missing:
            removed.append({"structure": row["structure"], "missing_plates": missing})
        else:
            kept.append(row)
    return kept, removed


def dmso_stats(pairs, controls):
    result = {}
    for stage in STAGES:
        stats = []
        for pa, pb in pairs:
            i, a = controls[pa][stage]
            j, b = controls[pb][stage]
            _, u, v = np.intersect1d(i, j, return_indices=True)
            n = len(u)
            if n < 2:
                continue
            a, b = unit(a[u]), unit(b[v])
            same = np.sum(a * b, axis=1).mean()
            offsets = np.unique(np.linspace(1, n - 1, min(n - 1, 12), dtype=int))
            diff = np.mean([np.sum(a * np.roll(b, shift, axis=0), axis=1).mean() for shift in offsets])
            stats.append((same, diff, n, n * len(offsets)))
        if not stats:
            raise ValueError("No repeated DMSO positions in QC pairs")
        a = np.asarray(stats)
        same, other = a[:, :2].mean(axis=0)
        result[stage] = {"same_r": float(same), "other_r": float(other), "same_minus_other": float(same - other),
                         "plate_pairs": len(a), "same_well_pairs": int(a[:, 2].sum()),
                         "other_well_pairs": int(a[:, 3].sum())}
    return result


def positive_stats(pairs, controls, files):
    stages = {}
    detailed = []
    for stage in STAGES:
        values = []
        for a, b in pairs:
            for j in sorted(controls[a][stage].keys() & controls[b][stage].keys()):
                x, y = controls[a][stage][j], controls[b][stage][j]
                r = float(corr(x, y))
                ratio = float(np.linalg.norm(y.astype(np.float64)) / max(np.linalg.norm(x.astype(np.float64)), 1e-12))
                values.append((r, ratio, files[b]["batch"]))
                if stage == STAGES[-1]:
                    detailed.append({"support": a, "reference": b, "compound": j, "r": r, "amplitude_ratio": ratio})
        if not values:
            raise ValueError("No matched positive-control wells across reference and support plates")
        by_batch = {}
        groups = defaultdict(list)
        for r, ratio, batch in values:
            groups[batch].append((r, ratio))
        for batch, items in sorted(groups.items()):
            x = np.asarray(items)
            by_batch[batch] = {"n": len(x), "median_r": float(np.median(x[:, 0])),
                               "median_amplitude_ratio": float(np.median(x[:, 1]))}
        a = np.asarray([pair[:2] for pair in values])
        stages[stage] = {"pairs": len(values), "median_r": float(np.median(a[:, 0])),
                         "negative_r_fraction": float((a[:, 0] < 0).mean()),
                         "median_amplitude_ratio": float(np.median(a[:, 1])),
                         "amplitude_ratio_p10_p90": np.quantile(a[:, 1], [.1, .9]).tolist(), "by_reference_batch": by_batch}
    return stages, detailed


def average_profiles(cases, values, available):
    arrays = []
    for c in cases:
        reps = (*c["support"], c["reference"])
        arrays.append([median(values[r["plate"]][measured_wells(r["wells"], available[r["plate"]])]) for r in reps])
    v = np.asarray(arrays, dtype=np.float32)
    return v[:, :4], v[:, 4]


def pick_donors(cases):
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[c["reference"]["plate"]].append(i)
    donors = np.full((len(cases), 16), -1, dtype=np.int32)
    for group in groups.values():
        for i in group:
            into = cases[i]["structure"]
            alternatives = sorted((j for j in group if j != i), key=lambda j: key("qc-foreign", into, cases[j]["structure"]))[:16]
            donors[i, :len(alternatives)] = alternatives
    return donors


def treatment_scores(cases, x, y, donor):
    same_r = corr(x, y[:, None])
    z_same = fisher(same_r)
    err = np.sqrt(np.mean(np.square(x - y[:, None]), axis=-1))
    foreign = np.empty(len(cases), dtype=np.float64)
    for start in range(0, len(cases), 40):
        ix = slice(start, start + 40)
        d = donor[ix]
        valid = d >= 0
        rv = unit(y[np.maximum(d, 0)])
        foreign_r = np.einsum("nkd,nmd->nkm", unit(x[ix]), rv, optimize=True)
        z = fisher(foreign_r)
        num = (z * valid[:, None]).sum(axis=(1, 2))
        count = 4 * valid.sum(axis=1)
        foreign[ix] = np.divide(num, count, out=np.full(len(count), np.nan), where=count > 0)
    return np.column_stack((same_r.mean(1), err.mean(1), z_same.mean(1), z_same.mean(1) - foreign))


def bootstrap(values, label):
    ret = {}
    for name, data in zip(METRICS, values.T):
        data = data[np.isfinite(data)]
        n = len(data)
        if not n:
            raise ValueError(f"No eligible conditions for {label}, {name}")
        rng = np.random.default_rng(int(key("QC bootstrap", label, name)[:12], 16))
        draws = np.concatenate([data[rng.integers(n, size=(200, n), dtype=np.int32)].mean(1) for _ in range(50)])
        lo, hi = np.quantile(draws, [.025, .975])
        ret[name] = {"mean": float(data.mean()), "ci_low": float(lo), "ci_high": float(hi), "structures": n}
    return ret


def load_profiles(lock, raw, plates, params):
    available, values, controls, positives, sizes = {}, {}, {}, {}, {}
    position = {}
    features = params["features"].tolist()
    files = lock["files"]
    for number, p in enumerate(sorted(plates), 1):
        x, has, dmso, absent = read_plate(raw, p, files[p], features)
        raw_imputed = np.where(np.isfinite(x), x, params["center"])
        arrays = dict(zip(STAGES, (raw_imputed, *transform(x, dmso, params))))
        available[p], values[p] = has, arrays[STAGES[-1]]
        position[p] = arrays["plate_mad"]
        controls[p] = {s: (dmso, v[dmso]) for s, v in arrays.items()}
        positives[p] = {s: {} for s in STAGES}
        for compound, wells in files[p]["positive"].items():
            ind = measured_wells(wells, has)
            if len(ind):
                for s, a in arrays.items():
                    positives[p][s][compound] = np.median(a[ind], axis=0)
        sizes[p] = {"missing_selected_features": absent, "measured_wells": int(has.sum()),
                    "measured_dmso": len(dmso), "nonfinite_coordinates_measured_wells": int((~np.isfinite(x[has])).sum())}
        if number % 20 == 0:
            print(f"Read and transformed {number}/{len(plates)} locked plates", flush=True)
    return available, values, position, controls, positives, sizes


def score(manifest, raw, out, stage):
    lock, transferred = read_inputs(manifest, raw)
    receipt = json.loads((out / "PREPROCESSING_LOCK.json").read_text())
    if (receipt["cohort_sha256"] != sha(manifest) or receipt["arrays_sha256"] != sha(out / "PREPROCESSOR.npz")
            or receipt["test_treatments_used_for_fit"] or receipt["held_reference_objects_opened_in_fit"]):
        raise ValueError("QC requires a frozen training-only recipe")
    if stage == "test":
        development = json.loads((out / "DEVELOPMENT_QC.json").read_text())
        if development["preprocessor_sha256"] != receipt["arrays_sha256"]:
            raise ValueError("The final recipe must have a prior development QC result")
    roles = ("train", "cal") if stage == "development" else ("test",)
    extra = lock["full_dmso_train"] if stage == "development" else lock["full_dmso_test"]
    plates = set(extra).union(*(lock["plate_sets"][r] for r in roles))
    verify(raw, sorted(plates), transferred)
    with np.load(out / "PREPROCESSOR.npz", allow_pickle=False) as archive:
        params = {name: archive[name] for name in archive.files}
    available, values, plate_only, controls, positives, sizes = load_profiles(lock, raw, plates, params)
    summary = {}
    for role in roles:
        cases, dropped = select_observed(lock["roles"][role], available)
        pairs = unique_pairs(cases)
        pc, pc_pairs = positive_stats(pairs, positives, lock["files"])
        ds = dmso_stats(pairs, controls)
        donor = pick_donors(cases)
        x, y = average_profiles(cases, values, available)
        raw_scores = treatment_scores(cases, x, y, donor)
        batch_stats = {}
        for b in sorted({lock["files"][c["reference"]["plate"]]["batch"] for c in cases}):
            use = [lock["files"][c["reference"]["plate"]]["batch"] == b for c in cases]
            batch_stats[b] = {m: float(np.nanmean(a)) for m, a in zip(METRICS, raw_scores[use].T)}
            batch_stats[b]["structures"] = int(sum(use))
        bx, by = average_profiles(cases, plate_only, available)
        summary[role] = {
            "locked_structures": len(lock["roles"][role]), "observed_structures": len(cases), "missing_measurements": dropped,
            "DMSO": ds, "positive": pc, "positive_final_pairs": pc_pairs,
            "raw_1R_plate_mad": bootstrap(treatment_scores(cases, bx, by, donor), role + " plate MAD"),
            "raw_1R_preprocessed": bootstrap(raw_scores, role + " frozen preprocessed"), "raw_1R_by_reference_batch": batch_stats,
        }
        np.savez(out / f"profiles_{role}.npz", features=params["features"],
                 structure=np.asarray([c["structure"] for c in cases]), compound=np.asarray([c["compound"] for c in cases]),
                 support=x, reference=y, donors=donor, qc_1R=raw_scores,
                 support_plates=np.asarray([[z["plate"] for z in c["support"]] for c in cases]),
                 reference_plate=np.asarray([c["reference"]["plate"] for c in cases]))
        if role == "test":
            refs = sorted({c["reference"]["plate"] for c in cases} | set(extra))
            isolated = [(a, b) for a, b in combinations(refs, 2)
                        if lock["files"][a]["batch"] != lock["files"][b]["batch"]]
            summary[role]["DMSO_between_held_batches_only"] = dmso_stats(isolated, controls)
    write_json(out / f"{stage.upper()}_QC.json", {"stage": stage, "roles": summary, "plate_observations": sizes,
                "preprocessor_sha256": receipt["arrays_sha256"], "cohort_sha256": sha(manifest),
                "test_treated_profiles_read": stage == "test"})
    for role, v in summary.items():
        print(role, v["observed_structures"], v["DMSO"]["zca_cor"], v["positive"]["zca_cor"],
              v["raw_1R_preprocessed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "test"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.manifest, args.raw, args.output, args.stage)


if __name__ == "__main__":
    main()
