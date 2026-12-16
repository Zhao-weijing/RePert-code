"""Reconstruct Figure 2a and score both replicate budgets on the same two plates."""

import hashlib
import itertools
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from build_and_audit_plate_median_v1 import canonicalize_cached, prepare_frame, rowwise_pcc, stable_seed
from audit_disjoint_aggregation_gain import sample_quartets


def plate_deltas(path):
    frame, features = prepare_frame(path, "CP")
    ids, plates, deltas = [], [], []
    for plate, group in frame.groupby("Plate", sort=True):
        controls = group[group.SMILES == "DMSO"]
        treated = group[group.SMILES != "DMSO"].copy()
        if treated.empty or controls.empty:
            continue
        treated["canonical"] = canonicalize_cached(treated.SMILES)
        values = treated[features].to_numpy(dtype=np.float32)
        reference = np.median(controls[features].to_numpy(dtype=np.float32), axis=0)
        for key, positions in treated.groupby("canonical", sort=True).indices.items():
            ids.append(str(key))
            plates.append(str(plate))
            deltas.append(values[positions].mean(axis=0, dtype=np.float64).astype(np.float32) - reference)
    return ids, plates, np.stack(deltas)


def fisher(r):
    return np.arctanh(np.clip(r, -.999, .999))


def score_compound(smiles):
    group = compound_rows[smiles]
    quartets, candidate_count = sample_quartets(len(group), 20, smiles)
    native_one, native_two, all_native_null_one, all_native_null_two = [], [], [], []
    common = []
    valid_quartets = 0
    for quartet in quartets:
        q = [group[i] for i in quartet]
        valid = False
        for a, b, c, d in (q, (q[0], q[2], q[1], q[3]), (q[0], q[3], q[1], q[2])):
            left, right = (plates[a], plates[b]), (plates[c], plates[d])
            if len(set((*left, *right))) != 4:
                raise ValueError(f"Nonindependent plates for {smiles}")
            eligible_left = [v for v in eligible[tuple(sorted(left))] if v != smiles]
            eligible_right = [v for v in eligible[tuple(sorted(right))] if v != smiles]
            if (not eligible_left or not eligible_right or
                    (len(eligible_left) == len(eligible_right) == 1 and eligible_left == eligible_right)):
                continue
            rng = np.random.default_rng(stable_seed(f"null|CP|{smiles}|{'|'.join(left)}|{'|'.join(right)}"))
            donors = []
            for _ in range(16):
                for _attempt in range(128):
                    l = eligible_left[int(rng.integers(len(eligible_left)))]
                    r = eligible_right[int(rng.integers(len(eligible_right)))]
                    if l != r:
                        donors.append([plate_compound[(left[0], l)], plate_compound[(left[1], l)],
                                       plate_compound[(right[0], r)], plate_compound[(right[1], r)]])
                        break
                else:
                    raise RuntimeError(f"Could not draw a matched null for {smiles}")
            true = delta[[a, b, c, d]][None]
            null = delta[np.asarray(donors)]
            pair = np.concatenate([true, null], axis=0)
            la, lb, ra, rb = pair.transpose(1, 0, 2)
            lm, rm = .5 * (la + lb), .5 * (ra + rb)
            one_to_one = np.stack([rowwise_pcc(la, ra), rowwise_pcc(la, rb), rowwise_pcc(lb, ra), rowwise_pcc(lb, rb)]).mean(axis=0)
            two_to_two = rowwise_pcc(lm, rm)
            native_one.append(one_to_one[0])
            native_two.append(two_to_two[0])
            all_native_null_one.extend(one_to_one[1:])
            all_native_null_two.extend(two_to_two[1:])
            for support_a, support_b, support_mean, ref in ((la, lb, lm, rm), (ra, rb, rm, lm)):
                a_r = rowwise_pcc(support_a, ref)
                b_r = rowwise_pcc(support_b, ref)
                mean_r = rowwise_pcc(support_mean, ref)
                z1 = (fisher(a_r) + fisher(b_r)) / 2
                z2 = fisher(mean_r)
                rmse1 = np.mean([np.sqrt(np.mean((ref[0] - x[0]) ** 2, dtype=np.float64))
                                 for x in (support_a, support_b)])
                rmse2 = np.sqrt(np.mean((ref[0] - support_mean[0]) ** 2, dtype=np.float64))
                common.append([[(a_r[0] + b_r[0]) / 2, rmse1, z1[0], z1[0] - z1[1:].mean()],
                               [mean_r[0], rmse2, z2[0], z2[0] - z2[1:].mean()]])
            valid = True
        valid_quartets += valid
    if not common or not np.isfinite(common).all():
        raise RuntimeError(f"No complete common-reference scores for {smiles}")
    return (smiles, len(group), candidate_count, valid_quartets, len(common) // 2,
            np.mean(native_one), np.mean(native_two), np.mean(all_native_null_one), np.mean(all_native_null_two),
            np.mean(common, axis=0))


def main(path, published, out):
    global plates, delta, compound_rows, plate_compound, eligible
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "b02328eadd7168dfa1be8f07481e34ec8f391131a7c00441b51162c485baed70":
        raise ValueError("Wrong original parquet")
    originals = pd.read_csv(published).query("modality == 'CP'").set_index("canonical_smiles").sort_index()
    if len(originals) != 18082 or not originals.index.is_unique:
        raise ValueError("Unexpected published cohort")
    compounds, plates, delta = plate_deltas(path)
    compound_rows, by_plate = defaultdict(list), defaultdict(set)
    plate_compound = {}
    for i, key in enumerate(zip(plates, compounds)):
        plate, smiles = key
        if key in plate_compound:
            raise ValueError(f"Duplicate physical plate for {smiles}")
        compound_rows[smiles].append(i)
        by_plate[plate].add(smiles)
        plate_compound[key] = i
    absent = sorted(set(originals.index) - set(compound_rows))
    if absent:
        raise ValueError(f"Missing {len(absent)} published compounds")
    plate_pairs = {pair for smiles in originals.index
                   for pair in itertools.combinations(sorted(plates[i] for i in compound_rows[smiles]), 2)}
    eligible = {pair: sorted(by_plate[pair[0]] & by_plate[pair[1]]) for pair in sorted(plate_pairs)}
    print(f"Reconstructed {len(plates)} plate/compound records across {len(by_plate)} physical plates", flush=True)
    with mp.get_context("fork").Pool(16) as workers:
        parts = list(workers.imap(score_compound, originals.index, chunksize=8))
    metrics = ("r", "RMSE", "z", "E")
    arms = ("1R vs fixed 2R", "2R vs fixed 2R")
    checks = pd.DataFrame([r[:-1] for r in parts], columns=("canonical_smiles", "n_plates", "candidate_quartet_count",
        "valid_quartet_count", "valid_partition_count", "one_to_one_same_pcc", "two_to_two_same_pcc",
        "one_to_one_null_pcc", "two_to_two_null_pcc")).set_index("canonical_smiles")
    for key in checks.columns[:4]:
        if not np.array_equal(checks[key], originals[key]):
            raise ValueError(f"Different archived quartet design: {key}")
    errors = {key: float(np.max(np.abs(checks[key] - originals[key]))) for key in checks.columns[4:]}
    print("Original metric replay max absolute differences", errors, flush=True)
    if max(errors.values()) > 2e-7:
        raise ValueError(f"Archived 1:1 / 2:2 values did not reproduce: {errors}")
    values = np.stack([r[-1] for r in parts])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.column_stack((checks.index, values.reshape(len(parts), 8))),
                 columns=["compound", *[f"{arm} {metric}" for arm in arms for metric in metrics]]
                 ).to_csv(out / "fig2a_common_reference_per_compound.csv", index=False)
    rows = []
    for j, metric in enumerate(metrics):
        one, two = values[:, :, j].T
        for arm, comparator, scores in ((arms[0], "absolute", one), (arms[1], "absolute", two), (arms[1], arms[0], two - one)):
            rng = np.random.default_rng(20261203)
            draws = np.concatenate([np.median(scores[rng.integers(len(scores), size=(100, len(scores)), dtype=np.int32)], axis=1)
                                    for _ in range(100)])
            lo, hi = np.quantile(draws, [.025, .975])
            rows.append(("2a", "BBBC047 CP fixed two-plate reference, both orientations", metric, arm, comparator,
                         len(scores), "median", np.median(scores), lo, hi))
    pd.DataFrame(rows, columns=["panel","setting","metric","arm","comparator","n","statistic","point","lo","hi"]
                 ).to_csv(out / "fig2a_common_reference_metrics.csv", index=False)
    pd.Series(errors).to_json(out / "fig2a_original_replay_max_abs_error.json", indent=2)
    print("Scored Figure 2a", len(parts), "compounds", flush=True)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
