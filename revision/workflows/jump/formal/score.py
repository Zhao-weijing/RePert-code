"""Open the frozen test arrays only after all fits and model hashes are verified."""

from itertools import combinations
from pathlib import Path
import argparse
import csv

import numpy as np
import torch

from data import (BUDGETS, COHORT, METHODS, METRICS, PREDICTORS, SEEDS, Inputs, code_id, device_setup,
                  digest, layout, load, read, repeat_means, write)
from estimators import apply_estimator
from predict import chemistry_path, fingerprints, structure_prediction


BOOTSTRAPS = 10000
BATCHES = ("Overall", "Run6", "Run7", "Run9M")


def unit(matrix):
    centered = matrix - matrix.mean(dim=-1, keepdim=True)
    return centered / torch.linalg.vector_norm(centered, dim=-1, keepdim=True).clamp_min(1e-12)


def fisher(r):
    return torch.atanh(r.clamp(-.999999, .999999))


@torch.no_grad()
def metrics(predictions, reference, donors):
    chunks = []
    for start in range(0, len(reference), 64):
        sl = slice(start, start + 64)
        pred, truth = predictions[sl].double(), reference[sl].double()
        pred_unit, truth_unit = unit(pred), unit(truth)
        corr = (pred_unit * truth_unit[:, None]).sum(-1).clamp(-1, 1)
        rmse = (pred - truth[:, None]).square().mean(-1).sqrt()
        foreign = torch.einsum("nkd,njd->nkj", pred_unit, unit(reference[donors[sl]].double()))
        z = fisher(corr)
        chunks.append(torch.stack((corr, rmse, z, z - fisher(foreign).mean(-1)), dim=-1).cpu().numpy())
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise ValueError("A non-finite held endpoint would change pairing")
    return result


def verify_fits(base):
    chemistry = digest(chemistry_path(base))
    fit_code = code_id()
    locked = {}
    for route in (1, 2):
        inputs = Inputs(base, route)
        for budget in BUDGETS:
            d = layout(base, route) / f"budget{budget}"
            receipt_est, receipt_pred = (d / f"{kind}_FIT_COMPLETE.json" for kind in ("ESTIMATION", "PREDICTION"))
            est, pred = (read(p) for p in (receipt_est, receipt_pred))
            if est["uses_test_profiles"] or pred["uses_test_profiles"]:
                raise ValueError("Test profiles were exposed during a fit")
            if est["provenance"]["inputs"] != inputs.provenance() or pred["provenance"]["inputs"] != inputs.provenance():
                raise ValueError("A fit used unfrozen split inputs")
            if (pred["provenance"]["estimation_receipt"] != digest(receipt_est)
                    or pred["provenance"]["chemistry"] != chemistry or pred["provenance"]["code"] != fit_code
                    or any(fit_code[p] != h for p, h in est["provenance"]["code"].items())):
                raise ValueError("A model or its method definitions changed after freeze")
            for path, expected in {**est["outputs"], **pred["states"]}.items():
                if digest(d / path) != expected:
                    raise ValueError(f"Model lock mismatch at {d / path}")
            if tuple(pred["seeds"]) != SEEDS or tuple(pred["arms"]) != PREDICTORS:
                raise ValueError("Prediction arms or seeds are missing")
            for path in (receipt_est, receipt_pred):
                locked[path.relative_to(base).as_posix()] = digest(path)
    return {"cohort": COHORT, "frozen_fits": locked, "fit_code": fit_code, "n_fit_seals": len(locked)}


def tables(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def interval(c):
    lower, upper = np.quantile(c, [.025, .975], axis=0)
    return lower, upper


def bootstrap_means(flat, group):
    n = len(flat)
    rng = np.random.default_rng(3407 + BATCHES.index(group))
    boot = []
    for start in range(0, BOOTSTRAPS, 250):
        count = min(250, BOOTSTRAPS - start)
        selected = rng.integers(n, size=(count, n), dtype=np.int32)
        offsets = np.arange(count, dtype=np.int32)[:, None] * n
        counts = np.bincount((selected + offsets).ravel(), minlength=count * n).reshape(count, n)
        boot.append((counts / n) @ flat)
    return np.concatenate(boot)


def summarize(scores, batch):
    keys = list(scores)
    raw = np.stack(list(scores.values()), axis=1)
    absolute, paired = [], []
    for group in BATCHES:
        selected = raw if group == "Overall" else raw[batch == group]
        n = len(selected)
        mean_array = selected.mean(axis=0)
        simulations = bootstrap_means(selected.reshape(n, -1), group).reshape(-1, len(keys), len(METRICS))
        avg = dict(zip(keys, mean_array))
        draws = dict(zip(keys, simulations.transpose(1, 0, 2)))
        lower, upper = interval(simulations)
        for i, (study, usage, k, method) in enumerate(keys):
            for j, metric in enumerate(METRICS):
                absolute.append(dict(study=study, support_selection=usage, batch=group, budget=k, method=method,
                                     metric=metric, n=n, mean=mean_array[i, j], ci_lo=lower[i, j], ci_hi=upper[i, j]))
        protocols = (("Estimation", "all_subsets", METHODS), ("Estimation", "fixed_prefix", METHODS),
                     ("Prediction", "structure_only", PREDICTORS))

        def contrast(kind, effect, description, terms, k):
            point = sum(coeff * avg[(study, usage, budget, method)] for budget, method, coeff in terms)
            boot = sum(coeff * draws[(study, usage, budget, method)] for budget, method, coeff in terms)
            lo, hi = interval(boot)
            for j, metric in enumerate(METRICS):
                paired.append(dict(study=study, support_selection=usage, batch=group, contrast_type=kind,
                                   budget=k, method=effect, contrast=description, metric=metric, n=n,
                                   difference=point[j], ci_lo=lo[j], ci_hi=hi[j]))

        for study, usage, methods in protocols:
            for k in BUDGETS:
                for b, a in combinations(methods, 2):
                    if b.endswith("+Res") and a == b[:-4] + "-direct":
                        a, b = b, a
                    contrast("methods", a, f"{a} - {b}", ((k, a, 1), (k, b, -1)), k)
                if k > 1:
                    for method in methods:
                        contrast("added_repeat", method, f"{k}R - {k - 1}R", ((k, method, 1), (k - 1, method, -1)), k)
                if k > 2:
                    for method in methods:
                        contrast("change_in_marginal_gain", method, f"{k}R - 2*{k - 1}R + {k - 2}R",
                                 ((k, method, 1), (k - 1, method, -2), (k - 2, method, 1)), k)
    return absolute, paired


def route_scores(base, route, root):
    inputs = Inputs(base, route, scoring=True)
    test = inputs.profiles("test")
    donors = inputs.donors()
    cases = inputs.lock["roles"]["test"]
    batch = np.asarray([inputs.lock["files"][c["reference"]["plate"]]["batch"].split("_", 1)[1] for c in cases])
    if {k: int((batch == k).sum()) for k in BATCHES[1:]} != {"Run6": 148, "Run7": 211, "Run9M": 576}:
        raise ValueError("Held acquisition populations changed")
    chemistry = chemistry_path(base)
    x, valid, chemical_audit = fingerprints(cases, chemistry)
    observed = {fp.tobytes() for fp in x[valid].cpu().numpy()}
    chemical_audit["test_exact_fingerprint_in_dev"] = {}
    for role in ("train", "cal"):
        x_dev, valid_dev, _ = fingerprints(inputs.lock["roles"][role], chemistry)
        known = {v.tobytes() for v in x_dev[valid_dev].cpu().numpy()}
        chemical_audit["test_exact_fingerprint_in_dev"][role] = len(observed & known)
    scores, seed_scores = {}, []
    for k in BUDGETS:
        directory = layout(base, route) / f"budget{k}"
        state = load(directory / "estimators.pt")
        pooled = repeat_means(test.support, k)
        predicted = apply_estimator(state, pooled)
        if k == 4:
            torch.testing.assert_close(predicted["LSO"], predicted["IMR"], rtol=0, atol=0)
        for method in METHODS:
            m = metrics(predicted[method], test.ref, donors)
            scores["Estimation", "all_subsets", k, method] = m.mean(axis=1)
            scores["Estimation", "fixed_prefix", k, method] = m[:, 0]
        mean = load(directory / "student" / "Mean.pt")[None, None].expand(len(x), 1, -1)
        scores["Prediction", "structure_only", k, "Mean"] = metrics(mean, test.ref, donors)[:, 0]
        for method in PREDICTORS[1:]:
            values = []
            for seed in SEEDS:
                state = load(directory / "student" / f"{method}_{seed}.pt")
                profile = mean[:, 0].clone()
                profile[valid] = structure_prediction(state, x[valid])
                s = metrics(profile[:, None], test.ref, donors)[:, 0]
                values.append(s)
                for group in BATCHES:
                    selected = s if group == "Overall" else s[batch == group]
                    seed_scores.append(dict(batch=group, budget=k, method=method, seed=seed, n=len(selected),
                                            **dict(zip(METRICS, selected.mean(axis=0)))))
            scores["Prediction", "structure_only", k, method] = np.mean(values, axis=0)
        print(f"Scored route={route}, budget={k}, structures={len(x)}", flush=True)
    if route == 1:
        qc = read(inputs.primary / "TEST_QC.json")["roles"]["test"]["raw_1R_preprocessed"]
        np.testing.assert_allclose(scores["Estimation", "all_subsets", 1, "Raw"].mean(axis=0),
                                   [qc[m]["mean"] for m in METRICS], rtol=0, atol=2e-7)
    for m in METHODS:
        np.testing.assert_array_equal(scores["Estimation", "all_subsets", 4, m], scores["Estimation", "fixed_prefix", 4, m])

    directory = root / f"route{route}"
    directory.mkdir(exist_ok=True)
    absolute, paired = summarize(scores, batch)
    tables(directory / "ABSOLUTE.csv", absolute)
    tables(directory / "PAIRED.csv", paired)
    tables(directory / "SEED_METRICS.csv", seed_scores)
    descriptors = valid.cpu().tolist()
    raw = [{"structure": c["structure"], "compound": c["compound"], "reference_batch": batch[i],
            "reference_plate": c["reference"]["plate"], "structure_fingerprint_available": descriptors[i]}
           for i, c in enumerate(cases)]
    for (study, usage, k, method), matrix in scores.items():
        for r, v in zip(raw, matrix):
            r.update({f"{study}|{usage}|{k}R|{method}|{m}": x for m, x in zip(METRICS, v)})
    tables(directory / "PER_STRUCTURE.csv", raw)
    write(directory / "SCORE_COMPLETE.json", {
        "cohort": COHORT, "test_npz_sha256": inputs.expected("test"), "n_by_reference_batch": dict(zip(
            BATCHES, [len(batch), *(int((batch == k).sum()) for k in BATCHES[1:])])),
        "fingerprints": chemical_audit, "route": route, "absolute_records": len(absolute), "paired_records": len(paired),
        "fixed_donor_map": "route1 frozen test pack; same reference plate; 16 different structures",
        "bootstrap": {"draws": BOOTSTRAPS, "unit": "InChIKey14", "paired_draws_common_across_methods_and_budgets": True},
        "checks": {"route1_raw_matches_QC": route == 1, "4R_all_subset_equals_prefix": True},
        "sha256": {p.name: digest(p) for p in sorted(directory.glob("*.csv"))},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    device_setup()
    root = args.base / "formal_20261127" / "scores"
    root.mkdir(exist_ok=True)
    seal = verify_fits(args.base)
    sealed = root / "ALL_FITS_FROZEN.json"
    if sealed.exists() and read(sealed) != seal:
        raise ValueError("Existing held scoring followed a different set of sealed fits")
    write(sealed, seal)
    for route in (1, 2):
        route_scores(args.base, route, root)
    write(root / "BOTH_ROUTES_SCORED.json", {"frozen_fits_sha256": digest(sealed),
          "outputs": {str(k): digest(root / f"route{k}" / "SCORE_COMPLETE.json") for k in (1, 2)}})


if __name__ == "__main__":
    main()
