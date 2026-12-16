"""Independently test Fig. 5 on held descriptor keys and same-plate foreign controls."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch

from audit_splits import keys
from run_fig5 import BUDGETS, METHODS, SEEDS, SETTINGS, Experiment, read_json, sha256, stable_seed


METRICS = ("full_target_pcc", "delta_pcc", "RMSE", "Fisher_z", "E")
METHOD_PAIRS = (
    *((m+"+Residual",m) for m in ("PCA","EB","IMR","ReCA")),
    ("IMR+Residual","EB+Residual"), ("EB","Raw"),("ReCA","Raw"),("IMR","Raw"),("PCA","Raw"),("PCA+Residual","Raw"),
    ("IMR+Residual", "Raw"), ("EB+Residual", "Raw"),
    ("ReCA+Residual", "Raw"), ("IMR+Residual", "PCA+Residual"),
    ("ReCA+Residual", "EB+Residual"), ("ReCA+Residual", "IMR+Residual"),
)
SHUFFLE = ("Raw", "IMR+Residual", "PCA+Residual", "EB+Residual", "ReCA+Residual")


def unit(x):
    a = x.astype(np.float64)
    c = a - a.mean(-1, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-15)


def score(prediction, references, control, foreign, valid):
    p, y = unit(prediction), unit(references)
    r = np.einsum("ij,ij->i", p, y)
    z = np.arctanh(np.clip(r, -.999999, .999999))
    b = np.einsum("ij,ij->i", unit(prediction + control), unit(references + control))
    mse = np.square(prediction.astype(np.float64) - references).mean(1)
    e = []
    for i, donors in enumerate(foreign):
        e.append(z[i] - np.arctanh(np.clip(y[donors] @ p[i], -.999999, .999999)).mean()
                 if valid[i] else np.nan)
    return np.column_stack([b, r, np.sqrt(mse), z, e])


def pool(scores, criteria, clusters, contrasts, budget, scope):
    names = list(scores)
    tests = [(m, "") for m in names] + [pair for pair in contrasts if set(pair) <= set(names)]
    result = []
    for index, metric in enumerate(METRICS):
        d = np.column_stack([scores[m][:, index] for m in names])
        keep = criteria & np.isfinite(d).all(axis=1)
        x = pd.DataFrame(d[keep], index=clusters[keep]).groupby(level=0).mean().to_numpy()
        n = len(x)
        if n == 0:
            continue
        rng = np.random.default_rng(3407 + budget * 20 + index)
        sampled = [(torch.tensor(rng.multinomial(n, np.full(n, 1/n), size=2500),device="cuda",dtype=torch.float64) @ torch.tensor(x,device="cuda") / n).cpu().numpy() for _ in range(4)]
        boot, points = np.vstack(sampled), x.mean(0)
        for left, right in tests:
            i = names.index(left)
            center, draws = points[i], boot[:, i]
            if right:
                j = names.index(right)
                center, draws = center - points[j], draws - boot[:, j]
            low, high = np.quantile(draws, [.025, .975])
            result.append({"budget": budget, "scope": scope, "method": left, "baseline": right,
                           "metric": metric, "estimate": center, "ci_low": low, "ci_high": high,
                           "n_queries": int(keep.sum()), "n_structure_clusters": n})
    return result


def matching(exp, budget, examples, test):
    by_dose, by_slots = defaultdict(list), defaultdict(list)
    clusters = np.asarray([keys(name)[1] for name in examples.compound])
    physical = [tuple(sorted(p)) for p in examples.plates]
    for i, (dose, slots) in enumerate(zip(examples.dose, physical)):
        by_dose[dose].append(i)
        by_slots[dose, slots].append(i)
    old_foreign, new_foreign, replacement = [], [], []
    for i, (name, dose, slots) in enumerate(zip(examples.compound, examples.dose, physical)):
        old = [j for j in by_dose[dose] if j != i]
        if old:
            luck = exp.legacy.BASE.LEGACY.stable_int(3407, f"{exp.legacy.VERSION}|foreign|b{budget}|test|{name}|{dose}")
            old = [old[luck % len(old)]]
            np.testing.assert_array_equal(examples.foreign[i], examples.raw[old[0]])
        others = [j for j in by_slots[dose, slots] if clusters[j] != clusters[i]]
        others = sorted(others, key=lambda j: stable_seed(
            exp, 3407, f"figure5|plate-matched|{budget}|{name}|{examples.compound[j]}"))[:32]
        different = [j for j in others if not np.array_equal(test.fingerprint[i], test.fingerprint[j])]
        old_foreign.append(old)
        new_foreign.append(others)
        replacement.append(different[0] if different else i)
    return clusters, old_foreign, new_foreign, np.asarray(replacement), physical


@torch.no_grad()
def inference(exp, budget, method, seed, test, shuffled, device):
    legacy = exp.legacy
    _, decomposition = METHODS[method]
    branches = ("cfra_base", "raw_minus_cfra") if decomposition else ("raw_a", "raw_b")
    a, b = [], []
    for branch in branches:
        path = exp.directory(budget) / "checkpoints" / method / str(seed) / (branch + ".pt")
        state = torch.load(path, weights_only=False, map_location="cpu")
        net = legacy.BASE.CAP.StudentWidth(*legacy.DIMS).to(device)
        net.load_state_dict(state["state_dict"])
        infer = legacy.BASE.CAP.predict_single
        a.append(infer(net, test, state["stats"], SETTINGS.batch_size, device))
        if method in SHUFFLE:
            b.append(infer(net, shuffled, state["stats"], SETTINGS.batch_size, device))
    return (sum(a) if decomposition else np.mean(a, axis=0),
            (sum(b) if decomposition else np.mean(b, axis=0)) if b else None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    support = args.root / "code/fig5_attribution_symmetric_20261126/support"
    exp = Experiment(args.root / "frozen", args.root / "results_symmetric_20261126", support)
    documents = exp.features(("train", "valid", "test"))
    tables, meta = [], {}
    import os
    for budget in [int(os.environ["BUDGET"])]:
        fit_path = exp.directory(budget)
        for row in read_json(fit_path / "FIT_FROZEN.json")["branches"]:
            path = fit_path / "checkpoints" / row["method"] / str(row["seed"]) / (row["branch"] + ".pt")
            if sha256(path) != row["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint changed: {path}")
        ex = exp.examples(("test",), budget)["test"]
        test = exp.legacy.split(documents["test"], ex, ex.raw)
        clusters, old_jobs, new_jobs, permutation, physical = matching(exp, budget, ex, test)
        old_valid, new_valid = (np.asarray([bool(x) for x in jobs]) for jobs in (old_jobs, new_jobs))
        replaceable = permutation != np.arange(len(ex.compound))
        shifted = replace(test, fingerprint=test.fingerprint[permutation])
        development, all_inputs, by_cluster = set(), set(), set()
        with np.load(fit_path / "ATTRIBUTION_TARGETS.npz", allow_pickle=False) as t:
            mean = np.broadcast_to(t["raw_train"].mean(0), ex.raw.shape)
            for role in ("train", "valid"):
                data = documents[role]
                chosen = set(t[f"{role}_compound"].tolist())
                for j, name in enumerate(data.smiles):
                    if name in chosen:
                        fp = data.fingerprint[j].tobytes()
                        development.add(fp)
                        by_cluster.add(keys(name)[1])
                        all_inputs.add((fp, data.control[j].tobytes()))
        equivalent_fp = np.array([v.tobytes() in development for v in test.fingerprint])
        equivalent_input = sum((f.tobytes(), c.tobytes()) in all_inputs
                               for f, c in zip(test.fingerprint, test.control))
        new_identity = ~equivalent_fp & ~np.isin(clusters, list(by_cluster))
        old_same_slots = sum(physical[i] == physical[donors[0]] for i, donors in enumerate(old_jobs) if donors)
        raw_scope = {"training mean": score(mean, ex.raw, test.control, old_jobs, old_valid)}
        exact = {"training mean": score(mean, ex.raw, test.control, new_jobs, new_valid)}
        for method in METHODS:
            prior, rechecked, changed = [], [], []
            for seed in SEEDS:
                raw, permuted = inference(exp, budget, method, seed, test, shifted, device)
                prior.append(score(raw, ex.raw, test.control, old_jobs, old_valid))
                rechecked.append(score(raw, ex.raw, test.control, new_jobs, new_valid))
                if permuted is not None:
                    changed.append(score(permuted, ex.raw, test.control, new_jobs, new_valid))
            raw_scope[method] = np.mean(prior, axis=0)
            exact[method] = np.mean(rechecked, axis=0)
            if changed:
                exact[f"{method} fingerprint swap"] = np.mean(changed, axis=0)
        baseline_pairs = [*METHOD_PAIRS, *[(m, "training mean") for m in SHUFFLE]]
        both = replaceable & new_identity
        tables.extend(pool(exact, both, clusters, baseline_pairs, budget, "unseen inputs and same-dose same-plate comparison"))
        observed=[]
        for method in METHODS:
            t=pd.DataFrame(exact[method][both],columns=METRICS)
            t['structure']=clusters[both]
            t=t.groupby("structure").mean().reset_index()
            t['method']=method
            t['budget']=budget
            observed.append(t)
        pd.concat(observed).to_csv(args.out/'by_structure.csv',index=False)
        meta[str(budget)] = {
            "total_queries": len(ex.compound), "test_fingerprint_also_in_development": int(equivalent_fp.sum()),
            "test_exact_fp_plus_control_in_development": int(equivalent_input),
            "distinct_structure_and_fingerprint": int(new_identity.sum()),
            "eligible_original_specificity": int(old_valid.sum()),
            "original_foreign_same_plate_set": int(old_same_slots),
            "same_plate_foreign_with_different_fingerprint": int(replaceable.sum()),
            "same_plate_and_distinct_structure_and_fingerprint": int(both.sum()),
        }
        print(budget, meta[str(budget)], flush=True)
    pd.DataFrame(tables).to_csv(args.out / "fig5_sensitivities.csv", index=False)
    (args.out / "fig5_input_and_donor_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
