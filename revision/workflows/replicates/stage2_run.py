"""Run the paired response-estimation benchmark on selected external profiles."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1_design import digest, order_key


ROLES = ("train", "valid", "test")
METHODS = ("Raw", "PCA", "EB", "IMR", "ReCA")


def freeze_plan(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cohort.json"
    payload = (json.dumps(plan, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    if path.exists():
        if sha256(payload).hexdigest() != digest(path):
            raise ValueError(f"Cohort already locked with different content: {path}")
    else:
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)


def rep(identifier, unit):
    return {"id": identifier, "unit": unit}


def assign_roles(pool, dev_fraction, tag):
    ordered = sorted(pool, key=lambda g: order_key(tag, g))
    amount = max(2, round(len(ordered) * dev_fraction))
    return set(ordered[amount:]), set(ordered[:amount])


def case(panel, cluster, context, dose, support, ref, well_unit=None):
    return {
        "condition": panel, "compound": cluster, "context": context, "dose": dose,
        "support": support, "reference": ref, "reference_cluster": well_unit or ref["unit"],
    }


def add_donors(rows, minimum=1):
    choices = {}
    for row in rows:
        key = row["context"], row["dose"], row["reference_cluster"]
        choices.setdefault(key, []).append(row)
    for row in rows:
        key = row["context"], row["dose"], row["reference_cluster"]
        others = [r for r in choices[key] if r["compound"] != row["compound"]]
        ordered = sorted(others, key=lambda r: order_key("external-foreign", row["condition"], r["condition"]))
        row["foreign"] = [r["reference"]["id"] for r in ordered[:32]]
    return [row for row in rows if len(row["foreign"]) >= minimum]


def verify_plan(plan):
    final_unit = plan["held_unit"]
    clusters = {}
    conditions = set()
    supports = set()
    refs = set()
    for role in ROLES:
        records = plan["roles"][role]
        if len(records) < 2:
            raise ValueError(f"Insufficient eligible {role} conditions")
        clusters[role] = {c["compound"] for c in records}
        minimum = max(plan["budgets"]) if role == "test" else max(plan["fit_budgets"])
        for c in records:
            key = c["condition"]
            if key in conditions:
                raise ValueError("Condition duplicated across roles")
            conditions.add(key)
            units = [s["unit"] for s in c["support"]]
            ref = c["reference"]
            if len(units) < minimum or len(set(units)) != len(units):
                raise ValueError("Support lacks enough distinct units")
            if final_unit in units or ref["unit"] in units:
                raise ValueError("A reference unit entered support")
            if (role == "test") != (ref["unit"] == final_unit):
                raise ValueError("Reference unit assigned to the wrong role")
            if role == "test":
                if not c["foreign"] or ref["id"] in c["foreign"]:
                    raise ValueError("Missing or non-disjoint foreign reference")
                refs.add(ref["id"])
            else:
                supports.add(ref["id"])
            supports.update(x["id"] for x in c["support"])
    if any(clusters[a] & clusters[b] for a, b in combinations(ROLES, 2)) or (supports & refs):
        raise ValueError("Perturbation or reference leakage")


def rep_ids(plan, role):
    cases = plan["roles"][role]
    return {x["id"] for row in cases for x in [*row["support"], row["reference"]]} | {
        name for row in cases for name in row.get("foreign", [])
    }


def write_profiles(out, role, values, features):
    array = np.asarray(list(values.values()), dtype=np.float32)
    if not np.isfinite(array).all() or array.ndim != 2 or array.shape[1] != len(features):
        raise ValueError(f"Invalid profiles for {role}")
    path = out / f"{role}.npz"
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, ids=np.asarray(list(values)), profiles=array, features=features)
    temp.replace(path)


def packed_role(out, role, plan, features=None):
    path = out / f"{role}.npz"
    with np.load(path, allow_pickle=False) as npz:
        names = npz["features"].tolist()
        if features is not None and names != features:
            raise ValueError("The feature schema differs between roles")
        ids = npz["ids"].tolist()
        values = dict(zip(ids, npz["profiles"]))
    cases = plan["roles"][role]
    if len(ids) != len(values) or set(ids) != rep_ids(plan, role):
        raise ValueError(f"Packed {role} profiles do not match the locked cohort")
    support = [np.stack([values[x["id"]] for x in row["support"]]) for row in cases]
    reference = np.stack([values[row["reference"]["id"]] for row in cases])
    drugs = np.asarray([row["compound"] for row in cases])
    return (support, reference, drugs), values, names


def compare_specs(budgets):
    pairs = [
        (f"{k}R {left} minus {right}", {f"{k}R {left}": 1, f"{k}R {right}": -1})
        for k in budgets for right, left in combinations(METHODS, 2)
    ]
    for name in METHODS:
        for previous, current in zip(budgets[:-1], budgets[1:]):
            pairs.append((f"{name} {current}R minus {previous}R",
                          {f"{current}R {name}": 1, f"{previous}R {name}": -1}))
        for a, b, c in zip(budgets[:-2], budgets[1:-1], budgets[2:]):
            pairs.append((f"{name} gain {a}->{b} minus gain {b}->{c}",
                          {f"{a}R {name}": -1, f"{b}R {name}": 2, f"{c}R {name}": -1}))
    return pairs


def fit(root, out, plan, weight_provenance, device, requested):
    import torch
    import stage1_run as same

    train, _, columns = packed_role(root, "train", plan)
    valid, _, _ = packed_role(root, "valid", plan, columns)
    for k in requested:
        checkpoint = out / f"{k}R.pt"
        receipt = out / f"{k}R.fit.json"
        if receipt.exists():
            saved = same.json_read(receipt)
            if saved["inputs"] != weight_provenance or saved["sha256"] != digest(checkpoint):
                raise ValueError(f"Different fit is already frozen at {receipt}")
            continue
        state = same.fit_estimators(train, valid, k, 128, device)
        if max(plan["budgets"]) >= 4:
            scale = np.asarray(state["stratum_feature_scale"], dtype=np.float32)
            state["stratum_train_medians"] = [
                float(np.median(v)) for v in same.noise_effect(train[0], scale)
            ]
        tmp = checkpoint.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(checkpoint)
        details = {name: state[name] for name in ("pca_rank", "reca_weights", "num_identical_imr_lso_train_labels")}
        details.update({"imr_epoch": state["imr"]["epoch"], "lso_epoch": state["lso"]["epoch"]})
        same.json_write(receipt, {"sha256": digest(checkpoint), "inputs": weight_provenance,
                                 "fit_conditions": len(train[2]), "calibration_conditions": len(valid[2]),
                                 "features": len(columns), "details": details})
        print(receipt, flush=True)


def score(root, out, plan, weights, device):
    import torch
    import stage1_run as same

    fitted = {}
    for k in plan["fit_budgets"]:
        weight_file = out / f"{k}R.pt"
        evidence = same.json_read(out / f"{k}R.fit.json")
        if weights != evidence["inputs"] or digest(weight_file) != evidence["sha256"]:
            raise ValueError("Scoring requires the exact frozen fitting state")
        fitted[k] = torch.load(weight_file, map_location="cpu", weights_only=True)
    with np.load(root / "train.npz", allow_pickle=False) as npz:
        columns = npz["features"].tolist()
    (support, reference, drugs), values, _ = packed_role(root, "test", plan, columns)
    donors = [np.stack([values[n] for n in row["foreign"]]) for row in plan["roles"]["test"]]
    scores, zero = {}, {}
    for k in plan["budgets"]:
        fit_budget = max(b for b in fitted if b <= k)
        predictions = same.estimate(fitted[fit_budget], same.means(support, k), device)
        for method, pred in predictions.items():
            label = f"{k}R {method}"
            if not np.isfinite(pred).all():
                raise ValueError(f"Invalid prediction: {label}")
            scores[label], zero[label] = same.score_vectors(pred, reference, donors)
    cases = plan["roles"]["test"]
    frame = pd.DataFrame({
        "compound": drugs, "condition": [r["condition"] for r in cases],
        "context": [r["context"] for r in cases], "dose": [r["dose"] for r in cases],
        "reference_cluster": [r["reference_cluster"] for r in cases],
        "foreign_count": [len(r["foreign"]) for r in cases],
    })
    strata = {"all": np.ones(len(frame), dtype=bool)}
    if max(plan["budgets"]) >= 4:
        state = fitted[1]
        noise, effect = same.noise_effect(support, np.asarray(state["stratum_feature_scale"], dtype=np.float32))
        noise_cut, effect_cut = state["stratum_train_medians"]
        frame["noise"], frame["effect"] = noise, effect
        for hn in (False, True):
            for he in (False, True):
                strata[f"noise_{'high' if hn else 'low'}__effect_{'strong' if he else 'weak'}"] = (
                    ((noise > noise_cut) == hn) & ((effect > effect_cut) == he)
                )
    specs = compare_specs(plan["budgets"])
    records = []
    for label, mask in strata.items():
        records.extend(same.paired_tables(scores, specs, mask, drugs, label))
    primary_budget = plan["budgets"][-1]
    labels = (f"{primary_budget}R ReCA", f"{primary_budget}R Raw")
    key_scores = {name: scores[name] for name in labels}
    spots = [("ReCA minus Raw", {labels[0]: 1, labels[1]: -1})]
    sensitivity = []
    group_col = "context" if frame["context"].nunique() > 1 else "reference_cluster"
    if 1 < frame[group_col].nunique() <= 50:
        for name in sorted(frame[group_col].unique()):
            keep = frame[group_col].ne(name).to_numpy()
            sensitivity.extend(same.paired_tables(key_scores, spots, keep, drugs, f"without_{name}"))
    for name, response in scores.items():
        for i, metric in enumerate(same.METRICS):
            frame[f"{name}::{metric}"] = response[:, i]
    frame.to_csv(out / "per_condition.csv", index=False)
    pd.DataFrame(records).to_csv(out / "paired.csv", index=False)
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(out / "reference_sensitivity.csv", index=False)
    same.json_write(out / "SCORE_COMPLETE.json", {
        "plan": digest(root / "cohort.json"), "test_profiles": digest(root / "test.npz"),
        "n_conditions": len(frame), "n_compounds": len(set(drugs)), "n_features": len(columns),
        "stratum_counts": {k: int(v.sum()) for k, v in strata.items()},
        "constant_profile_pairs_scored_r_zero": zero,
        "fit_budgets": plan["fit_budgets"], "score_budgets": plan["budgets"],
        "bootstrap_rounds": same.BOOTSTRAPS,
        "outputs": {name: digest(out / name) for name in ("paired.csv", "per_condition.csv")},
    })
    print(out / "SCORE_COMPLETE.json", flush=True)


def main():
    import stage1_run as same

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    packet = args.inputs / "cohort.json"
    plan = same.json_read(packet)
    verify_plan(plan)
    requested = plan["fit_budgets"] if args.budget is None else [args.budget]
    if not set(requested) <= set(plan["fit_budgets"]):
        parser.error("budget is not calibrated in the locked cohort")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "cohort": digest(packet), "run": digest(Path(__file__)), "stage1_run": digest(Path(same.__file__)),
        "r2_primitives": digest(Path(same.r2.__file__)),
        **{r: digest(args.inputs / f"{r}.npz") for r in ("train", "valid")},
    }
    if args.action == "fit":
        fit(args.inputs, args.output, plan, provenance, same.r2.device(), requested)
    else:
        score(args.inputs, args.output, plan, provenance, same.r2.device())


if __name__ == "__main__":
    main()
