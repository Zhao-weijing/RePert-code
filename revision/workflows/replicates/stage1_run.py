"""Fit and freeze the R3 estimators, then score the locked acquisition references."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

# The run script points PYTHONPATH at the verified CCI R2 code.
import fit as r2
from stage1_design import SEED, digest, order_key


METHODS = ("Raw", "PCA", "EB", "IMR", "ReCA")
COMPONENTS = ("IMR", "LSO", "EB")
RIDGE = 1e-6
RANKS = (16, 32, 64, 128, 256, 512)
BETAS = (0, .025, .05, .1, .15, .2, .3, .5, .75, 1)
METRICS = ("r", "rmse", "fisher_z", "E")
BATCH = 256
EPOCHS = 80
BOOTSTRAPS = 10000


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def verify_source(audit, key):
    path = Path(audit["input_paths"][key])
    if digest(path) != audit["source_sha256"][key]:
        raise ValueError(f"Source file differs from cohort audit: {key}")
    return path


def target_rows(cases):
    return {i for c in cases for group in [c["reference"], *c["support"],
                                           *c.get("foreign_reference", [])] for i in group}


def well_responses(path, wanted, source, fit_ids=None, frozen=None):
    """Use own-plate controls and fit CP feature membership and scale on fitting wells."""
    header = pd.read_csv(path, nrows=0).columns
    if source == "GE":
        plate_key, type_key = "det_plate", "pert_type"
        feature_names = [c for c in header if c.endswith("_at")]
        if len(feature_names) != 977:
            raise ValueError("Raw BBBC047 GE must have 977 landmark probes")
    else:
        plate_key = "Metadata_Plate"
        type_key = "Metadata_broad_sample_type" if source == "LINCS" else "pert_type"
        feature_names = [c for c in header if c.startswith(("Cells_", "Nuclei_", "Cytoplasm_"))]
        if len(feature_names) < 1700:
            raise ValueError("Use the augmented well table prior to upstream variable selection")
    metadata_cols = [plate_key, type_key]
    if source != "LINCS":
        metadata_cols.append("control_type")
    columns = [*metadata_cols, *feature_names]
    dtypes = {c: np.float32 for c in feature_names}
    included = []
    for chunk in pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=1024):
        ctrl = chunk[type_key].eq("control")
        if source != "LINCS":
            ctrl &= chunk["control_type"].eq("negcon")
        included.append(chunk.loc[ctrl | chunk.index.isin(wanted)])
    frame = pd.concat(included).sort_index()
    if not wanted <= set(frame.index):
        raise ValueError("A frozen well row is missing")
    treatments = frame.loc[sorted(wanted)]
    if not treatments[type_key].eq("trt").all():
        raise ValueError("A frozen treatment row points to the wrong category")
    wanted_plates = set(treatments[plate_key])
    controls = frame.loc[frame[type_key].eq("control") & frame[plate_key].isin(wanted_plates)]
    if set(controls[plate_key]) != wanted_plates:
        raise ValueError("Missing own-plate controls")
    control_median = controls.groupby(plate_key)[feature_names].median()
    profiles = treatments[feature_names].to_numpy() - control_median.loc[treatments[plate_key]].to_numpy()
    if source == "GE":
        if not np.isfinite(profiles).all():
            raise ValueError("Nonfinite GE source response on the locked rows")
        return dict(zip(treatments.index, profiles)), None
    if frozen is None:
        fit_rows = treatments.index.isin(fit_ids)
        fit_plates = set(treatments.loc[fit_rows, plate_key])
        training = profiles[fit_rows]
        fit_control = controls.loc[controls[plate_key].isin(fit_plates)]
        centered = (fit_control[feature_names].to_numpy()
                    - control_median.loc[fit_control[plate_key]].to_numpy())
        centered = np.where(np.isfinite(centered), centered, np.nan)
        scale = 1.4826 * np.nanmedian(np.abs(centered), axis=0)
        keep = (np.isfinite(training).mean(axis=0) >= .8) & np.isfinite(scale) & (scale > 1e-6)
        frozen = {"features": np.asarray(feature_names)[keep].tolist(), "scale": scale[keep].tolist()}
    positions = [feature_names.index(c) for c in frozen["features"]]
    if not positions:
        raise ValueError("No retained Cell Painting features")
    z = profiles[:, positions] / np.asarray(frozen["scale"], dtype=np.float32)
    # A missing well feature contributes the fitted zero-effect center only
    # when other wells on that plate cannot supply the feature median.
    return {int(i): np.where(np.isfinite(x), x, np.nan) for i, x in zip(treatments.index, z)}, frozen


def read_npz(audit, key):
    with np.load(verify_source(audit, key), allow_pickle=False) as handle:
        return handle["delta"].astype(np.float32, copy=False)


def feature_mean(values, rows, treatment_rule=None):
    x = np.stack([values[i] for i in rows])
    if treatment_rule is not None:
        agg = np.nanmedian if treatment_rule == "median" else np.nanmean
        return np.nan_to_num(agg(x, axis=0), nan=0.0)
    v = x.mean(axis=0)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite archived response")
    return v


def materialize(cases, values, treatment_rule=None):
    ref = np.stack([feature_mean(values, c["reference"], treatment_rule) for c in cases])
    support = [
        np.stack([feature_mean(values, rows, treatment_rule) for rows in c["support"]])
        for c in cases
    ]
    ids = np.asarray([c.get("structure", c["compound"]) for c in cases])
    return support, ref, ids


def model(dim_in, dim_out, hidden):
    return nn.Sequential(
        nn.Linear(dim_in, hidden), nn.GELU(), nn.Linear(hidden, 32), nn.GELU(),
        nn.Linear(32, hidden), nn.GELU(), nn.Linear(hidden, dim_out),
    )


def weights(drugs, device):
    sizes = Counter(drugs)
    w = np.array([1 / sizes[d] for d in drugs], dtype=np.float32)
    return torch.as_tensor(w / w.mean(), device=device)


def fit_mlp(x, y, drugs, vx, vy, valid_drugs, width, device):
    torch.manual_seed(SEED)
    rng = torch.Generator(device=device).manual_seed(SEED)
    x, y, vx, vy = (torch.as_tensor(z, dtype=torch.float32, device=device) for z in (x, y, vx, vy))
    xc, xs = x.mean(0), x.std(0, correction=0).clamp_min(1e-6)
    yc, ys = y.mean(0), y.std(0, correction=0).clamp_min(1e-6)
    x, y, vx, vy = (x - xc) / xs, (y - yc) / ys, (vx - xc) / xs, (vy - yc) / ys
    w, vw = weights(drugs, device), weights(valid_drugs, device)
    net = model(x.shape[1], y.shape[1], width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-5,
                                  fused=device.type == "cuda")
    best_mse = float("inf")
    best = None
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for idx in torch.randperm(len(x), generator=rng, device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = ((net(x[idx]) - y[idx]).square().mean(1) * w[idx]).mean()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(part) for part in vx.split(2048)])
            mse = float(((pred - vy).square().mean(1) * vw).mean())
        if mse < best_mse:
            best_mse = mse
            best = {"network": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    "xcenter": xc.cpu(), "xscale": xs.cpu(), "ycenter": yc.cpu(), "yscale": ys.cpu(),
                    "width": width, "epoch": epoch, "val_normalized_mse": mse}
    if best is None:
        raise ValueError("No finite MLP checkpoint")
    return best


@torch.no_grad()
def predict_mlp(state, x, device):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    mean, scale, ymean, yscale = (state[k].to(device) for k in ("xcenter", "xscale", "ycenter", "yscale"))
    net = model(len(mean), len(ymean), state["width"]).to(device)
    net.load_state_dict(state["network"])
    net.eval()
    out = torch.cat([net((part - mean) / scale) for part in x.split(2048)])
    return out * yscale + ymean


def means(support, budget):
    return np.stack([q[:budget].mean(0) for q in support])


def noise_effect(support, scale):
    x = np.stack([s[:4] for s in support]) / scale
    noise = x.var(axis=1, ddof=1).mean(axis=1)
    effect = np.sqrt(np.maximum(np.square(x.mean(1)).mean(1) - noise / 4, 0))
    return noise, effect


def fit_estimators(train, valid, budget, width, device):
    xs, y, drugs = train
    vxs, vy, vd = valid
    x, vx = means(xs, budget), means(vxs, budget)
    if min(len(y), len(vy), len(set(drugs)), len(set(vd))) < 2:
        raise ValueError("Training or validation cohort is too small")
    lso_target = np.stack([
        np.vstack([s[budget:], ref[None, :]]).mean(0) for s, ref in zip(xs, y)
    ])
    imr = fit_mlp(x, y, drugs, vx, vy, vd, width, device)
    lso = fit_mlp(x, lso_target, drugs, vx, vy, vd, width, device)
    torch_x, torch_vx, torch_vy = (torch.as_tensor(z, device=device) for z in (x, vx, vy))
    mean, basis = r2.fit_pca(torch_x)
    dev_w = weights(vd, device)
    ranks = sorted({min(k, x.shape[1], len(x) - 1) for k in RANKS})
    losses = []
    for k in ranks:
        v = basis[:, :k]
        p = mean + ((torch_vx - mean) @ v) @ v.T
        losses.append(float(((p - torch_vy).square().mean(1) * dev_w).mean()))
    best_rank = ranks[int(np.argmin(losses))]
    groups = [
        (d, None, None, None, np.vstack([s, ref[None, :]]))
        for d, s, ref in zip(drugs, xs, y)
    ]
    center, noise, signal = r2.estimate_covariances(groups, device)
    eb = r2.eb_matrix(noise, signal, RIDGE, budget)
    p_imr, p_lso = (predict_mlp(state, vx, device) for state in (imr, lso))
    eb_center = center.float()
    p_eb = eb_center + (torch_vx - eb_center) @ eb
    gram = np.asarray(r2.gram((p_imr, p_lso, p_eb), torch_vy, dev_w))
    w, _ = r2.simplex(gram)
    n_dev = len(set(vd))
    w = (n_dev * np.asarray(w) + 1) / (n_dev + 3)
    scale = np.maximum(np.std(np.concatenate(xs, axis=0), axis=0), 1e-6)
    return {"imr": imr, "lso": lso, "eb_center": eb_center.cpu(), "eb_operator": eb.cpu(),
            "pca_center": mean.cpu(), "pca_basis": basis[:, :best_rank].cpu(),
            "pca_ranks": ranks, "pca_dev_mse": losses, "pca_rank": best_rank,
            "reca_weights": w.tolist(), "stratum_feature_scale": scale.tolist(),
            "num_identical_imr_lso_train_labels": int(np.all(y == lso_target, axis=1).sum())}


@torch.no_grad()
def estimate(state, x, device):
    imr, lso = (predict_mlp(state[name], x, device) for name in ("imr", "lso"))
    x = torch.as_tensor(x, device=device)
    center, basis, ec, eb = (
        state[name].to(device) for name in ("pca_center", "pca_basis", "eb_center", "eb_operator")
    )
    pca = center + ((x - center) @ basis) @ basis.T
    eb = ec + (x - ec) @ eb
    w = state["reca_weights"]
    reca = w[0] * imr + w[1] * lso + w[2] * eb
    return {name: value.cpu().numpy() for name, value in zip(METHODS, (x, pca, eb, imr, reca))}


def take(dataset, keep):
    return [v for v, ok in zip(dataset[0], keep) if ok], dataset[1][keep], dataset[2][keep]


def held_group(name, compounds, modulus):
    return np.asarray([int.from_bytes(order_key(name, d)[:8], "big") % modulus == 0
                       for d in compounds])


def ge_values(audit, cases, fields, role):
    if "ge_well_csv" in audit["input_paths"]:
        wanted = {i for c in cases for field in fields for i in c[field]}
        return well_responses(verify_source(audit, "ge_well_csv"), wanted, "GE")[0]
    return read_npz(audit, f"{role}_ge")


def ge_input(p0, ge):
    return np.concatenate([p0, ge], axis=1)


def fit_experiment(audit, design, assay, budget, device):
    is_lincs = audit["dataset"] == "LINCS"
    cp_key = "well_csv" if is_lincs else "cp_well_csv"
    train_cases, valid_cases = design["train"], design["valid"]
    preprocessing = None
    treatment_rule = None
    if assay == "joint":
        stack = held_group("stack", [c.get("structure", c["compound"]) for c in train_cases], 5)
        stack_dev = held_group("stack-development", [c.get("structure", c["compound"]) for c in valid_cases], 2)
    if cp_key in audit["input_paths"]:
        fit_cases = train_cases if assay == "curve" else [c for c, keep in zip(train_cases, ~stack) if keep]
        cp, preprocessing = well_responses(verify_source(audit, cp_key),
                                            target_rows(train_cases + valid_cases),
                                            "LINCS" if is_lincs else "CP", target_rows(fit_cases))
        train_values = valid_values = cp
        treatment_rule = "median" if is_lincs else "mean"
    else:
        train_values, valid_values = (read_npz(audit, key) for key in ("train_cp", "valid_cp"))
    train = materialize(train_cases, train_values, treatment_rule)
    valid = materialize(valid_cases, valid_values, treatment_rule)
    if assay == "curve":
        fitted = fit_estimators(train, valid, budget, 128 if is_lincs else 256, device)
        fitted["stratum_train_medians"] = [
            float(np.median(x)) for x in noise_effect(
                train[0], np.asarray(fitted["stratum_feature_scale"], dtype=np.float32))
        ]
    else:
        # Cross-modal mapper learns from compounds absent from all base fitting
        # and weight calibration. Validation is split by compound as well.
        fitted = fit_estimators(take(train, ~stack), take(valid, ~stack_dev), 1, 256, device)
        train_ge_cases = [c for c, keep in zip(train_cases, stack) if keep]
        valid_ge_cases = [c for c, keep in zip(valid_cases, stack_dev) if keep]
        train_values = ge_values(audit, train_ge_cases, ("ge",), "train")
        valid_values = ge_values(audit, valid_ge_cases, ("ge",), "valid")
        train_ge = np.stack([feature_mean(train_values, case["ge"]) for case in train_ge_cases])
        valid_ge = np.stack([feature_mean(valid_values, case["ge"]) for case in valid_ge_cases])
        train, valid = take(train, stack), take(valid, stack_dev)
        train_preds = estimate(fitted, means(train[0], 1), device)
        valid_preds = estimate(fitted, means(valid[0], 1), device)
        fit_bases = [train_preds[name] for name in ("Raw", "ReCA")]
        dev_bases = [valid_preds[name] for name in ("Raw", "ReCA")]
        tx = np.concatenate([ge_input(p, train_ge) for p in fit_bases])
        ty = np.concatenate([train[1] - p for p in fit_bases])
        vx = np.concatenate([ge_input(p, valid_ge) for p in dev_bases])
        vy = np.concatenate([valid[1] - p for p in dev_bases])
        mapper = fit_mlp(tx, ty, np.tile(train[2], 2), vx, vy, np.tile(valid[2], 2), 256, device)
        step = predict_mlp(mapper, vx, device).cpu().numpy()
        w = weights(np.tile(valid[2], 2), torch.device("cpu")).numpy()
        losses = [float((np.mean(np.square(beta * step - vy), axis=1) * w).mean()) for beta in BETAS]
        fitted["ge_mapper"] = mapper
        fitted["beta"] = BETAS[int(np.argmin(losses))]
        fitted["beta_dev_mse"] = dict(zip(map(str, BETAS), losses))
        fitted["mapper_compounds"] = [len(set(train[2])), len(set(valid[2]))]
    fitted["preprocessing"] = preprocessing
    return fitted


def pearson(left, right):
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    r = np.divide(np.sum(a * b, axis=-1), denom, out=np.zeros_like(denom), where=(denom > 0))
    return r.clip(-1, 1), denom == 0


def score_vectors(p, y, donors):
    r, constant = pearson(p, y)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    foreign = [
        np.arctanh(np.clip(pearson(x, f)[0], -0.999999, 0.999999)).mean()
        for x, f in zip(p, donors)
    ]
    rmse = np.sqrt(np.mean(np.square(p.astype(np.float64) - y), axis=1))
    return np.column_stack([r, rmse, z, z - foreign]), int(constant.sum())


def contrast_specs(assay, labels):
    if assay == "joint":
        raw_ge, reca_ge = ("Raw+GE", "ReCA+GE")
        return [
            ("GE after Raw", {raw_ge: 1, "Raw": -1}),
            ("GE after ReCA", {reca_ge: 1, "ReCA": -1}),
            ("ReCA effect with GE", {reca_ge: 1, raw_ge: -1}),
            ("ReCA effect without GE", {"ReCA": 1, "Raw": -1}),
            ("interaction", {reca_ge: 1, "ReCA": -1, raw_ge: -1, "Raw": 1}),
            *[(f"{m} correct GE minus {c}", {f"{m}+GE": 1, f"{m}+GE_{c}": -1})
              for m in ("Raw", "ReCA") for c in ("shuffle", "foreign")],
        ]
    specs = []
    for budget in sorted({int(x[0]) for x in labels}):
        token = f"{budget}R"
        specs.extend(
            (f"{token} {a} minus {b}", {f"{token} {a}": 1, f"{token} {b}": -1})
            for b, a in combinations(METHODS, 2)
        )
    for method in METHODS:
        for k in (2, 3, 4):
            specs.append((f"{method} {k}R minus {k-1}R",
                          {f"{k}R {method}": 1, f"{k-1}R {method}": -1}))
        for k in (2, 3):
            specs.append((f"{method} gain {k-1}->{k} minus gain {k}->{k+1}",
                          {f"{k}R {method}": 2, f"{k-1}R {method}": -1, f"{k+1}R {method}": -1}))
    return specs


def paired_tables(scores, specs, keep, ids, label):
    headers = list(scores)
    coefs = np.array([[d.get(name, 0) for name in headers] for _, d in specs])
    by_case = np.stack(list(scores.values()), axis=1)[keep]
    index = ids[keep]
    if len(set(index)) < 2:
        return []
    values = pd.DataFrame(by_case.reshape(len(index), -1), index=index).groupby(level=0).mean()
    n = len(values)
    arm = values.to_numpy().reshape(n, len(headers), len(METRICS))
    difference = np.einsum("ca,nam->ncm", coefs, arm)
    combo = np.concatenate([arm, difference], axis=1)
    flat = combo.reshape(n, -1)
    estimates = flat.mean(axis=0).reshape(-1, len(METRICS))
    boot, rng = [], np.random.default_rng(SEED)
    for start in range(0, BOOTSTRAPS, 256):
        multiplicity = rng.multinomial(n, np.ones(n) / n, size=min(256, BOOTSTRAPS - start))
        boot.append(multiplicity @ flat / n)
    bounds = np.quantile(np.concatenate(boot), (.025, .975), axis=0).reshape(2, -1, len(METRICS))
    result = []
    for i, name in enumerate(headers + [title for title, _ in specs]):
        for k, metric in enumerate(METRICS):
            result.append({
                "stratum": label, "kind": "arm" if i < len(headers) else "paired_difference",
                "label": name, "metric": metric, "value": estimates[i, k],
                "ci_low": bounds[0, i, k], "ci_high": bounds[1, i, k],
                "n_compounds": n, "n_conditions": len(index),
            })
    return result


def score(audit, design, assay, out, keep_for_freeze, device):
    cases = design["test"]
    budgets = (1, 2, 3, 4) if assay == "curve" else (1,)
    fits = []
    for k in budgets:
        meta = json_read(out / f"{k}R.fit.json")
        weight_file = out / f"{k}R.pt"
        if meta["inputs"] != keep_for_freeze or meta["sha256"] != digest(weight_file):
            raise ValueError(f"Fitting provenance mismatch at {k}R")
        fits.append(torch.load(weight_file, map_location="cpu", weights_only=True))
    is_lincs = audit["dataset"] == "LINCS"
    cp_key = "well_csv" if is_lincs else "cp_well_csv"
    treatment_rule = None
    if cp_key in audit["input_paths"]:
        if any(f["preprocessing"] != fits[0]["preprocessing"] for f in fits):
            raise ValueError("Cell Painting representation differs across budgets")
        cp = well_responses(verify_source(audit, cp_key), target_rows(cases),
                            "LINCS" if is_lincs else "CP", frozen=fits[0]["preprocessing"])[0]
        treatment_rule = "median" if is_lincs else "mean"
    else:
        cp = read_npz(audit, "test_cp")
    support, y, ids = materialize(cases, cp, treatment_rule)
    donors = [np.stack([feature_mean(cp, f, treatment_rule) for f in c["foreign_reference"]]) for c in cases]
    predictions = {}
    for k, state in zip(budgets, fits):
        estimates = estimate(state, means(support, k), device)
        if assay == "curve":
            predictions.update({f"{k}R {name}": vector for name, vector in estimates.items()})
        else:
            ge_matrix = ge_values(audit, cases, ("ge", "ge_shuffle", "ge_foreign"), "test")
            for method in ("Raw", "ReCA"):
                p = estimates[method]
                predictions[method] = p
                for field, suffix in (("ge", ""), ("ge_shuffle", "_shuffle"), ("ge_foreign", "_foreign")):
                    g = np.stack([feature_mean(ge_matrix, c[field]) for c in cases])
                    delta = predict_mlp(state["ge_mapper"], ge_input(p, g), device).cpu().numpy()
                    predictions[f"{method}+GE{suffix}"] = p + state["beta"] * delta
    scores, zero = {}, {}
    for label, p in predictions.items():
        if not np.isfinite(p).all():
            raise ValueError(f"Invalid predictions for {label}")
        scores[label], zero[label] = score_vectors(p, y, donors)
    table = pd.DataFrame({"compound": [c["compound"] for c in cases], "dose": [c["dose"] for c in cases],
                          "reference_plate": [c["reference_plate"] for c in cases],
                          "foreign_count": [len(c["foreign_reference"]) for c in cases]})
    if "structure" in cases[0]:
        table["bootstrap_cluster"] = ids
    strata = {"all": np.ones(len(cases), dtype=bool)}
    if assay == "curve":
        noise, effect = noise_effect(support, np.asarray(fits[0]["stratum_feature_scale"], dtype=np.float32))
        noise_cut, effect_cut = fits[0]["stratum_train_medians"]
        high_noise, high_effect = noise > noise_cut, effect > effect_cut
        table["noise"], table["effect"] = noise, effect
        for n in (False, True):
            for e in (False, True):
                strata[f"noise_{'high' if n else 'low'}__effect_{'strong' if e else 'weak'}"] = (
                    (high_noise == n) & (high_effect == e)
                )
    specs = contrast_specs(assay, predictions)
    combined = []
    for label, keep in strata.items():
        combined.extend(paired_tables(scores, specs, keep, ids, label))
    for name, values in scores.items():
        for j, metric in enumerate(METRICS):
            table[f"{name}::{metric}"] = values[:, j]
    table.to_csv(out / "per_condition.csv", index=False)
    pd.DataFrame(combined).to_csv(out / "paired.csv", index=False)
    # Repeat the key paired contrasts after leaving out each reference plate.
    if assay == "curve":
        checks = [(f"{m} 4R minus 1R", {f"4R {m}": 1, f"1R {m}": -1}) for m in METHODS]
    else:
        checks = [spec for spec in specs if spec[0] in ("GE after ReCA", "interaction")]
    relevant = {name for _, terms in checks for name in terms}
    sensitivity_scores = {name: values for name, values in scores.items() if name in relevant}
    plate_sensitivity = []
    for plate in sorted(table["reference_plate"].unique()):
        keep = table["reference_plate"].ne(plate).to_numpy()
        plate_sensitivity.extend(paired_tables(sensitivity_scores, checks, keep, ids, f"without_{plate}"))
    pd.DataFrame(plate_sensitivity).to_csv(out / "leave_one_reference_plate.csv", index=False)
    json_write(out / "SCORE_COMPLETE.json", {
        "n_conditions": len(cases), "constant_profile_pairs_scored_r_zero": zero,
        "stratum_counts": {k: int(mask.sum()) for k, mask in strata.items()},
        "bootstrap_rounds": BOOTSTRAPS,
        "bootstrap_unit": "InChIKey14 cluster" if "structure" in cases[0] else "compound, any doses averaged first",
        "outputs": {name: digest(out / name) for name in (
            "paired.csv", "per_condition.csv", "leave_one_reference_plate.csv")},
    })


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset", choices=("LINCS", "BBBC047"), required=True)
    parser.add_argument("--assay", choices=("curve", "joint"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if args.assay == "joint" and (args.budget != 1 or args.dataset != "BBBC047"):
        parser.error("the JOINT plan is BBBC047 at 1R")
    device = r2.device()
    design_path = args.metadata / f"{args.dataset}.design.json"
    audit_path = args.metadata / f"{args.dataset}.audit.json"
    provenance = {"audit": digest(audit_path), "design": digest(design_path),
                  "runner": digest(Path(__file__)), "r2_primitives": digest(Path(r2.__file__))}
    design = json_read(design_path)[args.assay]
    audit = json_read(audit_path)
    if audit["design_sha256"] != provenance["design"]:
        raise ValueError("Study plan differs from the metadata audit")
    if args.dataset == "BBBC047" and not {"cp_well_csv", "ge_well_csv"} <= set(audit["input_paths"]):
        raise ValueError("Use the locked metadata remapped to the raw BBBC047 well tables")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "score":
        score(audit, design, args.assay, args.out, provenance, device)
        return
    encoded = args.out / f"{args.budget}R.pt"
    receipt = args.out / f"{args.budget}R.fit.json"
    if receipt.exists():
        frozen = json_read(receipt)
        if frozen["sha256"] != digest(encoded) or frozen["inputs"] != provenance:
            raise ValueError("Existing checkpoint does not match this run")
        return
    state = fit_experiment(audit, design, args.assay, args.budget, device)
    temp = encoded.with_suffix(".part")
    torch.save(state, temp)
    temp.replace(encoded)
    fields = ("pca_rank", "reca_weights", "num_identical_imr_lso_train_labels",
              "beta", "mapper_compounds", "stratum_train_medians")
    parameters = {k: state[k] for k in fields if k in state}
    parameters.update(IMR_epoch=state["imr"]["epoch"], LSO_epoch=state["lso"]["epoch"], EB_ridge=RIDGE)
    json_write(receipt, {"sha256": digest(encoded), "inputs": provenance,
                         "component_order": COMPONENTS, "parameters": parameters})
    print(receipt, flush=True)


if __name__ == "__main__":
    run()
