"""Fit train-only GE estimators and calibrate from five compound-held-out folds."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import FOLDS, SEED, digest, key, load_json, save_json

PCA_RANKS = (8, 16, 32, 64, 128, 256, 512, 768, 977)
EB_RIDGES = (0.0001, 0.001, 0.01, 0.1)
METHODS = ("Raw", "PCA", "EB", "IMR", "ReCA")
EPOCHS = 80
BATCH = 256
COMPONENTS = ("IMR", "aggregated-target IMR", "full covariance EB")


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("Expected the CCI H100")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def open_fit(file):
    with np.load(file, allow_pickle=False) as data:
        values = data["delta"]
        features = data["features"].tolist()
        slots = defaultdict(lambda: defaultdict(list))
        for i, (drug, dose, layout, parent) in enumerate(zip(data["drug"], data["dose"], data["layout"], data["parent"])):
            slots[str(drug), str(dose), str(layout)][str(parent)].append(i)
    all_groups = []
    for (drug, dose, layout), by_parent in sorted(slots.items()):
        if len(by_parent) < 2:
            continue
        parents = sorted(by_parent)
        matrix = np.stack([np.median(values[by_parent[p]], axis=0) for p in parents])
        all_groups.append((drug, dose, layout, parents, matrix))
    drugs = sorted({group[0] for group in all_groups}, key=lambda d: key("fold", d))
    folds = {drug: i % FOLDS for i, drug in enumerate(drugs)}
    return all_groups, folds, features


def roles(groups, budget):
    supports, holds, aggregates, labels = [], [], [], []
    for drug, dose, layout, parents, values in groups:
        if len(parents) <= budget:
            continue
        for support in combinations(range(len(parents)), budget):
            unused = [i for i in range(len(parents)) if i not in support]
            held = min(unused, key=lambda i: key("held", budget, drug, dose, layout, *support, parents[i]))
            supports.append(values[list(support)])
            holds.append(values[held])
            aggregates.append(values[unused].mean(axis=0))
            labels.append(drug)
    if not labels:
        raise RuntimeError(f"No observations available at {budget}R")
    freqs = Counter(labels)
    weights = np.asarray([1.0 / freqs[drug] for drug in labels], dtype=np.float32)
    return np.stack(supports), np.stack(holds), np.stack(aggregates), labels, weights


class PairedRegressors(nn.Module):
    """Two independent GELU MLPs with matched initialization and support batches."""

    def __init__(self, dimension):
        super().__init__()
        dims = (dimension, 256, 32, 256, dimension)
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for incoming, outgoing in zip(dims[:-1], dims[1:]):
            bound = 1 / math.sqrt(incoming)
            weight = torch.empty(incoming, outgoing).uniform_(-bound, bound)
            bias = torch.empty(outgoing).uniform_(-bound, bound)
            self.weights.append(nn.Parameter(weight.repeat(2, 1, 1)))
            self.biases.append(nn.Parameter(bias.repeat(2, 1)))

    def forward(self, x):
        x = x.unsqueeze(0).expand(2, -1, -1)
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = torch.bmm(x, weight) + bias[:, None, :]
            if i < len(self.weights) - 1:
                x = F.gelu(x)
        return x


def fit_network(training, early_stopping, dev, seed, final_epochs=None):
    x, y, aggregated, _, weights = training
    x = torch.as_tensor(x[:, 0], device=dev)
    center, scale = x.mean(dim=0), x.std(dim=0, correction=0).clamp_min(1e-6)
    x = (x - center) / scale
    both_y = (torch.as_tensor(np.stack((y, aggregated)), device=dev) - center) / scale
    weights_t = torch.as_tensor(weights / weights.mean(), device=dev)
    torch.manual_seed(seed)
    generator = torch.Generator(device=dev).manual_seed(seed)
    net = PairedRegressors(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=1e-5, fused=True)
    best_loss, selected = [float("inf")] * 2, [0] * 2
    states = [None] * 2
    if early_stopping is not None:
        vx, vy, _, _, vw = early_stopping
        valid_x = (torch.as_tensor(vx[:, 0], device=dev) - center) / scale
        valid_y = (torch.as_tensor(vy, device=dev) - center) / scale
        val_weights = torch.as_tensor(vw, device=dev)
    epochs = max(final_epochs) if final_epochs is not None else EPOCHS
    for epoch in range(1, epochs + 1):
        shuffled = torch.randperm(len(x), generator=generator, device=dev)
        for rows in shuffled.split(BATCH):
            opt.zero_grad(set_to_none=True)
            losses = (net(x[rows]) - both_y[:, rows, :]).square().mean(dim=2)
            (losses * weights_t[rows]).mean(dim=1).sum().backward()
            opt.step()
        with torch.no_grad():
            if early_stopping is not None:
                prediction = torch.cat([net(part) for part in valid_x.split(2048)], dim=1)
                delta = (prediction - valid_y).square().mean(dim=2)
                valid_loss = ((delta * val_weights).sum(dim=1) / val_weights.sum()).tolist()
                keep = [i for i in range(2) if valid_loss[i] < best_loss[i]]
            else:
                keep = [i for i in range(2) if epoch == final_epochs[i]]
            for i in keep:
                selected[i] = epoch
                if early_stopping is not None:
                    best_loss[i] = valid_loss[i]
                states[i] = {name: field[i].detach().clone() for name, field in net.state_dict().items()}
        if early_stopping is not None and epoch - max(selected) >= 12:
            break
    if not all(states) or not all(selected):
        raise RuntimeError("A regressor did not produce a checkpoint")
    net.load_state_dict({name: torch.stack([state[name] for state in states]) for name in states[0]})
    return net.eval(), center, scale, selected, best_loss if early_stopping is not None else None


@torch.no_grad()
def network_predictions(net, center, scale, support):
    batch, budget, dim = support.shape
    samples = ((support - center) / scale).reshape(batch * budget, dim)
    fitted = torch.cat([net(part) for part in samples.split(2048)], dim=1)
    return fitted.reshape(2, batch, budget, dim).mean(dim=2) * scale + center


def fit_pca(x):
    center = x.mean(dim=0)
    x64 = (x - center).double()
    _, vectors = torch.linalg.eigh(x64.T @ x64 / len(x64))
    return center, vectors.flip(1).float()


def estimate_covariances(groups, dev):
    n = len(groups)
    matrices = [value.astype(np.float64) for _, _, _, _, value in groups]
    means = np.stack([m.mean(axis=0) for m in matrices])
    center = torch.as_tensor(means.mean(axis=0), device=dev)
    centered = torch.as_tensor(means, device=dev) - center
    residuals = torch.as_tensor(np.concatenate([
        (m - means[i]) / math.sqrt(len(m) - 1) for i, m in enumerate(matrices)
    ]), device=dev)
    correction = torch.as_tensor(np.concatenate([
        np.full(len(m), 1.0 / math.sqrt(len(m))) for m in matrices
    ]), device=dev)
    noise = residuals.T @ residuals / n
    residuals *= correction[:, None]
    signal = (centered.T @ centered - residuals.T @ residuals) / n
    return center, noise, signal


def eb_matrix(noise, signal, ridge, budget):
    eye = torch.eye(noise.shape[0], dtype=noise.dtype, device=noise.device)
    chol = torch.linalg.cholesky(noise + ridge * noise.diag().mean() * eye)
    inv = torch.linalg.solve_triangular(chol, eye, upper=False)
    white = inv @ signal @ inv.T
    eig, vec = torch.linalg.eigh((white + white.T) * 0.5)
    pos = eig.clamp_min(0.0)
    gain = pos / (pos + 1.0 / budget)
    operator = (inv.T @ vec * gain) @ (vec.T @ chol.T)
    return operator.float()


def squared_sums(error, w):
    return float((error.double().square().mean(dim=1) * w).sum())


def pca_calibration(x, y, w, center, basis):
    x_scores = (x - center) @ basis
    y_scores = (y - center) @ basis
    baseline = squared_sums(y - center, w)
    delta = (x_scores.double().square() - 2.0 * x_scores.double() * y_scores).T @ w / x.shape[1]
    cumulated = delta.cumsum(dim=0)
    return [float(cumulated[min(k, len(cumulated)) - 1]) + baseline for k in PCA_RANKS]


def gram(predictions, y, matter):
    errors = torch.stack([prediction - y for prediction in predictions], dim=0).double()
    errors = (errors * (matter / y.shape[1]).sqrt()[None, :, None]).flatten(start_dim=1)
    return (errors @ errors.T).cpu().tolist()


def simplex(gram_matrix):
    best = None
    for n in range(1, 4):
        for ix in combinations(range(3), n):
            q = gram_matrix[np.ix_(ix, ix)]
            kkt = np.block([[q, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
            rhs = np.array([0.0] * n + [1.0])
            partial = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:-1]
            if np.min(partial) < -1e-10 or np.sum(partial) <= 0:
                continue
            w = np.zeros(3)
            w[list(ix)] = np.maximum(0.0, partial)
            w /= w.sum()
            value = float(w @ gram_matrix @ w)
            if best is None or value < best[0] - 1e-12:
                best = (value, w)
    if best is None:
        raise RuntimeError("Unable to fit ReCA simplex")
    return best[1].tolist(), best[0]


def run_fold(groups, grouping, fold, directory, dev):
    train = [group for group in groups if grouping[group[0]] != fold]
    held = [group for group in groups if grouping[group[0]] == fold]
    train_drugs = sorted({g[0] for g in train}, key=lambda drug: key("inner", fold, drug))
    inner_valid = set(train_drugs[:max(1, len(train_drugs) // 10)])
    inner_train = [g for g in train if g[0] not in inner_valid]
    inner_test = [g for g in train if g[0] in inner_valid]
    if {g[0] for g in train}.intersection(g[0] for g in held):
        raise RuntimeError("OOF chemicals overlap")
    print(f"Fold {fold} train {len(train_drugs)} drugs, inner {len(inner_valid)}, outer {len({g[0] for g in held})}", flush=True)
    model, location, scale, epoch, loss = fit_network(roles(inner_train, 1), roles(inner_test, 1), dev, SEED + fold)
    center, noise, signal = estimate_covariances(train, dev)
    result = {"fold": fold, "epochs": epoch, "inner_normalized_mse": loss, "n_drugs_fit_pool": len(train_drugs),
              "n_drugs_inner_validation": len(inner_valid), "n_drugs_outer": len({g[0] for g in held}),
              "n_fit_conditions_gte3": sum(len(g[-1]) >= 3 for g in train), "budgets": {}}
    for budget in (1, 2):
        train_support = torch.as_tensor(roles(train, budget)[0], device=dev).mean(dim=1)
        support, y, _, drugs, w = roles(held, budget)
        support_t = torch.as_tensor(support, device=dev)
        x, truth, w = support_t.mean(dim=1), torch.as_tensor(y, device=dev), torch.as_tensor(w, device=dev, dtype=torch.float64)
        pca = fit_pca(train_support)
        imr, agg = network_predictions(model, location, scale, support_t)
        grams = []
        for ridge in EB_RIDGES:
            eb = center.float() + (x - center.float()) @ eb_matrix(noise, signal, ridge, budget)
            grams.append(gram((imr, agg, eb), truth, w))
        result["budgets"][str(budget)] = {
            "n_drugs": len(set(drugs)), "n_oof_examples": len(drugs),
            "PCA_squared_sum": pca_calibration(x, truth, w, *pca),
            "Raw_squared_sum": squared_sums(x - truth, w), "simplex_gram_sums": grams,
        }
    save_json(directory / f"fold_{fold}.json", result)
    print(f"Fold {fold} frozen {epoch}", flush=True)


def finish(groups, features, fields, directory, dev, manifest, fit_file, code_hash):
    outer = [load_json(directory / f"fold_{i}.json") for i in range(FOLDS)]
    epochs = [int(np.median([r["epochs"][i] for r in outer])) for i in range(2)]
    options, pca, eb = {}, {}, {}
    center, noise, signal = estimate_covariances(groups, dev)
    for budget in (1, 2):
        score = [r["budgets"][str(budget)] for r in outer]
        count = sum(r["n_drugs"] for r in score)
        pca_curve = np.sum([r["PCA_squared_sum"] for r in score], axis=0) / count
        matrices = np.sum([r["simplex_gram_sums"] for r in score], axis=0) / count
        selected_pca = int(np.argmin(pca_curve))
        selected_eb = int(np.argmin(matrices[:, 2, 2]))
        weights, loss = simplex(matrices[selected_eb])
        options[str(budget)] = {
            "PCA_rank": PCA_RANKS[selected_pca], "EB_relative_ridge": EB_RIDGES[selected_eb],
            "ReCA_weights": dict(zip(COMPONENTS, weights)), "compound_equal_oof_MSE": {
                "Raw": sum(r["Raw_squared_sum"] for r in score) / count,
                "PCA": float(pca_curve[selected_pca]), "IMR": float(matrices[selected_eb, 0, 0]),
                "aggregated-target IMR": float(matrices[selected_eb, 1, 1]),
                "EB": float(matrices[selected_eb, 2, 2]), "ReCA": loss},
            "PCA_rank_oof_MSE": dict(zip(PCA_RANKS, pca_curve.tolist())),
            "EB_ridge_oof_MSE": dict(zip(EB_RIDGES, matrices[:, 2, 2].tolist())),
            "n_oof_drugs": count,
        }
        support = torch.as_tensor(roles(groups, budget)[0], device=dev).mean(dim=1)
        location, basis = fit_pca(support)
        pca[str(budget)] = {"center": location.cpu(), "basis": basis[:, :PCA_RANKS[selected_pca]].cpu().contiguous()}
        eb[str(budget)] = eb_matrix(noise, signal, EB_RIDGES[selected_eb], budget).cpu()
    print(json.dumps(options, indent=2), flush=True)
    model, location, scale, _, _ = fit_network(roles(groups, 1), None, dev, SEED, final_epochs=epochs)
    archive_file = directory / "fitted.pt"
    if archive_file.exists():
        raise FileExistsError(archive_file)
    archive_tmp = archive_file.with_suffix(".partial")
    torch.save({
        "model": {name: val.cpu() for name, val in model.state_dict().items()},
        "imr_center": location.cpu(), "imr_scale": scale.cpu(), "pca": pca,
        "eb": eb, "eb_center": center.float().cpu(), "options": options, "features": features,
    }, archive_tmp)
    archive_tmp.replace(archive_file)
    save_json(directory / "fit_complete.json", {
        "design_sha256": manifest["design_sha256"], "fit_data_sha256": digest(fit_file),
        "archive_sha256": digest(archive_file), "fit_code_sha256": digest(Path(__file__)),
        "score_code_sha256": code_hash, "options": options, "epochs": dict(zip(COMPONENTS[:2], epochs)),
        "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(dev),
        "n_train_groups": len(groups), "n_train_drugs_with_repeats": len(fields),
        "repeat_histogram": dict(Counter(len(g[-1]) for g in groups)),
        "fold_assignment_sha256": digest(directory / "compound_folds.json"),
        "2R_policy": "PCA and covariance EB use the same two-support mean. IMR and aggregated-target IMR each average the predictions of their two individual independent inputs. ReCA is calibrated on train OOF 2R rows.",
    })
    print(f"Fit frozen {archive_file}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fit_file", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("assign", "fold", "finish"))
    parser.add_argument("--fold", type=int, choices=range(FOLDS))
    parser.add_argument("--score-code", type=Path)
    args = parser.parse_args()
    manifest = load_json(args.fit_file.parent / "fit_materialized.json")
    if digest(args.fit_file) != manifest["data_sha256"]:
        raise RuntimeError("Training file integrity check failed")
    groups, folds, features = open_fit(args.fit_file)
    args.directory.mkdir(parents=True, exist_ok=True)
    fold_path = args.directory / "compound_folds.json"
    if args.stage == "assign":
        save_json(fold_path, folds)
        print(f"Assigned {len(folds)} train drugs to {FOLDS} folds")
        return
    if load_json(fold_path) != folds:
        raise RuntimeError("Fold assignment changed")
    dev = device()
    if args.stage == "fold":
        if args.fold is None:
            raise ValueError("Specify --fold")
        run_fold(groups, folds, args.fold, args.directory, dev)
    else:
        if args.score_code is None:
            raise ValueError("The scoring code must be frozen before releasing references")
        finish(groups, features, folds, args.directory, dev, manifest, args.fit_file, digest(args.score_code))


if __name__ == "__main__":
    main()
