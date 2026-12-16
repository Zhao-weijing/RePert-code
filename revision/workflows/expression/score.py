"""Score the locked five-arm comparison against withheld acquisition parents."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fit import COMPONENTS, METHODS, PairedRegressors, device, network_predictions
from prepare import SEED, digest, load_json, save_json

BOOTSTRAPS = 10_000
MATRIX_BOOTSTRAPS = 2_000
K_NEIGHBORS = 10
STRUCTURE_PRIMARY = ("gene_gene_r", "hallmark_r", "neighbors_overlap_at10")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise RuntimeError(f"No rows for {path.name}")
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_suffix(".partial")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def pair_arrays(npz, design, budget):
    queries = [q for q in design["pairs"] if len(q["support"]) >= budget]
    support, held, foreign = [], [], []
    index = {(drug, dose, plate): i for i, (drug, dose, plate) in enumerate(zip(npz["drug"], npz["dose"], npz["plate"]))}
    delta = npz["delta"]
    dose = design["fixed_dose"]
    for q in queries:
        ref = q["ref"]
        support.append([delta[index[q["drug"], dose, pl]] for pl in q["support"][:budget]])
        held.append(delta[index[q["drug"], dose, ref]])
        foreign.append([delta[index[donor, dose, ref]] for donor in q["foreign"]])
    return np.stack(support), np.stack(held), np.stack(foreign), queries


@torch.no_grad()
def predict(support, archive, budget, dev):
    support = torch.as_tensor(support, device=dev)
    mean = support.mean(dim=1)
    tag = str(budget)
    config = archive["options"][tag]
    model = PairedRegressors(mean.shape[1]).to(dev)
    model.load_state_dict(archive["model"])
    model.eval()
    f = archive["pca"][tag]
    c, basis = f["center"].to(dev), f["basis"].to(dev)
    pca = c + (mean - c) @ basis @ basis.T
    location = archive["eb_center"].to(dev)
    eb = location + (mean - location) @ archive["eb"][tag].to(dev)
    imr, agg = network_predictions(model, archive["imr_center"].to(dev), archive["imr_scale"].to(dev), support)
    components = (imr, agg, eb)
    weights = config["ReCA_weights"]
    reca = sum(weights[label] * v for label, v in zip(COMPONENTS, components))
    return (torch.stack((mean, pca, eb, imr, reca)).cpu().numpy(),
            np.asarray([float(w) for w in weights.values()]),
            [float((reca - v).abs().max().cpu()) for v in components])


def unit(x):
    x = x.astype(np.float64)
    x -= x.mean(axis=-1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def fisher(x):
    return np.arctanh(np.clip(x, -0.999999, 0.999999))


def topk(view, layouts=None):
    x = unit(view)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    if layouts is not None:
        sim[layouts[:, None] == layouts[None, :]] = -np.inf
    if (np.isfinite(sim).sum(axis=1) < K_NEIGHBORS).any():
        raise RuntimeError("Insufficient neighbors in frozen cohort")
    return np.argsort(-sim, axis=1, kind="stable")[:, :K_NEIGHBORS]


def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)


def scalar_scores(predictions, target, foreign, layouts):
    p, y, f = unit(predictions), unit(target), unit(foreign)
    same = np.einsum("mng,ng->mn", p, y)
    other = np.einsum("mng,nkg->mnk", p, f)
    rmse = np.sqrt(np.mean((predictions.astype(np.float64) - target) ** 2, axis=2))
    amplitude = np.linalg.norm(predictions.astype(np.float64), axis=2) / np.maximum(np.linalg.norm(target.astype(np.float64), axis=1), 1e-12)
    target_nn = topk(target)
    nn = np.array([overlap(topk(v), target_nn) for v in predictions])
    result = {
        "same_r": same.T, "foreign_r": other.mean(axis=2).T,
        "profile_RMSE": rmse.T, "specificity_E": (fisher(same) - fisher(other).mean(axis=2)).T,
        "response_norm_ratio": amplitude.T, "neighbors_overlap_at10": nn.T,
    }
    if all(np.sum(layouts != layout) >= K_NEIGHBORS for layout in np.unique(layouts)):
        target_external = topk(target, layouts)
        result["neighbors_cross_layout_at10"] = np.stack([
            overlap(topk(v, layouts), target_external) for v in predictions
        ], axis=1)
    return result


def resample(layouts, n, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(layouts)
    blocks = [np.flatnonzero(layouts == layout) for layout in unique]
    n_block = len(blocks)
    grouped = rng.multinomial(n_block, np.full(n_block, 1.0 / n_block), size=n)
    weights = np.zeros((n, len(layouts)), dtype=np.float64)
    for block_index, index in enumerate(blocks):
        multiplicity = grouped[:, block_index]
        for count in np.unique(multiplicity):
            if not count:
                continue
            rows = np.flatnonzero(multiplicity == count)
            weights[np.ix_(rows, index)] = rng.multinomial(count * len(index), np.full(len(index), 1.0 / len(index)), size=len(rows))
    return weights


def module_scores(views, weights, dev):
    w = torch.as_tensor(weights, dtype=torch.float64, device=dev)
    w = w / w.sum(dim=1, keepdim=True)
    x = torch.as_tensor(views[:-1], dtype=torch.float64, device=dev)
    y = torch.as_tensor(views[-1], dtype=torch.float64, device=dev)
    ax, ay = w @ x, w @ y
    var_x = (w @ x.square() - ax.square()).clamp_min(1e-20)
    var_y = (w @ y.square() - ay.square()).clamp_min(1e-20)
    r = (w @ (x * y) - ax * ay) / (var_x * var_y).sqrt()
    return r.clamp(-1.0, 1.0).permute(1, 0, 2).cpu().numpy()


def gene_scores(views, weights, dev):
    data = torch.as_tensor(views, dtype=torch.float64, device=dev)
    triangle = torch.triu_indices(data.shape[2], data.shape[2], offset=1, device=dev)
    rho, rmse = [], []
    for start in range(0, len(weights), 16):
        w = torch.as_tensor(weights[start:start + 16], dtype=torch.float64, device=dev)
        center = torch.einsum("bn,mng->bmg", w, data) / w.sum(dim=1)[:, None, None]
        weighted = (data[None, ...] - center[:, :, None, :]) * w.sqrt()[:, None, :, None]
        covariance = weighted.transpose(-1, -2) @ weighted
        sd = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-16).sqrt()
        i, j = triangle.unbind()
        r = covariance[:, :, i, j] / (sd[:, :, i] * sd[:, :, j])
        prediction, held = r[:, :-1], r[:, -1:]
        del covariance, weighted
        both = r - r.mean(dim=-1, keepdim=True)
        both /= both.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        rho.append((both[:, :-1] * both[:, -1:]).sum(dim=-1).cpu().numpy())
        rmse.append((prediction - held).square().mean(dim=-1).sqrt().cpu().numpy())
    return np.concatenate(rho), np.concatenate(rmse)


def intervals(draws):
    return np.quantile(draws, [0.025, 0.975], axis=0)


def statistics(predictions, target, foreign, queries, mapping, archive, budget, dev):
    layouts = np.array([q["layout"] for q in queries])
    blocks = np.unique(layouts)
    w = resample(layouts, BOOTSTRAPS, SEED + 100 * budget)
    # Row zero is always the observed cohort. The last rows omit one layout each.
    matrix_weights = np.vstack((np.ones(len(queries)), w[:MATRIX_BOOTSTRAPS], layouts != blocks[:, None]))
    all_weights = np.vstack((np.ones(len(queries)), w, layouts != blocks[:, None]))
    scaled = all_weights / all_weights.sum(axis=1, keepdims=True)

    observed = scalar_scores(predictions, target, foreign, layouts)
    all_results = {name: scaled @ values for name, values in observed.items()}
    views = np.concatenate((predictions, target[None]), axis=0)
    cols = [i for i, gene in enumerate(mapping["symbols"]) if gene]
    g, error = gene_scores(views[:, :, cols], matrix_weights, dev)
    del matrix_weights
    all_results["gene_gene_r"], all_results["gene_gene_RMSE"] = g, error

    standard = (views - archive["imr_center"].cpu().numpy()) / archive["imr_scale"].cpu().numpy()
    modules = sorted(mapping["modules"])
    activities = np.stack([standard[:, :, mapping["modules"][m]].mean(axis=2) for m in modules], axis=2)
    module_all = module_scores(activities, all_weights, dev)
    all_results["hallmark_r"] = module_all.mean(axis=2)
    points = {name: r[0] for name, r in all_results.items()}
    draws = {name: r[1:-len(blocks)] for name, r in all_results.items()}
    leave_out = {name: r[-len(blocks):] for name, r in all_results.items()}
    return points, draws, leave_out, observed, module_all, modules, blocks


def tables(points, draws, module_all, names, n_layout, budget, n_queries):
    metrics, contrasts, modules = [], [], []
    for name, values in points.items():
        low, high = intervals(draws[name])
        for i, label in enumerate(METHODS):
            metrics.append({
                "budget": budget, "method": label, "metric": name, "estimate": values[i],
                "ci_low": low[i], "ci_high": high[i], "n_drugs": n_queries,
                "n_layouts": n_layout, "n_bootstrap": len(draws[name]),
            })
        for i in range(1, len(METHODS)):
            for j in range(i):
                d = values[i] - values[j]
                b = draws[name][:, i] - draws[name][:, j]
                lo, hi = intervals(b)
                p = (1 + np.count_nonzero(np.abs(b - d) >= abs(d))) / (len(b) + 1)
                contrasts.append({
                    "budget": budget, "method": METHODS[i], "reference": METHODS[j], "metric": name,
                    "difference": d, "ci_low": lo, "ci_high": hi, "bootstrap_p": p, "p_holm_primary": "",
                    "n_drugs": n_queries, "n_layouts": n_layout, "n_bootstrap": len(b),
                })
    planned = sorted((row for row in contrasts if row["budget"] == 1 and row["method"] == "ReCA"
                      and row["reference"] in ("Raw", "PCA", "EB") and row["metric"] in STRUCTURE_PRIMARY),
                     key=lambda row: row["bootstrap_p"])
    cutoff = 0.0
    for i, row in enumerate(planned):
        cutoff = max(cutoff, min(1.0, (len(planned) - i) * row["bootstrap_p"]))
        row["p_holm_primary"] = cutoff
    module_draws = module_all[1:-n_layout]
    mod_low, mod_high = intervals(module_draws)
    for j, name in enumerate(names):
        for i, label in enumerate(METHODS):
            delta = module_all[0, i, j] - module_all[0, 0, j]
            lo, hi = intervals(module_draws[:, i, j] - module_draws[:, 0, j])
            modules.append({
                "budget": budget, "module": name, "method": label, "pearson_r": module_all[0, i, j],
                "ci_low": mod_low[i, j], "ci_high": mod_high[i, j], "delta_vs_raw": delta,
                "delta_ci_low": lo, "delta_ci_high": hi, "n_drugs": n_queries, "n_layouts": n_layout,
            })
    return metrics, contrasts, modules


def score(root, directory, output):
    design_path = root / "prepared/design.json"
    frozen = load_json(directory / "fit_complete.json")
    test_report = load_json(root / "prepared/score_materialized.json")
    data_path = root / "prepared/score_data.npz"
    if (digest(Path(__file__)) != frozen["score_code_sha256"]
            or digest(directory / "fitted.pt") != frozen["archive_sha256"]
            or digest(design_path) != frozen["design_sha256"]
            or test_report["design_sha256"] != frozen["design_sha256"]
            or digest(data_path) != test_report["data_sha256"]):
        raise RuntimeError("Scoring provenance verification failed")
    design = load_json(design_path)
    archive = torch.load(directory / "fitted.pt", map_location="cpu", weights_only=True)
    if archive["features"] != design["feature_map"]["probes"]:
        raise RuntimeError("Estimator and assay probes differ")
    output.mkdir(parents=True, exist_ok=False)
    all_metrics, all_contrasts, all_modules, sensitivity, per_drug, audit = [], [], [], [], [], {}
    dev = device()
    with np.load(data_path, allow_pickle=False) as data:
        if data["features"].tolist() != archive["features"]:
            raise RuntimeError("Scoring probe order differs")
        for budget in (1, 2):
            support, target, foreign, queries = pair_arrays(data, design, budget)
            print(f"Scoring {budget}R: {len(queries)} drugs", flush=True)
            prediction, _, distances = predict(support, archive, budget, dev)
            if not np.isfinite(prediction).all():
                raise RuntimeError("Non-finite prediction")
            pts, draws, leave_out, observed, module_all, names, blocks = statistics(
                prediction, target, foreign, queries, design["feature_map"], archive, budget, dev,
            )
            m, c, p = tables(pts, draws, module_all, names, len(blocks), budget, len(queries))
            all_metrics.extend(m)
            all_contrasts.extend(c)
            all_modules.extend(p)
            for k, q in enumerate(queries):
                for i, method in enumerate(METHODS):
                    per_drug.append({"budget": budget, "canonical_smiles": q["drug"], "layout": q["layout"], "method": method}
                                    | {name: a[k, i] for name, a in observed.items()})
            sensitivity.extend(
                {"budget": budget, "omitted_layout": block, "metric": name, "method": method, "estimate": a[b, i]}
                for name, a in leave_out.items() for b, block in enumerate(blocks) for i, method in enumerate(METHODS)
            )
            audit[str(budget)] = {"n_drugs": len(queries), "n_layouts": len(blocks),
                                  "n_hold_plates": len({q["ref"] for q in queries}),
                                  "n_support_plates": len({p for q in queries for p in q["support"][:budget]}),
                                  "query_count_by_layout": {b: sum(q["layout"] == b for q in queries) for b in blocks},
                                  "ReCA_component_max_abs_diff": dict(zip(COMPONENTS, distances)),
                                  "reca_weights": archive["options"][str(budget)]["ReCA_weights"]}
            np.savez_compressed(output / f"predictions_{budget}R.npz", predictions=prediction,
                                reference=target, foreign=foreign, support=support,
                                methods=np.array(METHODS), layouts=np.array([q["layout"] for q in queries]),
                                compounds=np.array([q["drug"] for q in queries]))
            print(f"Completed {budget}R metrics", flush=True)
    extra_modules = []
    for name, coverage in sorted(design["feature_map"]["coverage"].items()):
        extra_modules.append({"module": name, "n_library": coverage["n_library"], "n_measured": coverage["n_measured"],
                              "included": name in design["feature_map"]["modules"], "genes": "|".join(coverage["genes"])})
    for name, rows in (("metrics", all_metrics), ("contrasts", all_contrasts), ("hallmark", all_modules),
                       ("hallmark_coverage", extra_modules), ("leave_layout_out", sensitivity), ("per_drug", per_drug)):
        write_csv(output / f"{name}.csv", rows)
    save_json(output / "score_complete.json", {
        "design_sha256": frozen["design_sha256"], "archive_sha256": frozen["archive_sha256"],
        "score_code_sha256": frozen["score_code_sha256"], "score_data_sha256": test_report["data_sha256"],
        "cohort": audit, "metrics_definition": {
            "neighborhoods": "Overlap of each query's top ten other compounds in the same fixed gallery. The cross-layout sensitivity excludes the entire query layout.",
            "foreign": "Five different official test drugs at matching dose and exact physical slots, with profiles from the same held detection plate as the query.",
            "bootstrap": "Hierarchical paired resampling of layouts and then compounds within each sampled layout. Neighborhood gallery stays fixed. Same draws for methods. Centered bootstrap p-values and Holm across the nine 1R ReCA contrasts in the three primary structure endpoints.",
            "module": "Mean of train-standardized observed features, requiring at least five unambiguous genes per Hallmark set. Macro-average cross-compound Pearson correlations.",
            "amplitude": "Ratio of the estimated response norm to the held response norm.",
        },
        "results_sha256": {file.name: digest(file) for file in sorted(output.glob("*.csv"))},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.root, args.run, args.output)


if __name__ == "__main__":
    main()
