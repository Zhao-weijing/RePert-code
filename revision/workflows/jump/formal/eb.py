"""Full covariance ReC-EB from the R2/R3 estimator, with an FP64 stability audit."""

from pathlib import Path
import argparse

import torch

from data import BUDGETS, FOLDS, Inputs, code_id, device_setup, digest, fold_map, layout, read, repeat_means, save, write


RIDGES = (1e-6, 1e-5, 1e-4, 1e-3, .01, .03, .1, .3, 1., 3., 10., 30., 100.)


@torch.no_grad()
def covariance(train):
    # All five dev observations contribute to moments. This reproduces
    # r2_path_a/fit.py's within-condition noise and noise-adjusted mean covariance.
    reads = torch.cat((train.support, train.ref[:, None]), dim=1).double()
    n, k, d = reads.shape
    means = reads.mean(1)
    center = means.mean(0)
    centered = means - center
    residuals = (reads - means[:, None]).reshape(n * k, d)
    noise = residuals.T @ residuals / (n * (k - 1))
    signal = centered.T @ centered / n - noise / k
    return center, noise, signal


def operator(inverse, chol, values, vectors, budget):
    # W = inverse(L.T) Q G Q.T L.T in row-vector convention.
    pos = values.clamp_min(0)
    gain = pos / (pos + 1 / budget)
    return (inverse.T @ vectors * gain) @ (vectors.T @ chol.T), float(gain.max())


@torch.no_grad()
def fit_eb(train, cal, candidates):
    center, noise, signal = covariance(train)
    noise_eigen = torch.linalg.eigvalsh(noise)
    raw_low, raw_high = float(noise_eigen[0]), float(noise_eigen[-1])
    noise_scale = float(noise.diag().mean())
    eye = torch.eye(len(center), dtype=torch.float64, device=center.device)
    state = {}
    best = {}
    support = {k: repeat_means(cal.support, k) for k in BUDGETS}
    diagnostics = {
        "rows": int(len(train.ref)), "coordinates": len(center),
        "noise_eigen_min": raw_low, "noise_eigen_max": raw_high,
        "noise_rank_rel_1e8": int((noise_eigen > raw_high * 1e-8).sum()),
        "noise_condition_unregularized": raw_high / raw_low if raw_low > 0 else None,
        "mean_noise_variance": noise_scale, "ridges": [],
    }
    for ridge in candidates:
        lam = noise_scale * ridge
        chol = torch.linalg.cholesky(noise + lam * eye)
        inv = torch.linalg.solve_triangular(chol, eye, upper=False)
        white = inv @ signal @ inv.T
        values, vectors = torch.linalg.eigh((white + white.T) * .5)
        info = {"ridge_relative": ridge, "ridge_absolute": lam,
                "noise_condition": (raw_high + lam) / (raw_low + lam),
                "whitened_signal_min": float(values[0]), "whitened_signal_max": float(values[-1]),
                "negative_signal_eigenvalues_clipped": int((values < 0).sum()),
                "by_budget": {}}
        diagnostics["ridges"].append(info)
        for budget in BUDGETS:
            matrix, peak = operator(inv, chol, values, vectors, budget)
            source = support[budget]
            truth = cal.ref[:, None]
            estimate64 = center + (source.double() - center) @ matrix
            estimate32 = center.float() + (source - center.float()) @ matrix.float()
            if not torch.isfinite(estimate32).all():
                raise ValueError("The full covariance EB operator gave non-finite outputs")
            loss = float((estimate64 - truth).square().mean())
            info["by_budget"][str(budget)] = {
                "cal_MSE": loss,
                "max_generalized_shrinkage_gain": peak,
                "operator_frobenius_norm": float(torch.linalg.vector_norm(matrix)),
                "fp32_fp64_cal_rms": float((estimate32 - estimate64).square().mean().sqrt()),
            }
            if budget not in best or loss < best[budget]["cal_MSE"]:
                state[budget] = {"center": center.float(), "operator": matrix.float()}
                best[budget] = {"cal_MSE": loss, "ridge": ridge,
                                "boundary": ridge in (candidates[0], candidates[-1]),
                                "noise_condition": info["noise_condition"]}
        print(f"EB n={len(train.ref)} ridge={ridge:g} condition={info['noise_condition']:.6g}", flush=True)
    diagnostics["selected_by_budget"] = best
    return state, diagnostics


@torch.no_grad()
def estimate(state, x):
    center, operator = state["center"], state["operator"]
    return center + (x - center) @ operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("route", type=int, choices=(1, 2))
    args = parser.parse_args()
    device_setup()
    inputs = Inputs(args.base, args.route)
    directory = layout(args.base, args.route) / "eb_calibrated"
    directory.mkdir(exist_ok=True)
    receipt = directory / "EB_FIT_COMPLETE.json"
    provenance = {"inputs": inputs.provenance(), "estimator_files": {p: code_id()[p] for p in ("data.py", "eb.py")}}
    if receipt.exists():
        frozen = read(receipt)
        if frozen["provenance"] != provenance or any(digest(directory / p) != h for p, h in frozen["outputs"].items()):
            raise ValueError("EB receipt or checkpoint mismatch")
        return
    train, cal = (inputs.profiles(role) for role in ("train", "cal"))
    if train.features.tolist() != cal.features.tolist():
        raise ValueError("Feature order changed between train and calibration")
    assignment = fold_map(inputs.lock["roles"]["train"])
    states, detail = fit_eb(train, cal, RIDGES)
    diagnostics = {"full": detail, "folds": []}
    fold_predictions = {k: torch.empty_like(train.ref) for k in BUDGETS}
    oof_cal = {k: [] for k in BUDGETS}
    for fold in range(FOLDS):
        kept = assignment != fold
        held = train.support[~kept]
        fold_states, detail = fit_eb(train.subset(kept), cal, RIDGES)
        diagnostics["folds"].append({"fold": fold, "held": int((~kept).sum()), **detail})
        for k in BUDGETS:
            fold_predictions[k][~kept] = estimate(fold_states[k], held[:, :k].mean(1))
            oof_cal[k].append(estimate(fold_states[k], repeat_means(cal.support, k)).cpu())
    for k in BUDGETS:
        save(directory / f"budget{k}.pt", {
            "model": {n: v.cpu() for n, v in states[k].items()},
            "oof": fold_predictions[k].cpu(), "fold_cal": torch.stack(oof_cal[k]),
            "fold_map": assignment.cpu(),
        })
    write(directory / "EB_DIAGNOSTICS.json", diagnostics)
    names = [f"budget{k}.pt" for k in BUDGETS] + ["EB_DIAGNOSTICS.json"]
    write(receipt, {"provenance": provenance, "uses_test_profiles": False,
                    "ridge_grid": RIDGES, "selection_metric": "independent-calibration all-subset MSE; each fold separately",
                    "outputs": {p: digest(directory / p) for p in names}})


if __name__ == "__main__":
    main()
