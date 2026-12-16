"""Train the five R3 response estimators and generate cross-fitted JUMP supervision."""

from itertools import combinations
from pathlib import Path
import argparse

import numpy as np
import torch
from torch import nn

from data import BUDGETS, FOLDS, SEEDS, Inputs, code_id, device_setup, digest, fold_map, layout, load, read, repeat_means, save, write
from eb import estimate as apply_eb


WIDTH = 128
BATCH = 512
EPOCHS = 80


def network(in_features, out_features):
    return nn.Sequential(
        nn.Linear(in_features, WIDTH), nn.GELU(),
        nn.Linear(WIDTH, 32), nn.GELU(),
        nn.Linear(32, WIDTH), nn.GELU(),
        nn.Linear(WIDTH, out_features),
    )


def scaler(matrix):
    return matrix.mean(dim=0), matrix.std(dim=0, correction=0).clamp_min(1e-6)


@torch.no_grad()
def project_support(train, cal):
    x = train.flatten(0, 1).double()
    center = x.mean(0)
    x -= center
    values, vectors = torch.linalg.eigh(x.T @ x / len(x))
    vectors = vectors.flip(dims=(1,))
    cal_x = cal[0].double() - center
    cal_y = cal[1].double()[:, None] - center
    projected_x, projected_y = cal_x @ vectors, cal_y @ vectors
    base_loss = cal_y.square().mean()
    delta = (projected_x * (projected_x - 2 * projected_y)).mean(dim=(0, 1)) / len(center)
    losses = torch.cat((base_loss[None], base_loss + delta.cumsum(0))).cpu().numpy()
    if abs(losses[-1] - float((cal[0] - cal[1][:, None]).double().square().mean())) > 1e-6:
        raise ValueError("Full-rank PCA calibration must reconstruct Raw")
    rank = int(np.argmin(losses))
    detail = {"grid": "all integer ranks from 0 to p (inclusive)", "selected_rank": rank,
              "cal_MSE_by_rank": losses.tolist(), "maximum_rank": len(center),
              "selected_boundary": rank in (0, len(center)), "centered_covariance_eig_min": float(values[0]),
              "centered_covariance_eig_max": float(values[-1])}
    return {"center": center.float().cpu(), "basis": vectors[:, :rank].float().contiguous().cpu()}, detail


def labels(profiles, budget, use_lso):
    if not use_lso or budget == 4:
        return profiles.ref[:, None].expand(-1, len(list(combinations(range(4), budget))), -1)
    return torch.stack([
        torch.cat((profiles.support[:, [i for i in range(4) if i not in sub]], profiles.ref[:, None]), dim=1).mean(1)
        for sub in combinations(range(4), budget)
    ], dim=1)


def train_network(x, y, x_cal, y_cal):
    torch.manual_seed(SEEDS[0])
    generator = torch.Generator(device=x.device).manual_seed(SEEDS[0])
    d = x.shape[-1]
    x, y = x.reshape(-1, d), y.reshape(-1, d)
    x_cal, y_cal = x_cal.reshape(-1, d), y_cal.reshape(-1, d)
    xc, xs = scaler(x)
    yc, ys = scaler(y)
    x, y, x_cal, y_cal = (x - xc) / xs, (y - yc) / ys, (x_cal - xc) / xs, (y_cal - yc) / ys
    net = network(d, d).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-5, fused=True)
    best_loss = float("inf")
    best = None
    for epoch in range(1, EPOCHS + 1):
        for indices in torch.randperm(len(x), device=x.device, generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = (net(x[indices]) - y[indices]).square().mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            loss = float((net(x_cal) - y_cal).square().mean())
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite IMR or LSO calibration loss")
        if loss < best_loss:
            best_loss = loss
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
            best_epoch = epoch
    net.load_state_dict(best)
    state = {"network": {k: v.cpu() for k, v in best.items()}, "xc": xc.cpu(), "xs": xs.cpu(),
             "yc": yc.cpu(), "ys": ys.cpu(), "epoch": best_epoch, "cal_MSE_standardized": best_loss}
    return net, state


@torch.no_grad()
def apply_net(model, state, x):
    xc, xs, yc, ys = (state[k].cuda() for k in ("xc", "xs", "yc", "ys"))
    return model((x - xc) / xs) * ys + yc


@torch.no_grad()
def apply_estimator(state, x):
    predictions = {"Raw": x}
    center, basis = state["PCA"]["center"], state["PCA"]["basis"]
    predictions["PCA"] = center + ((x - center) @ basis) @ basis.T
    predictions["EB"] = apply_eb(state["EB"], x)
    for component in ("IMR", "LSO"):
        param = state[component]
        if param is None:  # At 4R the sole unused observation is the independent reference.
            predictions["LSO"] = predictions["IMR"]
        else:
            net = network(x.shape[-1], x.shape[-1]).cuda()
            net.load_state_dict(param["network"])
            predictions[component] = apply_net(net, param, x)
    predictions["ReCA"] = sum(weight * predictions[method]
                              for weight, method in zip(state["weights"], ("IMR", "LSO", "EB")))
    return predictions


def simplex(predictions, ref, n):
    residuals = torch.stack([p - ref[:, None] for p in predictions]).flatten(1).double()
    gram = ((residuals @ residuals.T) / residuals.shape[-1]).cpu().numpy()
    best = None
    # Enumerate the faces of the historical three-component MSE simplex.
    for size in range(1, 4):
        for index in combinations(range(3), size):
            block = gram[np.ix_(index, index)]
            kkt = np.block([[block, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
            solution = np.linalg.lstsq(kkt, [0.] * size + [1.], rcond=None)[0][:-1]
            if np.min(solution) < -1e-10 or np.sum(solution) <= 0:
                continue
            w = np.zeros(3)
            w[list(index)] = solution.clip(0)
            w /= w.sum()
            loss = float(w @ gram @ w)
            if best is None or loss < best[0] - 1e-12:
                best = (loss, w)
    raw = best[1]
    weight = (n * raw + 1) / (n + 3)
    return weight.tolist(), {"component_order": ["IMR", "LSO", "EB"], "unregularized": raw.tolist(),
                             "weights": weight.tolist(), "cal_MSE_before_pseudocount": best[0],
                             "cal_MSE": float(weight @ gram @ weight), "cal_error_gram": gram.tolist(),
                             "cal_structures": n, "pseudocount_per_component": 1}


def inspect_eb(directory, provenance, budget):
    receipt = read(directory / "EB_FIT_COMPLETE.json")
    p = directory / f"budget{budget}.pt"
    if receipt["provenance"]["inputs"] != provenance or receipt["uses_test_profiles"] or digest(p) != receipt["outputs"][p.name]:
        raise ValueError("The full-covariance EB input or checkpoint changed")
    return load(p), digest(directory / "EB_FIT_COMPLETE.json")


def train_models(base, route, budget):
    inputs = Inputs(base, route)
    directory = layout(base, route) / f"budget{budget}"
    directory.mkdir(exist_ok=True)
    provenance = {"inputs": inputs.provenance(), "code": {k: code_id()[k] for k in ("data.py", "estimators.py")}}
    finish = directory / "NEURAL_COMPLETE.json"
    model_path = directory / "neural.pt"
    if finish.exists():
        stamp = read(finish)
        if stamp["provenance"] != provenance or stamp["sha256"] != digest(model_path):
            raise ValueError("Existing neural-estimator checkpoint does not match its receipt")
        return

    train, cal = (inputs.profiles(role) for role in ("train", "cal"))
    if train.features.tolist() != cal.features.tolist():
        raise ValueError("Feature order changed between train and calibration")
    x, vx = repeat_means(train.support, budget), repeat_means(cal.support, budget)
    y, y_other = (labels(train, budget, lso) for lso in (False, True))
    validation = labels(cal, budget, False)
    state = {}
    state["PCA"], detail = project_support(x, (vx, cal.ref))
    print(f"Route {route} {budget}R full-grid PCA rank={detail['selected_rank']}/{detail['maximum_rank']}", flush=True)

    assignment = fold_map(inputs.lock["roles"]["train"])
    out = {m: torch.empty_like(train.ref) for m in ("IMR", "LSO")}
    cal_predictions = []
    neural = []
    components = (("IMR", y), ("LSO", y_other))
    for fold in (*range(FOLDS), "full"):
        keep = torch.ones_like(assignment, dtype=torch.bool) if fold == "full" else assignment != fold
        val = {}
        info = {"fold": fold, "training": int(keep.sum()), "held": int((~keep).sum())}
        for method, target in components:
            if method == "LSO" and budget == 4:
                val[method] = val["IMR"]
                out[method] = out["IMR"]
                if fold == "full":
                    state[method] = None
                info[method] = {"identical_target_and_model_as": "IMR"}
                continue
            net, param = train_network(x[keep], target[keep], vx, validation)
            val[method] = apply_net(net, param, vx).cpu()
            info[method] = {k: param[k] for k in ("epoch", "cal_MSE_standardized")}
            if fold == "full":
                state[method] = param
            else:
                out[method][~keep] = apply_net(net, param, x[~keep, 0])
        cal_predictions.append(val)
        neural.append(info)
        print(f"Route {route} {budget}R neural components fit {info}", flush=True)
    save(model_path, {"model": state, "out": {k: v.cpu() for k, v in out.items()}, "cal": cal_predictions,
                      "fold_map": assignment.cpu(), "raw_prefix": x[:, 0].contiguous().cpu(),
                      "fixed_cal_support": vx.cpu(), "cal_reference": cal.ref.cpu()})
    write(finish, {"provenance": provenance, "sha256": digest(model_path), "PCA": detail,
                   "neural": neural, "uses_test_profiles": False})


def finish_estimators(base, route, budget):
    inputs = Inputs(base, route)
    root = layout(base, route)
    directory = root / f"budget{budget}"
    receipt = directory / "ESTIMATION_FIT_COMPLETE.json"
    eb, eb_receipt = inspect_eb(root / "eb_calibrated", inputs.provenance(), budget)
    neural_path = directory / "neural.pt"
    neural_receipt = directory / "NEURAL_COMPLETE.json"
    lock = read(neural_receipt)
    if lock["uses_test_profiles"] or lock["provenance"]["inputs"] != inputs.provenance() or digest(neural_path) != lock["sha256"]:
        raise ValueError("The neural estimator checkpoint changed")
    source = {"inputs": inputs.provenance(), "EB_receipt": eb_receipt, "neural_receipt": digest(neural_receipt),
              "code": {k: code_id()[k] for k in ("data.py", "eb.py", "estimators.py")}}
    if receipt.exists():
        stamp = read(receipt)
        if stamp["provenance"] != source or any(digest(directory / p) != h for p, h in stamp["outputs"].items()):
            raise ValueError("Estimator seal changed")
        return
    net = load(neural_path)
    if not torch.equal(eb["fold_map"], net["fold_map"]):
        raise ValueError("OOF sources disagree on structure folds")
    state = net["model"]
    state["EB"] = eb["model"]
    teachers = {"Raw": net["raw_prefix"], "IMR": net["out"]["IMR"], "EB": eb["oof"],
                "ReCA": torch.empty_like(net["raw_prefix"])}
    detail = []
    for fold in (*range(FOLDS), "full"):
        cal = net["cal"][FOLDS if fold == "full" else fold]
        eb_cal = apply_eb(eb["model"], net["fixed_cal_support"]) if fold == "full" else eb["fold_cal"][fold]
        weights, audit = simplex((cal["IMR"], cal["LSO"], eb_cal),
                                 net["cal_reference"], len(net["cal_reference"]))
        audit["scope"] = fold
        detail.append(audit)
        if fold == "full":
            state["weights"] = weights
        else:
            mask = eb["fold_map"] == fold
            teachers["ReCA"][mask] = (weights[0] * teachers["IMR"][mask]
                                      + weights[1] * net["out"]["LSO"][mask]
                                      + weights[2] * teachers["EB"][mask])
    if not all(torch.isfinite(v).all() for v in teachers.values()):
        raise FloatingPointError("Non-finite OOF teacher target")
    save(directory / "estimators.pt", state)
    save(directory / "oof_teachers.pt", {**teachers, "fold_map": eb["fold_map"]})
    write(receipt, {"provenance": source, "uses_test_profiles": False, "budget": budget,
                    "reca": detail, "oof_fold_sizes": torch.bincount(eb["fold_map"].long()).cpu().tolist(),
                    "outputs": {p: digest(directory / p) for p in ("estimators.pt", "oof_teachers.pt")}})
    print(f"Route {route} {budget}R fit sealed; ReCA weights={state['weights']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("neural", "freeze"))
    parser.add_argument("base", type=Path)
    parser.add_argument("route", type=int, choices=(1, 2))
    parser.add_argument("budget", type=int, choices=BUDGETS)
    args = parser.parse_args()
    device_setup()
    action = train_models if args.action == "neural" else finish_estimators
    action(args.base, args.route, args.budget)


if __name__ == "__main__":
    main()
