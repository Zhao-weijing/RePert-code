"""Generate train-only ReCA targets and compare matched chemCPA group heads."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CELLS, LOCK_SEED, SEEDS, digest, read_json, stable, write_json, write_npz
from upstream.model import ComPert

ARMS = ("Raw", "ReCA-direct", "ReCA+Residual")
TEACHER_FOLDS = 5
TEACHER_EPOCHS = 60
NATIVE_EPOCHS = 40
GROUP_EPOCHS = 120
NATIVE_BATCH = 1024
GROUP_BATCH = 48
CHEMCPA_COMMIT = "43e830eb0958c54e4aa64442c17ec0fed19b3f15"
UPSTREAM_MODEL_SHA256 = "481fe1f447f1318e0446764d4dcfc8b7e6d6c21efe21cd156fceb8e693f75ae6"
HPARAMS = {
    "dim": 128, "autoencoder_width": 512, "autoencoder_depth": 2,
    "embedding_encoder_width": 128, "embedding_encoder_depth": 2,
    "dosers_width": 64, "dosers_depth": 2,
    "adversary_width": 128, "adversary_depth": 2,
}


def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CCI CUDA is required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def tensor(value, device):
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def array_file(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def cmp_weights(drugs, device):
    counts = Counter(drugs)
    return tensor([1.0 / counts[d] for d in drugs], device)


def teacher_fit(profiles, drugs, i_base, i_cal, i_outer, seed, dev):
    fit = tensor(profiles[i_base], dev)
    source = fit.reshape(-1, fit.shape[-1])
    held = fit.flip(dims=(1,)).reshape_as(source)
    mu = source.mean(dim=0)
    sd = source.std(dim=0, correction=0).clamp_min(1e-5)
    x, y = (source - mu) / sd, (held - mu) / sd
    q = cmp_weights(np.repeat(drugs[i_base], 2), dev)
    q /= q.mean()
    dim = source.shape[-1]
    torch.manual_seed(seed)
    generator = torch.Generator(device=dev).manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 128), nn.GELU(),
        nn.Linear(128, 512), nn.GELU(), nn.Linear(512, dim),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-5, fused=True)
    for _ in range(TEACHER_EPOCHS):
        for j in torch.randperm(len(x), device=dev, generator=generator).split(128):
            opt.zero_grad(set_to_none=True)
            loss = ((model(x[j]) - y[j]).square().mean(dim=1) * q[j]).mean()
            loss.backward()
            opt.step()

    # Same diagonal IMCEB formula as the archived two-repeat sci-Plex3 teacher.
    between = fit.mean(dim=1).var(dim=0, correction=0)
    within = fit.var(dim=1, correction=0).mean(dim=0)
    shrink = between / (between + within + 1e-8)

    @torch.no_grad()
    def candidates(raw):
        shape = raw.shape
        prediction = model(((raw - mu) / sd).reshape(-1, dim)).reshape(shape) * sd + mu
        return prediction, raw * shrink

    c = tensor(profiles[i_cal], dev)
    cal_i, cal_e = candidates(c)
    weights = cmp_weights(drugs[i_cal], dev)
    errors = []
    for tick in range(21):
        coefficient = tick / 20.0
        error = ((cal_i * coefficient + cal_e * (1 - coefficient) - c.flip(dims=(1,))) / sd).square().mean(dim=(1, 2))
        errors.append(float((error * weights).sum() / weights.sum()))
    winner = min(range(21), key=lambda i: (errors[i], i))
    w_imr = winner / 20.0
    i, e = candidates(tensor(profiles[i_outer], dev))
    prediction = w_imr * i + (1.0 - w_imr) * e
    return prediction.mean(dim=1).cpu().numpy(), {
        "IMR": w_imr, "aggregated_target_IMR": 0.0, "diagonal_IMCEB": 1.0 - w_imr,
        "calibration_normalized_mse": errors[winner], "calibration_grid": errors,
    }


def derive_targets(root, line):
    dev = gpu()
    base = root / "prepared" / line
    manifest = read_json(base / "development_complete.json")
    if digest(base / "train.npz") != manifest["profile_sha256"]["train"]:
        raise RuntimeError("Training profile checksum drift")
    with np.load(base / "train.npz", allow_pickle=False) as file:
        profiles, drugs = file["rep_delta"], file["drugs"]
    names = sorted(set(drugs), key=lambda d: stable("outer", line, d))
    index = {d: i % TEACHER_FOLDS for i, d in enumerate(names)}
    assembled = np.full(profiles[:, 0].shape, np.nan, dtype=np.float32)
    audits = []
    for fold in range(TEACHER_FOLDS):
        outer = {d for d in names if index[d] == fold}
        pool = sorted(set(names) - outer, key=lambda d: stable("inner", line, fold, d))
        n_val = max(3, len(pool) // 5)
        cal, base_drugs = set(pool[:n_val]), set(pool[n_val:])
        if any(a & b for a, b in ((outer, cal), (outer, base_drugs), (base_drugs, cal))):
            raise RuntimeError("Teacher fit, weights and OOF target drugs overlap")
        b, c, o = (np.flatnonzero(np.isin(drugs, list(group))) for group in (base_drugs, cal, outer))
        output, weights = teacher_fit(profiles, drugs, b, c, o, LOCK_SEED + fold, dev)
        assembled[o] = output
        audits.append({"fold": fold, "base_drugs": sorted(base_drugs), "calibration_drugs": sorted(cal),
                       "outer_target_drugs": sorted(outer), "n_outer_conditions": len(o), "weights": weights})
        print(line, "teacher fold", fold, len(o), weights["IMR"], flush=True)
    if not np.isfinite(assembled).all():
        raise RuntimeError("Incomplete or non-finite OOF training targets")
    raw = profiles.mean(axis=1)
    residual = raw - assembled
    if not np.allclose(raw, assembled + residual, atol=2e-6, rtol=1e-6):
        raise RuntimeError("Residual reconstruction failed")
    dest = root / "targets" / line
    write_npz(dest / "targets.npz", raw=raw, reca=assembled, residual=residual, drugs=drugs)
    write_json(dest / "targets_complete.json", {
        "design_sha256": manifest["design_sha256"], "training_file_sha256": manifest["profile_sha256"]["train"],
        "target_sha256": digest(dest / "targets.npz"), "folds": audits,
        "teacher": "two-repeat ReCA: MLP IMR plus diagonal IMCEB. Aggregated-target IMR equals IMR, so its duplicate weight is zero.",
        "oof_policy": "Both candidate fitting and simplex calibration exclude the target drug.",
        "raw_reca_mean_sq_diff": float(np.mean((raw - assembled) ** 2)),
    })


def make_core(weights, n_genes, dev):
    embedding = nn.Embedding.from_pretrained(weights, freeze=True)
    return ComPert(
        num_genes=n_genes, num_drugs=len(weights), num_covariates=[0],
        doser_type="amortized", device=str(dev), hparams=dict(HPARAMS),
        drug_embeddings=embedding, use_drugs_idx=True,
    ).to(dev)


def dose_transform(dose_nm):
    return torch.log1p(dose_nm * 0.001)


def count_drug_arrays(data, dev):
    drugs, map_ids = np.unique(data["drugs"], return_inverse=True)
    unique_fp = np.vstack([data["fp"][list(data["drugs"]).index(label)] for label in drugs])
    chemistry = tensor(np.vstack((np.zeros((1, unique_fp.shape[1]), dtype=np.float32), unique_fp)), dev)
    ids = torch.as_tensor(data["native_cond"], device=dev)
    drug_id = torch.as_tensor(map_ids + 1, device=dev)[ids.clamp_min(0)]
    drug_id = torch.where(ids < 0, 0, drug_id)
    dose = dose_transform(tensor(data["dose_nm"], dev))[ids.clamp_min(0)]
    dose = torch.where(ids < 0, 0, dose)
    return chemistry, drug_id, dose


def trainer_order(n, step, seed, dev):
    order = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(step):
        yield torch.randperm(n, generator=order, device=dev)


def warm_native(data, seed, dev):
    torch.manual_seed(seed)
    x = torch.as_tensor(data["native"], device=dev)
    features, ids, doses = count_drug_arrays(data, dev)
    core = make_core(features, x.shape[-1], dev)
    ae = [*core.encoder.parameters(), *core.decoder.parameters(),
          *core.dosers.parameters(), *core.drug_embedding_encoder.parameters()]
    auto = torch.optim.AdamW(ae, lr=0.0005, weight_decay=1e-5, fused=True)
    adv = torch.optim.AdamW(core.adversary_drugs.parameters(), lr=0.0005, weight_decay=1e-5, fused=True)
    n = 0
    losses = []
    core.train()
    for epoch, order in enumerate(trainer_order(len(x), NATIVE_EPOCHS, seed, dev), start=1):
        total, n_recon = torch.zeros((), device=dev), 0
        for rows in order.split(NATIVE_BATCH):
            if len(rows) == 1:
                continue
            y = x[rows].float()
            idx = ids[rows]
            drug_indicator = F.one_hot(idx, num_classes=len(features)).float()
            if n % 3 == 0:
                adv.zero_grad(set_to_none=True)
                with torch.no_grad():
                    latent = core.encoder(y)
                latent.requires_grad_(True)
                logits = core.adversary_drugs(latent)
                penalty = torch.autograd.grad(logits.sum(), latent, create_graph=True)[0].square().mean()
                loss = F.binary_cross_entropy_with_logits(logits, drug_indicator) + 3.0 * penalty
                loss.backward()
                adv.step()
            else:
                auto.zero_grad(set_to_none=True)
                core.adversary_drugs.requires_grad_(False)
                result, _, (basal, _, _) = core.predict(
                    y, drugs_idx=idx, dosages=doses[rows], return_latent_basal=True,
                )
                mean, variance = result.chunk(2, dim=1)
                recon = core.loss_autoencoder(mean, y, variance)
                nuisance = F.binary_cross_entropy_with_logits(core.adversary_drugs(basal), drug_indicator)
                loss = recon - 0.2 * nuisance
                loss.backward()
                nn.utils.clip_grad_norm_(ae, 1.0)
                auto.step()
                core.adversary_drugs.requires_grad_(True)
                total += recon.detach()
                n_recon += 1
            n += 1
        losses.append(float(total / n_recon))
        if epoch in (1, 20, NATIVE_EPOCHS):
            print("native", seed, epoch, losses[-1], flush=True)
    if not np.isfinite(losses).all():
        raise RuntimeError("Non-finite common native warm-up")
    return core.eval(), losses


class GroupChemCPA(nn.Module):
    """chemCPA's control encoder, molecular doser and decoder with a paired mean head."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.head = nn.Linear(HPARAMS["autoencoder_width"], 2 * core.num_genes)

    def drug_embedding(self, fp, dose):
        scale = self.core.dosers(torch.cat((fp, dose[:, None]), dim=1)).sigmoid()
        return self.core.drug_embedding_encoder(fp) * scale

    def decoder_hidden(self, x):
        for layer in list(self.core.decoder.network)[:-1]:
            x = layer(x)
        return x

    def forward(self, fp, dose, vehicle):
        z = self.core.encoder(vehicle)
        ctrl = self.drug_embedding(fp.new_zeros(1, fp.shape[-1]), dose.new_zeros(1))
        exposed = z[None, :, :] + self.drug_embedding(fp, dose)[:, None, :]
        control = self.decoder_hidden(z + ctrl).mean(dim=0)
        h = self.decoder_hidden(exposed.flatten(end_dim=1)).reshape(len(fp), len(z), -1).mean(dim=1)
        return self.head(h - control).reshape(len(fp), 2, self.core.num_genes)


def model_archive(path, state, **fields):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    torch.save({"state": {k: value.detach().cpu() for k, value in state.items()}, **fields}, temporary)
    temporary.replace(path)


def profile_inference(model, fp, dose, vehicle):
    return torch.cat([model(f, d, vehicle) for f, d in zip(fp.split(GROUP_BATCH), dose.split(GROUP_BATCH))], dim=0)


def train_group(init, labels, train, valid, panel, seed, dev):
    net = deepcopy(init)
    net.eval()  # BatchNorm moments learned once in the common native stage.
    fp, dose = tensor(train["fp"], dev), dose_transform(tensor(train["dose_nm"], dev))
    vx, vd = tensor(valid["fp"], dev), dose_transform(tensor(valid["dose_nm"], dev))
    vy = tensor(valid["rep_delta"].mean(axis=1), dev)
    label = tensor(labels, dev)
    q, qv = cmp_weights(train["drugs"], dev), cmp_weights(valid["drugs"], dev)
    q /= q.mean()
    z = tensor(train["rep_delta"].mean(axis=1), dev).std(dim=0, correction=0).clamp_min(0.2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=1e-5, fused=True)
    best, state, curve = math.inf, None, []
    for epoch, permutation in enumerate(trainer_order(len(fp), GROUP_EPOCHS, seed + 91, dev), start=1):
        for row in permutation.split(GROUP_BATCH):
            opt.zero_grad(set_to_none=True)
            prediction = net(fp[row], dose[row], panel)
            loss = (((prediction - label[row]) / z).square().mean(dim=(1, 2)) * q[row]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if epoch < 5 or epoch % 5:
            continue
        with torch.no_grad():
            preds = profile_inference(net, vx, vd, panel).sum(dim=1)
            mse = float(((preds - vy).square().mean(dim=1) * qv).sum() / qv.sum())
        curve.append({"epoch": epoch, "paired_raw_validation_mse": mse})
        if mse < best:
            best = mse
            state = (epoch, {name: value.detach().clone() for name, value in net.state_dict().items()})
    if state is None or not np.isfinite(best):
        raise RuntimeError("No valid matched-target checkpoint")
    return state[1], state[0], best, curve


def fit_student(root, line, seed):
    dev = gpu()
    prep = root / "prepared" / line
    deploy = read_json(prep / "development_complete.json")
    labels_path = root / "targets" / line
    targets = read_json(labels_path / "targets_complete.json")
    paths = {k: prep / f"{k}.npz" for k in ("train", "valid")}
    hashes = {k: digest(p) for k, p in paths.items()}
    if hashes != deploy["profile_sha256"] or hashes["train"] != targets["training_file_sha256"]:
        raise RuntimeError("Fit/development data changed")
    if digest(labels_path / "targets.npz") != targets["target_sha256"]:
        raise RuntimeError("Target archive drift")
    train, valid = (array_file(paths[r]) for r in ("train", "valid"))
    teacher = array_file(labels_path / "targets.npz")
    if set(train["drugs"]) & set(valid["drugs"]) or not np.array_equal(teacher["drugs"], train["drugs"]):
        raise RuntimeError("Split or training-target order differs")
    if not np.array_equal(valid["gene_ids"], train["gene_ids"]):
        raise RuntimeError("Gene panel mismatch")
    panel = tensor(train["native"][train["native_cond"] == -1], dev)
    directory = root / "fit" / line / str(seed)
    common_record = directory / "common.json"
    common_file = directory / "common.pt"
    if not common_record.exists():
        core, native_losses = warm_native(train, seed, dev)
        with torch.no_grad():
            # Check the direct descriptor path against the upstream indexed path.
            dose = tensor([0.5, 1.0], dev)
            ids = torch.tensor([1, 2], device=dev)
            u = core.compute_drug_embeddings_(drugs_idx=ids, dosages=dose)
            check = GroupChemCPA(core).to(dev).eval()
            v = check.drug_embedding(core.drug_embeddings(ids), dose)
            if not torch.allclose(u, v, atol=1e-6, rtol=1e-5):
                raise RuntimeError("Upstream chemical conditioning equality check failed")
        model_archive(common_file, core.state_dict())
        write_json(common_record, {"seed": seed, "native_losses": native_losses, "core_sha256": digest(common_file),
                                   "train_data_sha256": hashes["train"], "architecture": HPARAMS,
                                   "design_sha256": deploy["design_sha256"]})
    record = read_json(common_record)
    if record["core_sha256"] != digest(common_file) or record["train_data_sha256"] != hashes["train"]:
        raise RuntimeError("Common native pretraining artifact drift")
    common = torch.load(common_file, weights_only=True, map_location=dev)["state"]
    torch.manual_seed(seed + 19)
    core = make_core(common["drug_embeddings.weight"], train["native"].shape[-1], dev)
    core.load_state_dict(common)
    init = GroupChemCPA(core).to(dev).eval()
    raw, reca, residual = (teacher[k] for k in ("raw", "reca", "residual"))
    arm_labels = {
        "Raw": np.stack((raw / 2.0, raw / 2.0), axis=1),
        "ReCA-direct": np.stack((reca / 2.0, reca / 2.0), axis=1),
        "ReCA+Residual": np.stack((reca, residual), axis=1),
    }
    n_params = sum(p.numel() for p in init.parameters() if p.requires_grad)
    for arm in ARMS:
        marker = directory / (arm + ".json")
        if marker.exists():
            continue
        state, epoch, mse, curve = train_group(init, arm_labels[arm], train, valid, panel, seed, dev)
        checkpoint = directory / (arm + ".pt")
        model_archive(checkpoint, state, n_genes=train["native"].shape[-1])
        write_json(marker, {"seed": seed, "line": line, "arm": arm, "checkpoint_sha256": digest(checkpoint),
                            "common_core_sha256": record["core_sha256"], "targets_sha256": targets["target_sha256"],
                            "gene_ids_sha256": digest(paths["train"]), "fit_data_sha256": hashes,
                            "validation_curve": curve, "selected_epoch": epoch, "validation_mse": mse,
                            "n_parameters_equal_architecture": n_params, "total_group_epochs": GROUP_EPOCHS,
                            "native_epochs": NATIVE_EPOCHS, "design_sha256": deploy["design_sha256"]})
        print(line, seed, arm, "best", epoch, mse, flush=True)


def freeze_all(root, scoring_script):
    if digest(Path(__file__).parent / "upstream" / "model.py") != UPSTREAM_MODEL_SHA256:
        raise RuntimeError("Pinned upstream chemCPA model differs")
    arch, design_hash, checkpoints = {}, set(), {}
    for line in CELLS:
        for seed in SEEDS:
            keys, dims = set(), set()
            folder = root / "fit" / line / str(seed)
            for arm in ARMS:
                r = read_json(folder / (arm + ".json"))
                file = folder / (arm + ".pt")
                if r["checkpoint_sha256"] != digest(file) or r["arm"] != arm:
                    raise RuntimeError("Checkpoint SHA or branch label mismatch")
                keys.add(r["common_core_sha256"])
                dims.add(r["n_parameters_equal_architecture"])
                design_hash.add(r["design_sha256"])
                checkpoints[str(file.relative_to(root / "fit"))] = r["checkpoint_sha256"]
            if len(keys) != 1 or len(dims) != 1:
                raise RuntimeError("Neural arms do not have the same learner or budget")
            arch[f"{line}/{seed}"] = next(iter(dims))
    if len(design_hash) != 1:
        raise RuntimeError("Several experiment designs were mixed")
    write_json(root / "fit" / "fit_complete.json", {
        "design_sha256": design_hash.pop(), "checkpoint_sha256": checkpoints,
        "fit_code_sha256": digest(Path(__file__)), "scoring_script_sha256": digest(scoring_script),
        "chemCPA_commit": CHEMCPA_COMMIT, "upstream_model_sha256": UPSTREAM_MODEL_SHA256,
        "seeds": SEEDS, "cell_lines": CELLS, "arms": ARMS, "parameters": arch,
        "no_external_expression_pretraining": True, "total_matches": len(checkpoints),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("targets", "train", "freeze"))
    parser.add_argument("--line", choices=CELLS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--scoring-script", type=Path)
    args = parser.parse_args()
    if args.stage == "targets":
        derive_targets(args.root, args.line)
    elif args.stage == "train":
        fit_student(args.root, args.line, args.seed)
    else:
        freeze_all(args.root, args.scoring_script)


if __name__ == "__main__":
    main()
