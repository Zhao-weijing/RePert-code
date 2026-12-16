"""GPU-resident fits with the original Figure 5 architecture and minibatches."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Settings:
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    teacher_epochs: int = 80
    student_epochs: int = 40


def epoch_batches(sampler, generator, batch_size, device):
    # A DataLoader with num_workers=0 draws a base seed before iterating
    # RandomSampler. Keep that draw so the original shuffle is preserved.
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.tensor(list(sampler), device=device, dtype=torch.long).split(batch_size)


def model_output(model, inputs, batch_size):
    inputs = zip(*(tensor.split(batch_size) for tensor in inputs))
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*batch) for batch in inputs])


def optimize(model, inputs, targets, seed, epochs, settings, evaluate):
    device = targets.device
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(range(len(targets)), generator=generator)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    best_loss = float("inf")
    best_epoch = -1
    best = None
    for epoch in range(epochs):
        model.train()
        losses = []
        for indices in epoch_batches(sampler, generator, settings.batch_size, device):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(*(array[indices] for array in inputs))
            loss = (prediction - targets[indices]).square().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        if not torch.isfinite(torch.stack(losses)).all().item():
            raise FloatingPointError("Non-finite training loss")
        valid_loss = evaluate(model)
        if not np.isfinite(valid_loss):
            raise FloatingPointError("Non-finite validation loss")
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if best is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best)
    return best_loss, best_epoch


def inputs_on_device(split, stats, device):
    control = (split.control - stats["control_mean"]) / stats["control_scale"]
    return tuple(torch.as_tensor(x, device=device) for x in (control, split.fingerprint))


def fit_student(legacy, train, valid, train_y, valid_y, seed, settings, device):
    capacity = legacy.BASE.CAP
    legacy.BASE.LEGACY.set_seed(seed)
    stats = capacity.RF.branch_stats(train, train_y)
    model = capacity.StudentWidth(*legacy.DIMS).to(device)
    train_inputs = inputs_on_device(train, stats, device)
    valid_inputs = inputs_on_device(valid, stats, device)
    standardized = (train_y - stats["target_mean"]) / stats["target_scale"]
    targets = torch.as_tensor(standardized, device=device)
    valid_y64 = valid_y.astype(np.float64)

    def validate(model):
        prediction = model_output(model, valid_inputs, settings.batch_size).cpu().numpy()
        raw_prediction = prediction * stats["target_scale"] + stats["target_mean"]
        return float(np.mean(np.square(raw_prediction.astype(np.float64) - valid_y64)))

    loss, epoch = optimize(model, train_inputs, targets, seed, settings.student_epochs, settings, validate)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    return {"state_dict": state, "stats": stats}, loss, epoch


def fit_teacher(effect, train_x, train_y, valid_x, valid_y, seed, settings, device):
    effect.set_seed(seed)
    mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(train_x.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
    model = effect.CrossFitEffectNet(train_x.shape[1], 256, 32).to(device)

    def standardize(x):
        return torch.as_tensor((x - mean) / scale, device=device)

    valid_tensor = standardize(valid_x)
    valid_targets = standardize(valid_y)
    valid_chunks = valid_targets.split(settings.batch_size)

    def validate(model):
        prediction = model_output(model, (valid_tensor,), settings.batch_size)
        losses = torch.stack([
            (x - y).square().mean()
            for x, y in zip(prediction.split(settings.batch_size), valid_chunks)
        ]).cpu().tolist()
        return sum(loss * len(chunk) for loss, chunk in zip(losses, valid_chunks)) / len(valid_targets)

    loss, epoch = optimize(
        model, (standardize(train_x),), standardize(train_y), seed, settings.teacher_epochs, settings, validate
    )
    return model, mean, scale, loss, epoch


def predict_teacher(model, mean, scale, inputs, batch_size, device):
    x = torch.as_tensor((inputs - mean) / scale, device=device)
    return model_output(model, (x,), batch_size).cpu().numpy() * scale + mean
