"""Evaluate frozen sci-Plex3 students on the same sealed raw references."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from fit import ARMS, GroupChemCPA, array_file, dose_transform, gpu, make_core, profile_inference, tensor
from prepare import CELLS, LOCK_SEED, SEEDS, digest, read_json, stable, write_json, write_npz

DRAWS = 10_000
METRICS = ("delta_pcc", "delta_rmse", "delta_mse", "full_pcc", "foreign_pcc", "specificity_E", "response_norm_ratio")
DIAGNOSTIC = "exact_plate_pair_E"


def atomic_csv(path, records):
    fields = list(dict.fromkeys(k for rec in records for k in rec))
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        out.writerows(records)
    temp.replace(path)


def vectors(array):
    data = np.asarray(array, dtype=np.float64).copy()
    data -= data.mean(axis=1, keepdims=True)
    size = np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
    return data / size


def z(x):
    return np.arctanh(np.clip(x, -0.999999, 0.999999))


def response_values(estimate, data):
    target = data["rep_delta"].mean(axis=1).astype(np.float64)
    baseline = data["rep_control"].mean(axis=1)
    predict_unit, truth_unit = vectors(estimate), vectors(target)
    pcc = (predict_unit * truth_unit).sum(axis=1)
    ranking = predict_unit @ truth_unit.T
    foreign = (data["dose_nm"][:, None] == data["dose_nm"][None, :]) & (data["drugs"][:, None] != data["drugs"][None, :])
    pair = foreign & np.all(data["plates"][:, None, :] == data["plates"][None, :, :], axis=2)
    if np.any(foreign.sum(axis=1) == 0):
        raise RuntimeError("No other sealed compound at a matched dose")
    same_dose = (ranking * foreign).sum(axis=1) / foreign.sum(axis=1)
    foreign_z = (z(ranking) * foreign).sum(axis=1) / foreign.sum(axis=1)
    pair_z = (z(ranking) * pair).sum(axis=1) / np.maximum(1, pair.sum(axis=1))
    exact = np.where(pair.sum(axis=1) >= 2, z(pcc) - pair_z, np.nan)
    mse = ((estimate - target) ** 2).mean(axis=1)
    return {
        "delta_pcc": pcc, "delta_rmse": np.sqrt(mse), "delta_mse": mse,
        "full_pcc": (vectors(estimate + baseline) * vectors(target + baseline)).sum(axis=1),
        "foreign_pcc": same_dose, "specificity_E": z(pcc) - foreign_z,
        "response_norm_ratio": np.linalg.norm(estimate, axis=1) / np.maximum(np.linalg.norm(target, axis=1), 1e-12),
        DIAGNOSTIC: exact,
    }


@torch.no_grad()
def infer(path, test, panel, dev):
    checkpoint = torch.load(path, weights_only=True, map_location=dev)
    state = checkpoint["state"]
    core = make_core(state["core.drug_embeddings.weight"], checkpoint["n_genes"], dev)
    student = GroupChemCPA(core).to(dev)
    student.load_state_dict(state)
    student.eval()
    fp, dose = tensor(test["fp"], dev), dose_transform(tensor(test["dose_nm"], dev))
    return profile_inference(student, fp, dose, panel).cpu().numpy()


def collect(root, output, fit_notice, design, dev):
    condition_values, seed_values, availability = {}, {}, {}
    for line in CELLS:
        prepared = root / "prepared" / line
        notice = read_json(prepared / "test_complete.json")
        seen = read_json(prepared / "development_complete.json")
        if notice["design_sha256"] != fit_notice["design_sha256"] or seen["design_sha256"] != notice["design_sha256"]:
            raise RuntimeError("Test manifest disagrees with the checkpoint")
        if digest(prepared / "test.npz") != notice["profile_sha256"]["test"]:
            raise RuntimeError("Held references drifted")
        test = array_file(prepared / "test.npz")
        train = array_file(prepared / "train.npz")
        valid = array_file(prepared / "valid.npz")
        sealed = {p for name in CELLS for p in design["cells"][name]["test_plates"]}
        if (set(test["drugs"]) & (set(train["drugs"]) | set(valid["drugs"]))
                or sealed.intersection(train["plates"].flatten()) or sealed.intersection(valid["plates"].flatten())
                or not set(test["plates"].flatten()).issubset(sealed)
                or not np.array_equal(test["gene_ids"], train["gene_ids"])):
            raise RuntimeError("Drug, board or gene-panel mismatch")
        panel = tensor(train["native"][train["native_cond"] == -1], dev)
        models, raw_scores = [], {}
        for arm in ARMS:
            score_rows = []
            preds = []
            for seed in SEEDS:
                model = f"{line}/{seed}/{arm}.pt"
                path = root / "fit" / model
                if digest(path) != fit_notice["checkpoint_sha256"][model]:
                    raise RuntimeError("A frozen checkpoint differs")
                heads = infer(path, test, panel, dev)
                estimate = heads.sum(axis=1).astype(np.float64)
                if not np.isfinite(estimate).all():
                    raise RuntimeError("Non-finite held prediction")
                value = response_values(estimate, test)
                preds.append(heads)
                score_rows.append(value)
                seed_values[line, arm, seed] = value
            models.append(np.stack(preds))
            raw_scores[arm] = {m: np.mean([n[m] for n in score_rows], axis=0) for m in score_rows[0]}
        condition_values[line] = (test["drugs"], test["dose_nm"], test["plates"], raw_scores)
        availability[line] = {"n_conditions": len(test["dose_nm"]), "n_drugs": len(set(test["drugs"])),
                              "n_same_pair_foreign_eligible": int(np.isfinite(raw_scores["Raw"][DIAGNOSTIC]).sum()),
                              "n_reference_plates": len(set(test["plates"].flatten()))}
        write_npz(output / f"predictions_{line}.npz", heads=np.stack(models), test_reference=test["rep_delta"],
                  test_control=test["rep_control"], dose_nm=test["dose_nm"], drugs=test["drugs"], arms=np.array(ARMS),
                  seeds=np.array(SEEDS), plates=test["plates"])
        print(line, availability[line], flush=True)
    return condition_values, seed_values, availability


def drug_means(data, metric, omit_plate=None):
    result = {}
    for line, (names, _doses, plates, values) in data.items():
        drug_rows = defaultdict(list)
        for i, name in enumerate(names):
            if omit_plate is None or omit_plate not in plates[i]:
                if np.isfinite(values["Raw"][metric][i]):
                    drug_rows[name].append(i)
        result[line] = {drug: [float(values[arm][metric][ids].mean()) for arm in ARMS] for drug, ids in sorted(drug_rows.items())}
    return result


def ci(value):
    return np.nanquantile(value, (0.025, 0.975), axis=0)


def intervals(data, metric):
    per_line = drug_means(data, metric)
    drug_list = sorted({d for mapping in per_line.values() for d in mapping})
    universe = {drug: i for i, drug in enumerate(drug_list)}
    rng = np.random.default_rng(stable("B-bootstrap", metric))
    w = rng.multinomial(len(universe), np.full(len(universe), 1.0 / len(universe)), size=DRAWS)
    strata = {}
    for line, mapping in per_line.items():
        if not mapping:
            continue
        vals = np.array(list(mapping.values()))
        level = w[:, [universe[d] for d in mapping]]
        n = level.sum(axis=1)
        # Very rare draws can omit all drugs in one line.
        draws = np.divide(level @ vals, n[:, None], out=np.full((DRAWS, len(ARMS)), np.nan),
                          where=n[:, None] > 0)
        strata[line] = (vals.mean(axis=0), draws, len(vals))
    p = np.mean([r[0] for r in strata.values()], axis=0)
    b = np.mean([r[1] for r in strata.values()], axis=0)
    strata["cell_line_macro"] = (p, b, len(universe))
    return strata


def result_tables(data, seed_results):
    metrics, deltas, loo, seeds = [], [], [], []
    for metric in (*METRICS, DIAGNOSTIC):
        values = intervals(data, metric)
        for line, (p, samples, n) in values.items():
            lo, hi = ci(samples)
            for arm_idx, a in enumerate(ARMS):
                metrics.append({"line": line, "metric": metric, "arm": a, "estimate": p[arm_idx],
                                "ci_low": lo[arm_idx], "ci_high": hi[arm_idx], "unique_drugs": n,
                                "valid_draws": int(np.isfinite(samples[:, arm_idx]).sum())})
            for left, right in itertools.combinations(range(len(ARMS)), 2):
                delta = p[right] - p[left]
                diffs = samples[:, right] - samples[:, left]
                finite = diffs[np.isfinite(diffs)]
                m, h = ci(finite)
                pval = (1 + np.count_nonzero(np.abs(finite - delta) >= abs(delta))) / (len(finite) + 1)
                deltas.append({"line": line, "metric": metric, "arm": ARMS[right], "reference": ARMS[left],
                               "delta": delta, "ci_low": m, "ci_high": h, "bootstrap_p": pval,
                               "p_holm_primary": "", "unique_drugs": n, "valid_draws": len(finite)})
        if metric in ("delta_pcc", "delta_rmse", "specificity_E"):
            plates = sorted({p for _, _, rows, _ in data.values() for p in rows.flatten()})
            for plate in plates:
                by_line = drug_means(data, metric, omit_plate=plate)
                if not all(by_line.values()):
                    continue
                mean = np.mean([np.array(list(v.values())).mean(axis=0) for v in by_line.values()], axis=0)
                for i, arm in enumerate(ARMS):
                    loo.append({"metric": metric, "left_out_culture_plate": plate, "arm": arm,
                                "estimate": mean[i], "delta_vs_raw": mean[i] - mean[0]})
        for seed in SEEDS:
            v = {line: (d, dose, plate, {arm: seed_results[line, arm, seed] for arm in ARMS})
                 for line, (d, dose, plate, _) in data.items()}
            cell_means = drug_means(v, metric)
            cells = {line: np.mean(list(m.values()), axis=0) for line, m in cell_means.items() if m}
            cells["cell_line_macro"] = np.mean(list(cells.values()), axis=0)
            for line, vals in cells.items():
                for j, arm in enumerate(ARMS):
                    seeds.append({"seed": seed, "line": line, "metric": metric, "arm": arm,
                                  "estimate": vals[j], "delta_vs_raw": vals[j] - vals[0]})
    candidates = sorted([r for r in deltas if r["line"] == "cell_line_macro" and r["metric"] == "delta_pcc"],
                        key=lambda r: r["bootstrap_p"])
    last = 0.0
    for j, row in enumerate(candidates):
        last = max(last, min(1.0, (len(candidates) - j) * row["bootstrap_p"]))
        row["p_holm_primary"] = last
    return metrics, deltas, loo, seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    notice = read_json(root / "fit" / "fit_complete.json")
    design_path = root / "prepared" / "design.json"
    if digest(design_path) != notice["design_sha256"] or digest(Path(__file__)) != notice["scoring_script_sha256"]:
        raise RuntimeError("Score protocol or design changed after fit")
    output = root / "results"
    output.mkdir(parents=True, exist_ok=False)
    design = read_json(design_path)
    values, by_seed, coverage = collect(root, output, notice, design, gpu())
    metrics, contrasts, leave, seeds = result_tables(values, by_seed)
    atomic_csv(output / "metrics.csv", metrics)
    atomic_csv(output / "paired.csv", contrasts)
    atomic_csv(output / "leave_plate_out.csv", leave)
    atomic_csv(output / "seed_metrics.csv", seeds)
    units = []
    for line, (drugs, doses, plates, result) in values.items():
        for i, (d, dose, pair) in enumerate(zip(drugs, doses, plates)):
            for arm in ARMS:
                raw = result[arm]
                units.append({"line": line, "drug": d, "dose_nm": dose, "rep1_plate": pair[0], "rep2_plate": pair[1],
                              "arm": arm} | {m: a[i] if np.isfinite(a[i]) else "" for m, a in raw.items()})
    atomic_csv(output / "condition_metrics.csv", units)
    write_json(output / "score_complete.json", {
        "n_checkpoints": notice["total_matches"], "design_sha256": notice["design_sha256"],
        "fit_notice_sha256": digest(root / "fit" / "fit_complete.json"), "cohort": coverage,
        "primary": "drug-equal, cell-line-macro Pearson r against the mean of two sealed raw treatment-minus-matched-Vehicle pseudobulk responses",
        "seed_policy": "metrics averaged over three matched seeds within each drug-dose-cell line",
        "uncertainty": "10,000 paired drug-cluster bootstrap draws, resampling shared drug identities jointly across cell lines; sensitivity excludes one physical scoring plate at a time",
        "specificity": "Fisher-z against sealed other drugs at matched dose and cell line; exact plate-pair sensitivity requires at least two other drugs",
        "results_sha256": {p.name: digest(p) for p in sorted(output.glob("*.csv"))},
    })


if __name__ == "__main__":
    main()
