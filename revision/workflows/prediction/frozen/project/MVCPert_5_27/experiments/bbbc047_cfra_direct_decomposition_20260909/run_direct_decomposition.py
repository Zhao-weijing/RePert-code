#!/usr/bin/env python3
"""Decompose direct BBBC047 CFRA component estimators.

This is deliberately separate from virtual-cell output cleaning.  The three
component estimators are evaluated directly from physical CP repeat support:

  IMR   = historical independent-repeat Teacher regression
  LSO   = leave-support-out aggregate-target Teacher regression
  IMCEB = the frozen repeat-calibrated empirical-Bayes (RCEB) estimator

For every fixed historical query pair, each method is compared with the same
held physical plate and with the same 32-draw plate-slot matched foreign
profiles.  The reported deltas are method minus Raw support mean, after
averaging the three fixed neural seeds within compound.  No Student is fit.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
BASELINE = EXPERIMENTS / "bbbc047_repro_effect_mvp" / "repro_effect_mvp.py"
VIRTUAL = EXPERIMENTS / "bbbc047_repro_effect_virtual_cp_mvp" / "repro_effect_virtual_cp_mvp.py"
PRIOR = EXPERIMENTS / "bbbc047_repro_effect_virtual_cp_mvp" / "repro_effect_prior_posterior.py"
RCEB = EXPERIMENTS / "rceb_repeat_calibrated" / "run_rceb_screen.py"

SEEDS = (3407, 42, 2025)
BUDGETS = (1, 2, 3)
PAIR_SEED = 3407
NULL_ROUNDS = 32
BOOTSTRAP_ROUNDS = 10_000

DEFAULT_ROWS = Path("./MVC_BBBC047/PlateMedian_v1_training/crossmodal_cm0")
DEFAULT_LOCK = Path("./MVCPert_5_27/source/baseline/artifacts/split_locks/BBBC047_smiles_split_seed3407_official_v1.json")
DEFAULT_MODEL_H5 = Path("./MVC_BBBC047/PlateMedian_v1_training/Paired_CP_GE_PlateMedian_v1_model_compat.h5")
DEFAULT_AGGREGATE = DEFAULT_ROWS / "molecule_aggregates.npz"
DEFAULT_HISTORY = Path("./MVCPert_5_27/runs/historical_single_modality_ablation_20260831")
DEFAULT_HISTORICAL_SCORE = Path("./MVCPert_5_27/runs/repro_effect_information_budget_20260829")
DEFAULT_RCEB_ROOT = Path("./MVCPert_5_27/runs/rceb_repeat_calibrated_20260831_strict")


def load_module(name: str, path: Path) -> Any:
    # Historical experiment modules use sibling imports (for example the
    # prior-posterior module imports repro_effect_virtual_cp_mvp).  Add the
    # owning experiment directory explicitly so loading by file path retains
    # the original import contract on both local and remote hosts.
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-root", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--split-lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--model-h5", type=Path, default=DEFAULT_MODEL_H5)
    parser.add_argument("--aggregate-npz", type=Path, default=DEFAULT_AGGREGATE)
    parser.add_argument("--history-root", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--historical-score-root", type=Path, default=DEFAULT_HISTORICAL_SCORE)
    parser.add_argument("--rceb-root", type=Path, default=DEFAULT_RCEB_ROOT)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--teacher-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-rounds", type=int, default=BOOTSTRAP_ROUNDS)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def stable_seed(base: int, label: str) -> int:
    return int.from_bytes(__import__("hashlib").sha256(f"{base}|{label}".encode()).digest()[:8], "little")


def load_pairs(C: Any, rows: Any, split: str, budget: int) -> tuple[Any, list[tuple[int, ...]]]:
    support: list[np.ndarray] = []
    dispersion: list[np.ndarray] = []
    target: list[np.ndarray] = []
    smiles: list[str] = []
    held: list[int] = []
    supports: list[tuple[int, ...]] = []
    for molecule in sorted(rows.groups):
        group = sorted((int(i) for i in rows.groups[molecule].tolist()), key=lambda i: (str(rows.plate[i]), i))
        selected = sorted(group, key=lambda i: C.BASE.stable_seed(PAIR_SEED, f"budget|{split}|{budget}|{molecule}|{rows.plate[i]}|{i}"))
        if len(selected) < budget + 1:
            continue
        h, source = selected[0], tuple(sorted(selected[1 : budget + 1]))
        values = rows.delta[np.asarray(source, dtype=np.int64)]
        support.append(values.mean(axis=0, dtype=np.float64).astype(np.float32))
        dispersion.append(values.std(axis=0, dtype=np.float64).astype(np.float32))
        target.append(rows.delta[h].astype(np.float32))
        smiles.append(str(molecule))
        held.append(h)
        supports.append(source)
    if not support:
        raise RuntimeError(f"no pairs for {split} budget {budget}")
    # Keep both support dispersion and held-row identities.  The historical
    # Teacher implementation consumes the EvidencePairs attribute contract;
    # using LooPairs here would silently drop dispersion and fail at fit time.
    pairs = SimpleNamespace(
        support=np.vstack(support),
        dispersion=np.vstack(dispersion),
        target=np.vstack(target),
        smiles=smiles,
        held_rows=np.asarray(held, dtype=np.int64),
    )
    return pairs, supports


def foreign_profiles(C: Any, rows: Any, pairs: Any, supports: list[tuple[int, ...]], seed: int) -> dict[int, np.ndarray]:
    """Reproduce the historical 32-draw matched plate-slot foreign null."""
    output: dict[int, np.ndarray] = {}
    for ix, molecule in enumerate(pairs.smiles):
        held = int(pairs.held_rows[ix])
        source = supports[ix]
        held_plate = str(rows.plate[held])
        source_plates = tuple(str(rows.plate[i]) for i in source)
        left = sorted(rows.by_plate[held_plate] - {molecule})
        right: set[str] = set(rows.by_plate[source_plates[0]])
        for plate in source_plates[1:]:
            right &= rows.by_plate[plate]
        right -= {molecule}
        choices = sorted(right)
        if not left or not choices:
            continue
        rng = np.random.default_rng(C.BASE.stable_seed(seed, f"budget-null|{molecule}|{held_plate}|{'|'.join(source_plates)}"))
        values: list[np.ndarray] = []
        for _ in range(NULL_ROUNDS):
            for _attempt in range(128):
                left_compound = left[int(rng.integers(len(left)))]
                right_compound = choices[int(rng.integers(len(choices)))]
                if left_compound != right_compound:
                    break
            else:
                continue
            values.append(np.mean([rows.delta[rows.index[(plate, right_compound)]] for plate in source_plates], axis=0, dtype=np.float64).astype(np.float32))
        if len(values) == NULL_ROUNDS:
            output[held] = np.stack(values)
    if not output:
        raise RuntimeError("no usable foreign profiles")
    return output


def pcc(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64) - float(np.mean(left))
    b = np.asarray(right, dtype=np.float64) - float(np.mean(right))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return float("nan")
    return float(np.clip(np.dot(a, b) / denom, -0.999999, 0.999999))


def z(value: float) -> float:
    return float(np.arctanh(np.clip(value, -0.999999, 0.999999)))


def decompose(pred: np.ndarray, pairs: Any, foreign: dict[int, np.ndarray]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for ix, held in enumerate(pairs.held_rows.tolist()):
        if int(held) not in foreign:
            continue
        same = z(pcc(pred[ix], pairs.target[ix]))
        foreign_z = float(np.mean([z(pcc(pred[ix], value)) for value in foreign[int(held)]]))
        output[str(pairs.smiles[ix])] = {"z_same": same, "z_foreign": foreign_z, "E": same - foreign_z}
    return output


def read_historical_scores(path: Path, method: str) -> dict[str, dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        output = {}
        for row in rows:
            if row["method"] == method:
                output[row["canonical_smiles"]] = {key: float(row[key]) for key in ("model_excess_z", "model_z", "null_z")}
    if not output:
        raise RuntimeError(f"missing historical method {method} in {path}")
    return output


def bootstrap(values: np.ndarray, compounds: Iterable[str], seed: int, rounds: int) -> tuple[float, float, float, int]:
    values = np.asarray(values, dtype=np.float64)
    compounds = np.asarray(list(compounds), dtype=str)
    grouped: dict[str, list[float]] = {}
    for compound, value in zip(compounds, values):
        if np.isfinite(value):
            grouped.setdefault(str(compound), []).append(float(value))
    keys = sorted(grouped)
    means = np.asarray([np.mean(grouped[key]) for key in keys], dtype=np.float64)
    if not len(means):
        return float("nan"), float("nan"), float("nan"), 0
    point = float(np.mean(means))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(means), size=(rounds, len(means)))
    sampled = means[draws].mean(axis=1)
    return point, float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975)), int(len(means))


def paired_summary(method_values: dict[str, dict[str, np.ndarray]], compounds: np.ndarray, method: str, rounds: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in ("z_same", "z_foreign", "E"):
        delta = method_values[method][metric] - method_values["Raw"][metric]
        point, low, high, n = bootstrap(delta, compounds, stable_seed(PAIR_SEED, f"direct-cfra-decomposition|{method}|{metric}"), rounds)
        rows.append({"method": method, "metric": metric, "comparison": f"{method}-Raw", "delta": point, "ci_low": low, "ci_high": high, "n_compounds": n, "bootstrap_unit": "compound after 3-seed mean"})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing empty output {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.outdir.exists():
        raise FileExistsError(f"refusing to overwrite {args.outdir}")
    C = load_module("direct_cfra_virtual", VIRTUAL)
    B = load_module("direct_cfra_prior", PRIOR)
    R = load_module("direct_cfra_rceb", RCEB)
    rows = C.BASE.load_splits(args.rows_root, args.split_lock)
    virtual = C.load_virtual(args.model_h5, args.aggregate_npz, args.split_lock)
    device = C.select_device(args.device)
    teacher_args = SimpleNamespace(
        hidden_dim=256,
        latent_dim=32,
        teacher_folds=5,
        teacher_epochs=args.teacher_epochs,
        batch_size=args.batch_size,
        learning_rate=3e-4,
        weight_decay=1e-5,
        epochs=args.teacher_epochs,
        smoke=args.smoke,
    )
    rceb_model = R.load_model(args.rceb_root / "stage_a" / "BBBC047" / "CP" / "rceb_model.npz")
    all_summary: list[dict[str, Any]] = []
    all_per_compound: list[dict[str, Any]] = []
    all_audit: list[dict[str, Any]] = []
    for budget in BUDGETS:
        train_pairs, _ = load_pairs(C, rows["train"], "train", budget)
        test_pairs, supports = load_pairs(C, rows["test"], "test", budget)
        foreign = foreign_profiles(C, rows["test"], test_pairs, supports, PAIR_SEED)
        per_seed: dict[int, dict[str, dict[str, dict[str, float]]]] = {}
        for seed in SEEDS:
            teacher_args.seed = seed
            _, states, teacher_meta = B.fit_oof_teachers(
                B.EvidencePairs(train_pairs.support, train_pairs.dispersion, train_pairs.target, train_pairs.smiles, train_pairs.held_rows),
                virtual["train"], teacher_args, device,
            )
            teacher = B.teacher_ensemble(states, B.EvidencePairs(test_pairs.support, np.zeros_like(test_pairs.support), test_pairs.target, test_pairs.smiles, test_pairs.held_rows), args.batch_size, device)
            lso_path = args.history_root / f"bbbc_lso_formal_b{budget}_seed{seed}" / "test_predictions.npz"
            saved = np.load(lso_path, allow_pickle=False)
            for key, expected in (("smiles", np.asarray(test_pairs.smiles, dtype=str)), ("held_rows", test_pairs.held_rows), ("support", test_pairs.support), ("target", test_pairs.target)):
                actual = np.asarray(saved[key])
                if actual.shape != expected.shape or not np.array_equal(actual, expected):
                    raise RuntimeError(f"canonical pair mismatch budget={budget} seed={seed} field={key}")
            lso = np.asarray(saved["aggregate_target_teacher"], dtype=np.float32)
            imceb = R.rceb_predict(rceb_model, test_pairs.support, budget)
            raw = test_pairs.support.astype(np.float32)
            arrays = {"Raw": raw, "IMR": teacher, "LSO": lso, "IMCEB": imceb}
            per_seed[seed] = {name: decompose(value, test_pairs, foreign) for name, value in arrays.items()}
            hist = read_historical_scores(args.historical_score_root / f"seed{seed}" / f"budget{budget}_per_molecule_scores.csv", f"{budget}R_teacher")
            regenerated = per_seed[seed]["IMR"]
            overlap = sorted(set(hist) & set(regenerated))
            if len(overlap) < 3000:
                raise RuntimeError(f"too few IMR historical score checks: {len(overlap)}")
            # The historical Teacher score is model_z - the fixed physical null_z.
            # This guard checks the retrained Teacher vector before its foreign
            # decomposition is used.
            raw_hist = read_historical_scores(args.historical_score_root / f"seed{seed}" / f"budget{budget}_per_molecule_scores.csv", f"{budget}R_mean")
            max_abs = 0.0
            for compound in overlap:
                expected_excess = hist[compound]["model_excess_z"]
                regenerated_excess = regenerated[compound]["z_same"] - hist[compound]["null_z"]
                max_abs = max(max_abs, abs(expected_excess - regenerated_excess))
            if max_abs > 2e-5:
                raise RuntimeError(f"IMR historical score guard failed budget={budget} seed={seed}: max_abs={max_abs}")
            all_audit.append({"budget": budget, "seed": seed, "teacher_fit_folds": len(teacher_meta["folds"]), "n_pairs": len(test_pairs.smiles), "n_foreign": len(foreign), "imr_historical_score_max_abs": max_abs, "raw_score_rows": len(raw_hist)})
        common = sorted(set.intersection(*[set(per_seed[seed]["Raw"]) & set(per_seed[seed]["IMR"]) & set(per_seed[seed]["LSO"]) & set(per_seed[seed]["IMCEB"]) for seed in SEEDS]))
        if not common:
            raise RuntimeError(f"no common compounds for budget {budget}")
        compounds = np.asarray(common, dtype=str)
        values: dict[str, dict[str, np.ndarray]] = {}
        for method in ("Raw", "IMR", "LSO", "IMCEB"):
            values[method] = {}
            for metric in ("z_same", "z_foreign", "E"):
                values[method][metric] = np.asarray([np.mean([per_seed[seed][method][compound][metric] for seed in SEEDS]) for compound in common], dtype=np.float64)
        for method in ("IMR", "LSO", "IMCEB"):
            for row in paired_summary(values, compounds, method, args.bootstrap_rounds):
                all_summary.append({"dataset": "BBBC047", "budget": budget, **row})
        for index, compound in enumerate(common):
            row = {"dataset": "BBBC047", "budget": budget, "compound": compound}
            for method in ("Raw", "IMR", "LSO", "IMCEB"):
                for metric in ("z_same", "z_foreign", "E"):
                    row[f"{method}_{metric}"] = values[method][metric][index]
            all_per_compound.append(row)
        print(f"[direct-cfra] budget={budget} common_compounds={len(common)}", flush=True)
    args.outdir.mkdir(parents=True)
    write_csv(args.outdir / "DIRECT_CFRA_COMPONENT_SUMMARY.csv", all_summary)
    write_csv(args.outdir / "DIRECT_CFRA_COMPONENT_PER_COMPOUND.csv", all_per_compound)
    write_csv(args.outdir / "DIRECT_CFRA_AUDIT.csv", all_audit)
    payload = {
        "version": "BBBC047-direct-CFRA-component-decomposition-v1-2026-09-09",
        "contract": "direct physical-repeat CFRA components, not virtual-cell output cleaning",
        "mapping": {"IMR": "historical independent-repeat Teacher regression", "LSO": "leave-support-out aggregate-target Teacher regression", "IMCEB": "frozen RCEB repeat-calibrated empirical-Bayes estimator"},
        "comparison": "each method minus Raw support mean",
        "physical_repeat_unit": "(compound, dose, acquisition plate); technical wells already plate-aggregated",
        "pairing": "fixed historical stable-hash support/held pairs, pair seed 3407",
        "foreign_null": "32 draws; held-plate left slot and all support-plate right slots; exact same foreign profiles for all methods",
        "bootstrap": {"unit": "compound after averaging seeds 3407, 42, 2025", "rounds": args.bootstrap_rounds, "interval": "95% percentile"},
        "student_trained": False,
        "imr_retraining": "reconstructed historical Teacher vector and checked against immutable historical model_excess_z; max error recorded in DIRECT_CFRA_AUDIT.csv",
        "outputs": ["DIRECT_CFRA_COMPONENT_SUMMARY.csv", "DIRECT_CFRA_COMPONENT_PER_COMPOUND.csv", "DIRECT_CFRA_AUDIT.csv"],
    }
    (args.outdir / "DIRECT_CFRA_COMPONENT_DECOMPOSITION.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# BBBC047 direct CFRA component decomposition", "", "Comparison: each component minus Raw support mean.", "", "| Budget | Method | Δz_same | Δz_foreign | ΔE |", "|---:|---|---:|---:|---:|"]
    by_key = {(int(row["budget"]), row["method"]): row for row in all_summary if row["metric"] == "E"}
    for budget in BUDGETS:
        for method in ("IMR", "LSO", "IMCEB"):
            cells = {row["metric"]: row for row in all_summary if int(row["budget"]) == budget and row["method"] == method}
            lines.append(f"| {budget}R | {method} | {cells['z_same']['delta']:+.5f} [{cells['z_same']['ci_low']:+.5f}, {cells['z_same']['ci_high']:+.5f}] | {cells['z_foreign']['delta']:+.5f} [{cells['z_foreign']['ci_low']:+.5f}, {cells['z_foreign']['ci_high']:+.5f}] | {cells['E']['delta']:+.5f} [{cells['E']['ci_low']:+.5f}, {cells['E']['ci_high']:+.5f}] |")
    lines += ["", "IMCEB is the existing RCEB implementation under the direct physical-repeat contract. The IMR vector was regenerated because the historical score table stores scalar scores rather than prediction vectors; the regeneration guard is recorded in the audit CSV.", ""]
    (args.outdir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
