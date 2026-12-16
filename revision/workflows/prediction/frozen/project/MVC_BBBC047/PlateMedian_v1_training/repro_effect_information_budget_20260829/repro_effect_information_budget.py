#!/usr/bin/env python3
"""CP-only 1R/2R/3R information-budget curves with validation-only shrinkage."""
from __future__ import annotations
import argparse, csv, json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import repro_effect_virtual_cp_mvp as C
import repro_effect_prior_posterior as B
import repro_effect_prior_posterior_controls as S

VERSION = "BBBC047-Repro-Effect-Information-Budget-CP-2026-08-29"
PAIR_MANIFEST_SEED = 3407
BUDGETS = (1, 2, 3)

@dataclass
class BudgetPairs:
    evidence: B.EvidencePairs
    supports: list[tuple[int, ...]]
    manifest: list[dict[str, Any]]

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    for n, d in (
        ("--cp-rows-root", "./MVC_BBBC047/PlateMedian_v1_training/crossmodal_cm0"),
        ("--aggregate-npz", "./MVC_BBBC047/PlateMedian_v1_training/crossmodal_cm0/molecule_aggregates.npz"),
        ("--model-h5", "./MVC_BBBC047/PlateMedian_v1_training/Paired_CP_GE_PlateMedian_v1_model_compat.h5"),
        ("--split-lock", "./MVCPert_5_27/source/baseline/artifacts/split_locks/BBBC047_smiles_split_seed3407_official_v1.json"),
    ): p.add_argument(n, type=Path, default=Path(d))
    p.add_argument("--outdir", type=Path); p.add_argument("--aggregate-root", type=Path)
    p.add_argument("--seed", type=int, choices=C.SEEDS)
    p.add_argument("--teacher-folds", type=int, default=5); p.add_argument("--teacher-epochs", type=int, default=80)
    p.add_argument("--student-epochs", type=int, default=40); p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4); p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--null-rounds", type=int, default=32); p.add_argument("--bootstrap-rounds", type=int, default=10000)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.aggregate_root:
        if a.seed is not None or a.outdir is not None or a.dry_run or a.smoke: p.error("--aggregate-root cannot combine with run options")
        return a
    if a.seed is None and not a.dry_run: p.error("--seed is required")
    if not a.dry_run and a.outdir is None: p.error("--outdir is required")
    if (a.teacher_folds, a.teacher_epochs, a.student_epochs, a.batch_size) != (5, 80, 40, 256): p.error("Protocol locks 5 folds, 80/40 epochs, batch 256")
    if a.null_rounds < 1 or a.bootstrap_rounds < 1: p.error("Null and bootstrap rounds must be positive")
    return a

def pairs(rows: Any, split: str, budget: int) -> BudgetPairs:
    support, dispersion, target, smiles, held, support_rows, manifest = [], [], [], [], [], [], []
    for molecule in sorted(rows.groups):
        group = sorted((int(i) for i in rows.groups[molecule].tolist()), key=lambda i: (str(rows.plate[i]), i))
        selected = sorted(group, key=lambda i: C.BASE.stable_seed(PAIR_MANIFEST_SEED, f"budget|{split}|{budget}|{molecule}|{rows.plate[i]}|{i}"))
        if len(selected) < budget + 1: continue
        h, source = selected[0], tuple(sorted(selected[1:budget + 1]))
        values = rows.delta[np.asarray(source, dtype=np.int64)]
        support.append(values.mean(axis=0, dtype=np.float64).astype(np.float32))
        dispersion.append(values.std(axis=0, dtype=np.float64).astype(np.float32))
        target.append(rows.delta[h].astype(np.float32)); smiles.append(molecule); held.append(h); support_rows.append(source)
        manifest.append({"split":split, "budget":budget, "canonical_smiles":molecule, "n_plates":len(group), "held_row":h, "held_plate":str(rows.plate[h]), "support_rows":"|".join(map(str, source)), "support_plates":"|".join(str(rows.plate[i]) for i in source), "pair_manifest_seed":PAIR_MANIFEST_SEED, "selection_rule":"stable hash; no CP value, prediction, PCC, or RSF selects a row"})
    if not support: raise RuntimeError(f"No {split} molecule is eligible for budget {budget}")
    return BudgetPairs(B.EvidencePairs(np.vstack(support), np.vstack(dispersion), np.vstack(target), smiles, np.asarray(held, dtype=np.int64)), support_rows, manifest)

def reference(rows: Any, bundle: BudgetPairs, rounds: int, seed: int) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for ix, molecule in enumerate(bundle.evidence.smiles):
        held, source = int(bundle.evidence.held_rows[ix]), bundle.supports[ix]
        held_plate, source_plates = str(rows.plate[held]), tuple(str(rows.plate[i]) for i in source)
        repeat = C.BASE.pcc(bundle.evidence.support[ix], rows.delta[held])
        left = sorted(rows.by_plate[held_plate] - {molecule})
        right: set[str] = set(rows.by_plate[source_plates[0]])
        for plate in source_plates[1:]: right &= rows.by_plate[plate]
        right -= {molecule}
        null = []
        if repeat is not None and left and right:
            rng = np.random.default_rng(C.BASE.stable_seed(seed, f"budget-null|{molecule}|{held_plate}|{'|'.join(source_plates)}"))
            right_ordered = sorted(right)
            for _ in range(rounds):
                for _attempt in range(128):
                    l, r = left[int(rng.integers(len(left)))], right_ordered[int(rng.integers(len(right_ordered)))]
                    if l != r: break
                else: continue
                foreign_mean = np.mean([rows.delta[rows.index[(plate, r)]] for plate in source_plates], axis=0, dtype=np.float64)
                corr = C.BASE.pcc(rows.delta[rows.index[(held_plate, l)]], foreign_mean)
                if corr is not None: null.append(C.BASE.fisher_z(corr))
        if null:
            repeat_z = C.BASE.fisher_z(repeat)
            result[molecule] = {"n_plates":int(rows.groups[molecule].size), "used_holdout_plates":1, "held_rows":[held], "support_rows":list(source), "null_z":float(np.mean(null)), "replicate_z":repeat_z, "replicate_excess_z":float(repeat_z - np.mean(null)), "null_draw_count":len(null)}
    if not result: raise RuntimeError("No query had a strict plate-slot-matched foreign null")
    return result

def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def run(a: argparse.Namespace) -> None:
    if not a.dry_run and a.outdir.exists(): raise FileExistsError(f"Refusing to overwrite {a.outdir}")
    cp = C.BASE.load_splits(a.cp_rows_root, a.split_lock); virtual = C.load_virtual(a.model_h5, a.aggregate_npz, a.split_lock)
    query = {k:{name:pairs(cp[name], name, k) for name in ("train", "valid", "test")} for k in BUDGETS}
    if a.dry_run:
        print(json.dumps({"version":VERSION, "pair_counts":{str(k):{name:len(value.evidence.smiles) for name,value in by_split.items()} for k,by_split in query.items()}, "guards":["CP only","value-blind held/support selection","train-only teacher and C0 checkpoints","validation-only lambda","no adaptive gate"]}, indent=2, sort_keys=True)); return
    a.outdir.mkdir(parents=True)
    if a.smoke: a.bootstrap_rounds = min(a.bootstrap_rounds, 100)
    csv_write(a.outdir / "pair_manifest.csv", [row for k in BUDGETS for name in ("train","valid","test") for row in query[k][name].manifest])
    device = C.select_device(a.device)
    prior_train, prior_oof = B.oof_prior(virtual["train"], a, device)
    prior_model, prior_stats, prior_full = B.fit_internal_prior(virtual["train"], set(virtual["train"].smiles), a, device, "information-budget-c0-full")
    prior_valid = C.predict_student(prior_model, virtual["valid"], prior_stats, a.batch_size, device)
    prior_test = C.predict_student(prior_model, virtual["test"], prior_stats, a.batch_size, device)
    output: dict[str, Any] = {"version":VERSION, "seed":a.seed, "smoke":bool(a.smoke), "device":str(device), "pair_manifest_seed":PAIR_MANIFEST_SEED, "prior":{"oof":prior_oof,"full_train_internal_checkpoint":prior_full}, "budget_results":{}, "guardrails":["CP only","no adaptive gate","value-blind plate selection","train-only teacher/C0 checkpoint selection","validation selects fixed global lambda only","test held plate never enters fitting","strict plate-slot-matched RSF primary","smoke is not evidence"]}
    curves = []
    for k in BUDGETS:
        train, valid, test = (query[k][name] for name in ("train","valid","test"))
        _, states, teacher_meta = B.fit_oof_teachers(train.evidence, virtual["train"], a, device)
        teacher_valid = B.teacher_ensemble(states, valid.evidence, a.batch_size, device)
        teacher_test = B.teacher_ensemble(states, test.evidence, a.batch_size, device)
        valid_ref = reference(cp["valid"], valid, a.null_rounds, a.seed)
        lam, validation = S.select_fixed(valid.evidence, teacher_valid, prior_valid, valid_ref, cp["valid"])
        curves.extend({"seed":a.seed,"budget":k,"lambda":float(value),"validation_rsf":summary["rsf"],"selected":int(float(value)==lam)} for value,summary in sorted(validation.items(), key=lambda item:float(item[0])))
        test_ref = reference(cp["test"], test, a.null_rounds, a.seed)
        methods = {"virtual_prior":S.prior_map(test.evidence,prior_test), f"{k}R_mean":{int(h):test.evidence.support[i] for i,h in enumerate(test.evidence.held_rows.tolist())}, f"{k}R_teacher":{int(h):teacher_test[i] for i,h in enumerate(test.evidence.held_rows.tolist())}, f"{k}R_teacher_prior_fixed":S.fixed_predictions(test.evidence,teacher_test,prior_test,lam)}
        scores = {name:S.score_bundle(prediction,test_ref,cp["test"]) for name,prediction in methods.items()}
        C.write_scores(a.outdir / f"budget{k}_per_molecule_scores.csv", {name:item[0] for name,item in scores.items()})
        output["budget_results"][str(k)] = {"query_counts":{name:len(query[k][name].evidence.smiles) for name in ("train","valid","test")}, "teacher":teacher_meta, "selected_fixed_lambda_validation_rsf":lam, "validation_lambda_curve":validation, "test_reference_molecule_count":len(test_ref), "summaries":{name:item[2] for name,item in scores.items()}, "paired_bootstrap":{"teacher_minus_mean":S.contrast(scores[f"{k}R_teacher"][0],scores[f"{k}R_mean"][0],scores[f"{k}R_teacher"][1],scores[f"{k}R_mean"][1],a,f"budget{k}-teacher-minus-mean"),"fixed_prior_minus_teacher":S.contrast(scores[f"{k}R_teacher_prior_fixed"][0],scores[f"{k}R_teacher"][0],scores[f"{k}R_teacher_prior_fixed"][1],scores[f"{k}R_teacher"][1],a,f"budget{k}-fixed-prior-minus-teacher")}}
    csv_write(a.outdir / "validation_lambda_curve.csv", curves)
    (a.outdir / "metrics.json").write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))

def aggregate(root: Path) -> None:
    paths = [root / f"seed{seed}" / "metrics.json" for seed in C.SEEDS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing: raise FileNotFoundError("Missing seed metrics: " + ", ".join(missing))
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    summary, lambdas = [], []
    for k in BUDGETS:
        for name in sorted(payloads[0]["budget_results"][str(k)]["summaries"]):
            values = [item["budget_results"][str(k)]["summaries"][name] for item in payloads]
            summary.append({"budget":k,"method":name,"molecule_count":values[0]["molecule_count"],"rsf_seed_mean":float(np.mean([v["rsf"] for v in values])),"model_excess_z_seed_mean":float(np.mean([v["model_excess_z_mean"] for v in values])),"held_delta_pcc_seed_mean":float(np.mean([v["held_delta_pcc_mean"] for v in values]))})
        for item in payloads:
            result, lam = item["budget_results"][str(k)], item["budget_results"][str(k)]["selected_fixed_lambda_validation_rsf"]
            lambdas.append({"seed":item["seed"],"budget":k,"selected_lambda":lam,"validation_rsf":result["validation_lambda_curve"][str(lam)]["rsf"]})
    csv_write(root / "information_budget_summary.csv", summary); csv_write(root / "lambda_stability.csv", lambdas)
    result = {"version":VERSION,"seeds":list(C.SEEDS),"budget_summary_csv":str(root / "information_budget_summary.csv"),"lambda_stability_csv":str(root / "lambda_stability.csv"),"note":"Validation RSF(lambda) selects every lambda. Inspect each seed-level paired bootstrap CI before a claim."}
    (root / "aggregate_index.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"); print(json.dumps(result, indent=2, sort_keys=True))

def main() -> None:
    a = parse_args(); aggregate(a.aggregate_root) if a.aggregate_root else run(a)
if __name__ == "__main__": main()

