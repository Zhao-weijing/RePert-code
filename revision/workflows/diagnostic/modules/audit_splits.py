"""Check the original Fig. 5 and Reviewer 2 acquisition and chemical partitions."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger


@lru_cache(maxsize=None)
def keys(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    identity = Chem.MolToInchiKey(molecule) if molecule is not None else ""
    if not identity:
        return "", ""
    return identity, identity.split("-", 1)[0]


def overlaps(roles, chemistry):
    result = {}
    for i, j in combinations(roles, 2):
        hit = {}
        for index, kind in enumerate(("full", "connectivity")):
            a, b = ({keys(chemistry[d])[index] for d in roles[part]} - {""} for part in (i, j))
            hit[kind + "_keys"] = len(a & b)
            hit[kind + "_affected_" + j] = sum(keys(chemistry[d])[index] in a for d in roles[j])
        result[f"{i}:{j}"] = hit
    result["unresolved"] = {role: sum(not keys(chemistry[d])[0] for d in names)
                            for role, names in roles.items()}
    return result


def cutoff(names, development, chemistry):
    occupied = {keys(chemistry[d])[1] for d in development} - {""}
    return sorted(d for d in names if keys(chemistry[d])[1] and keys(chemistry[d])[1] not in occupied)


def fig5(root):
    bundle = root / "fig5_attribution_20261126/frozen/project"
    old = bundle / "MVCPert_5_27/runs/bbbc047_strict_selected_repeat_m2_v2_20260916_v1"
    rows = list(csv.DictReader((old / "STRICT_SELECTED_MANIFEST.csv").open()))
    results, independent = {}, {}
    for budget in (2, 3, 4):
        f = next((old / f"budget{budget}").glob("seed3407_M0_*_test_predictions.npz"))
        with np.load(f, allow_pickle=False) as saved:
            test = saved["compound"].astype(str).tolist()
            test_plates = saved["selected_plates"].astype(str)
        fitting = {name: [r for r in rows if r["split"] == name and int(r["budget"]) == budget]
                   for name in ("train", "valid")}
        roles = {name: {e["compound_id"] for e in batch} for name, batch in fitting.items()} | {"test": set(test)}
        chemistry = {d: d for ds in roles.values() for d in ds}
        plates = {name: {p for e in batch for p in e["selected_plates"].split("|")} for name, batch in fitting.items()}
        seen = plates["train"] | plates["valid"]
        matching = np.isin(test_plates, list(seen))
        free = cutoff(roles["test"], roles["train"] | roles["valid"], chemistry)
        independent[str(budget)] = free
        results[str(budget)] = {
            "conditions": {role: len(v) for role, v in roles.items()},
            "identity": overlaps(roles, chemistry),
            "connectivity_exclusive_test": len(free),
            "test_plates": len(np.unique(test_plates)),
            "test_plates_in_development": len(set(test_plates.flat) & seen),
            "test_plates_in_actual_training": len(set(test_plates.flat) & plates["train"]),
            "queries_all_plates_seen": int(matching.all(axis=1).sum()),
            "queries_no_plate_seen": int((~matching).all(axis=1).sum()),
        }
    return results, independent


def path_a(root):
    a = root / "r2_path_a_20261126"
    d = json.loads((a / "prepared/design.json").read_text())
    folding = json.loads((a / "run01/compound_folds.json").read_text())
    train = set(folding)
    hold_samples = {r["drug"] for r in d["score"]}
    chemistry = {d: d for d in train | hold_samples}
    actual_fit_rows = [r for r in d["fit"] if r["drug"] in train]
    held = set(d["held_parents"])
    fit_parent_overlap = sorted(held & {r["parent"] for r in actual_fit_rows})
    groups = [defaultdict(set), defaultdict(set)]
    for compound, fold in folding.items():
        for i, k in enumerate(keys(compound)):
            if k:
                groups[i][k].add(fold)
    results, independent = {}, {}
    for budget in (1, 2):
        q = [row for row in d["pairs"] if len(row["support"]) >= budget]
        own = {r["drug"] for r in q}
        foreign = {s for r in q for s in r["foreign"]}
        query_names = cutoff(own, train, chemistry)
        independent[str(budget)] = query_names
        results[str(budget)] = {
            "n_queries": len(q), "structure_exclusive_queries": len(query_names),
            "identity_query": overlaps({"fit": train, "test": own}, chemistry),
            "identity_all_reference_donors": overlaps({"fit": train, "foreign": foreign}, chemistry),
            "same_full_key_as_query_foreign_pairs": sum(keys(row["drug"])[0] == keys(x)[0]
                                                        for row in q for x in row["foreign"]),
            "same_connectivity_as_query_foreign_pairs": sum(keys(row["drug"])[1] == keys(x)[1]
                                                            for row in q for x in row["foreign"]),
        }
    return {"counts": results, "fit_drugs": len(train), "globally_held_parent_overlap": fit_parent_overlap,
            "full_keys_in_multiple_oof_folds": sum(len(v) > 1 for v in groups[0].values()),
            "connectivities_in_multiple_oof_folds": sum(len(v) > 1 for v in groups[1].values())}, independent


def path_b(root):
    b = root / "r2_path_b_20261126"
    d = json.loads((b / "prepared/design.json").read_text())
    chemistry = d["structure"]
    summary = {}
    for line, assay in d["cells"].items():
        selections = assay["roles"]
        roles = {name: {c["drug"] for c in cohort} for name, cohort in selections.items()}
        sealed = set(assay["test_plates"])
        held_rows = {v for c in selections["test"] for p in c["rows"] for v in p}
        held_rows |= {v for p in sealed for v in d["controls"][p]}
        dev_rows = {v for part in ("train", "valid") for c in selections[part] for p in c["rows"] for v in p}
        dev_plates = {p for part in ("train", "valid") for c in selections[part] for p in c["plates"]}
        dev_rows |= {v for p in dev_plates for v in d["controls"][p]}
        dev_rows |= set(assay["vehicle_panel"])
        fingerprints = {}
        for role in ("train", "valid", "test"):
            with np.load(b / "prepared" / line / f"{role}.npz", allow_pickle=False) as f:
                fp = f["fp"]
                drugs = f["drugs"]
                fingerprints[role] = {np.asarray(v).tobytes() for v in fp}
                same = list(zip(drugs.tolist(), f["dose_nm"].tolist(), f["plates"].tolist()))
                expected = [(c["drug"], float(c["dose"]), c["plates"]) for c in selections[role]]
                if same != expected:
                    raise ValueError(f"B design does not match array order {line} {role}")
        summary[line] = {
            "conditions": {role: len(c) for role, c in selections.items()},
            "identity": overlaps(roles, chemistry), "sealed_plates": len(sealed),
            "held_plate_overlap": sorted(sealed & dev_plates), "held_cell_overlap": len(held_rows & dev_rows),
            "held_fingerprint_overlap": len(fingerprints["test"] & (fingerprints["train"] | fingerprints["valid"])),
        }
    return summary


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    a.output.mkdir(parents=True, exist_ok=True)
    figures, fig_ids = fig5(a.root)
    first, a_ids = path_a(a.root)
    second = path_b(a.root)
    result = {"figure5": figures, "R2-A": first, "R2-B": second}
    (a.output / "split_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (a.output / "connectivity_exclusive_queries.json").write_text(
        json.dumps({"figure5": fig_ids, "R2-A": a_ids}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
