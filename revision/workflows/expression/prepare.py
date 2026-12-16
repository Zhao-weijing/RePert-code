"""Freeze the BBBC047 GE layout and materialize disjoint fit and score inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

SOURCE = "replicate_level_l1k.csv.gz"
GMT = "h.all.v2025.1.Hs.symbols.gmt"
METADATA = ("pert_type", "control_type", "CPD_SMILES", "det_plate", "pert_dose")
PROBE = re.compile(r"[0-9]+_(?:[a-z]+_)?at", re.I)
PLATE = re.compile(r"(PAC[0-9]+)_U2OS_6H_(X[0-9]+)_B[0-9]+_UNI[0-9]+[LR]")
SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
DOSE, DONORS, SEED, FOLDS = "10", 5, 3407, 5


def digest(path):
    result = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def key(*parts):
    return sha256("|".join(map(str, (SEED, *parts))).encode()).digest()


def save_json(path, value):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def annotation(inputs, probes):
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(inputs / "idmap.xlsx") as workbook:
        string_table = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.findall(".//x:t", ns))
                   for si in string_table.findall("x:si", ns)]
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//x:row", ns):
        values = {}
        for cell in row.findall("x:c", ns):
            position = cell.attrib["r"].rstrip("0123456789")
            value = cell.findtext("x:v", default="", namespaces=ns)
            values[position] = strings[int(value)] if value and cell.get("t") == "s" else value
        rows.append(values)
    if rows[0].get("A") != "probe_id" or rows[0].get("I") != "gene":
        raise RuntimeError("Unexpected Rosetta probe map schema")
    mapped = defaultdict(set)
    for row in rows[1:]:
        if row.get("I", "").strip():
            mapped[row.get("A", "").strip()].add(row["I"].strip().upper())
    if not all(mapped[p] for p in probes):
        raise RuntimeError("Some assay probe IDs are absent from the Rosetta mapping")
    symbols = []
    for probe in probes:
        names = mapped[probe]
        symbol = next(iter(names)) if len(names) == 1 else ""
        symbols.append(symbol if SYMBOL.fullmatch(symbol) and symbol != "NAN" else "")
    frequencies = Counter(symbol for symbol in symbols if symbol)
    symbols = [symbol if frequencies[symbol] == 1 else "" for symbol in symbols]
    column = {symbol: i for i, symbol in enumerate(symbols) if symbol}
    modules, coverage = {}, {}
    for row in (inputs / GMT).read_text(encoding="utf-8-sig").splitlines():
        name, _, *genes = row.rstrip().split("\t")
        members = {g.upper() for g in genes if g}
        hits = sorted(members.intersection(column))
        coverage[name] = {"n_library": len(members), "n_measured": len(hits), "genes": hits}
        if len(hits) >= 5:
            modules[name] = [column[symbol] for symbol in hits]
    if len(coverage) != 50 or not all(name.startswith("HALLMARK_") for name in coverage):
        raise RuntimeError("Expected 50 human Hallmark sets")
    return {"probes": probes, "symbols": symbols, "modules": modules, "coverage": coverage}


def metadata(inputs):
    import pandas as pd
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    columns = pd.read_csv(inputs / SOURCE, usecols=list(METADATA), dtype=str, keep_default_na=False)
    official = load_json(inputs / "official_split.json")
    split = {drug: role for role in ("train", "valid", "test") for drug in official[f"{role}_smiles"]}
    if len(split) != sum(len(official[f"{r}_smiles"]) for r in ("train", "valid", "test")):
        raise RuntimeError("Official compound assignments overlap")
    canonical = {}
    samples, controls = defaultdict(list), defaultdict(list)
    layout_of, parent_of = {}, {}
    counts = Counter()
    for row_id, (kind, ctl, smiles, plate, raw_dose) in enumerate(columns.loc[:, list(METADATA)].itertuples(index=False, name=None)):
        match = PLATE.fullmatch(plate)
        if match is None:
            counts["invalid_plate"] += 1
            continue
        layout, replicate = match.groups()
        layout_of[plate] = layout
        parent_of[plate] = f"{layout}/{replicate}"
        if kind == "control" and ctl == "negcon":
            controls[plate].append(row_id)
            counts["negative_controls"] += 1
            continue
        if kind != "trt":
            counts["other"] += 1
            continue
        counts["treated_rows"] += 1
        try:
            dose = Decimal(raw_dose)
        except InvalidOperation:
            counts["invalid_dose"] += 1
            continue
        if not dose.is_finite() or dose <= 0:
            counts["invalid_dose"] += 1
            continue
        if smiles not in canonical:
            if smiles in split:
                canonical[smiles] = smiles
            else:
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                canonical[smiles] = Chem.MolToSmiles(mol) if mol is not None else ""
        drug = canonical[smiles]
        if drug not in split:
            counts["outside_official_split"] += 1
            continue
        counts[f"rows_{split[drug]}"] += 1
        samples[drug, format(dose.normalize(), "f"), plate].append(row_id)
    without_control = [slot for slot in samples if not controls.get(slot[2])]
    for slot in without_control:
        del samples[slot]
    counts["treated_slots_without_control"] = len(without_control)
    counts["source_rows"] = len(columns)
    return samples, controls, layout_of, parent_of, split, counts


def choose_reference(samples, layout_of, parent_of, split):
    # Selection is based solely on dose and the presence of metadata records.
    by_plate = defaultdict(set)
    by_layout = defaultdict(lambda: defaultdict(list))
    for drug, dose, plate in samples:
        if split[drug] == "test" and dose == DOSE:
            by_plate[plate].add(drug)
            by_layout[layout_of[plate]][drug].append(plate)

    def options(layout_drugs, reference_parent):
        possible = {}
        for drug, plates in layout_drugs.items():
            supports = sorted(p for p in plates if parent_of[p] != reference_parent)
            best = None
            for ref in sorted(p for p in plates if parent_of[p] == reference_parent):
                for n in (2, 1):
                    for subset in combinations(supports, n):
                        if len({parent_of[p] for p in subset}) != n:
                            continue
                        pool = by_plate[ref].intersection(*(by_plate[p] for p in subset)) - {drug}
                        if len(pool) < DONORS:
                            continue
                        rank = (-n, key("slots", drug, ref, *subset))
                        if best is None or rank < best[0]:
                            donors = sorted(pool, key=lambda other: key("donor", drug, other))[:DONORS]
                            best = (rank, {"drug": drug, "ref": ref, "support": list(subset),
                                           "foreign": donors, "n_eligible_donors": len(pool)})
            if best is not None:
                possible[drug] = best[1]
        return possible

    refs, layout_audit = set(), []
    candidates_by_drug = defaultdict(list)
    for layout, drugs in sorted(by_layout.items()):
        parents = {parent_of[p] for plates in drugs.values() for p in plates}
        ranked = []
        for parent in sorted(parents):
            proposed = options(drugs, parent)
            n2 = sum(len(query["support"]) == 2 for query in proposed.values())
            ranked.append((-len(proposed), -n2, key("reference", layout, parent), parent, proposed))
        n1, n2, _, parent, selected = min(ranked)
        layout_audit.append({"layout": layout, "n_dose_eligible": len(drugs), "reference_parent": parent if selected else "",
                             "matched_1R": -n1, "matched_2R": -n2})
        if selected:
            refs.add(parent)
            for drug, query in selected.items():
                candidates_by_drug[drug].append(query | {"layout": layout})

    pairs = []
    for drug, candidates in sorted(candidates_by_drug.items()):
        query = min(candidates, key=lambda a: (-len(a["support"]), key("query_layout", drug, a["layout"])))
        support = sorted(query["support"], key=lambda p: key("support_order", drug, p))
        pairs.append(query | {"support": support})
    if not pairs:
        raise RuntimeError("No fixed-dose cohort with matched donors")
    return refs, pairs, layout_audit


def freeze(root):
    inputs, prepared = root / "inputs", root / "prepared"
    if (prepared / "design.json").exists():
        raise FileExistsError(prepared / "design.json")
    with gzip.open(inputs / SOURCE, "rt", encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file))
    probes = [col for col in header if PROBE.fullmatch(col)]
    if len(probes) != 977 or len(set(header)) != len(header):
        raise RuntimeError("Unexpected BBBC047 expression header")
    feature_map = annotation(inputs, probes)
    slots, controls, layout_of, parent_of, split, counts = metadata(inputs)
    held_parents, pairs, layouts = choose_reference(slots, layout_of, parent_of, split)
    fit_keys = [k for k in sorted(slots) if split[k[0]] == "train" and parent_of[k[2]] not in held_parents]
    needed = {(drug, DOSE, plate) for q in pairs for drug in (q["drug"], *q["foreign"])
              for plate in (q["ref"], *q["support"])}
    for q in pairs:
        parents = {parent_of[p] for p in q["support"]}
        if not parents.isdisjoint(held_parents) or parent_of[q["ref"]] not in held_parents:
            raise RuntimeError("Physical reference parent overlap")
    def entries(keys):
        return [{"drug": drug, "dose": dose, "plate": plate, "parent": parent_of[plate],
                 "layout": layout_of[plate], "raw_rows": slots[drug, dose, plate]} for drug, dose, plate in keys]

    fit = entries(fit_keys)
    score = entries(sorted(needed))
    pair2 = [q for q in pairs if len(q["support"]) == 2]
    counts["official_train_drugs_with_mapped_ge"] = len({drug for drug, _, _ in slots if split[drug] == "train"})
    counts["official_test_drugs_with_mapped_ge"] = len({drug for drug, _, _ in slots if split[drug] == "test"})
    overview = {
        "row_audit": dict(counts), "n_detection_plates": len(parent_of),
        "n_parent_groups": len(set(parent_of.values())), "n_parent_groups_held": len(held_parents),
        "n_detection_plates_held": sum(p in held_parents for p in parent_of.values()),
        "n_fit_profiles": len(fit), "n_fit_drugs": len({r["drug"] for r in fit}),
        "n_fit_layouts": len({r["layout"] for r in fit}), "n_fit_plates": len({r["plate"] for r in fit}),
        "n_eval_1R": len(pairs), "n_layout_1R": len({q["layout"] for q in pairs}),
        "n_eval_2R": len(pair2), "n_layout_2R": len({q["layout"] for q in pair2}),
        "n_unambiguous_genes": sum(bool(g) for g in feature_map["symbols"]),
        "n_modules": len(feature_map["modules"]),
        "most_common_test_record_doses": Counter(d for m, d, _ in slots if split[m] == "test").most_common(8),
    }
    sources = {name: digest(inputs / name) for name in (SOURCE, "official_split.json", "idmap.xlsx", GMT)}
    save_json(prepared / "design.json", {
        "schema": "bbbc047-ge-r2-v1", "seed": SEED, "fixed_dose": DOSE, "n_foreign": DONORS,
        "parent_rule": PLATE.pattern, "held_parents": sorted(held_parents), "layout_audit": layouts,
        "reference_selection": "One metadata-selected parent per eligible layout, maximizing 1R then nested 2R coverage. One query per official test drug. Five other official test drugs at the same dose and same support and reference detection slots.",
        "sources_sha256": sources, "feature_map": feature_map, "fit": fit, "score": score, "pairs": pairs,
        "controls": {plate: ids for plate, ids in controls.items()}, "overview": overview,
    })
    save_json(prepared / "design_overview.json", overview | {"sources_sha256": sources})
    print(json.dumps(overview, indent=2), flush=True)


def build_profiles(source, entries, controls, probes):
    plates = {entry["plate"] for entry in entries}
    wanted = {i for entry in entries for i in entry["raw_rows"]}
    wanted.update(i for plate in plates for i in controls[plate])
    raw = {}
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        columns = [header.index(probe) for probe in probes]
        for row_id, row in enumerate(reader):
            if row_id in wanted:
                raw[row_id] = np.array([float(row[c]) if row[c] not in ("", "NA", "NaN") else np.nan for c in columns],
                                       dtype=np.float32)
    if set(raw) != wanted:
        raise RuntimeError("Some source rows are missing")
    baselines = {p: np.nanmedian(np.stack([raw[i] for i in controls[p]]), axis=0) for p in plates}
    if not all(np.isfinite(x).all() for x in baselines.values()):
        raise RuntimeError("A plate has no finite control for one or more probes")

    deltas = []
    imputed = duplicates = 0
    for entry in entries:
        y = np.stack([raw[i] for i in entry["raw_rows"]])
        baseline = baselines[entry["plate"]]
        if np.isinf(y).any():
            raise RuntimeError("Infinite treated expression value")
        imputed += int(np.isnan(y).sum())
        duplicates += len(y) - 1
        # Missing treated values contribute zero delta via their own plate control.
        y = np.where(np.isnan(y), baseline, y)
        deltas.append(np.median(y - baseline, axis=0).astype(np.float32))
    return np.stack(deltas), {"n_profiles": len(deltas), "imputed_cells_with_own_plate_control": imputed,
                              "collapsed_duplicate_treated_wells": duplicates, "n_baseline_plates": len(plates)}


def materialize(root, role, fit_run):
    inputs, prepared = root / "inputs", root / "prepared"
    design_path = prepared / "design.json"
    design_sha = digest(design_path)
    design = load_json(design_path)
    source = inputs / SOURCE
    if digest(source) != design["sources_sha256"][SOURCE]:
        raise RuntimeError("Source changed after metadata freeze")
    if role == "score":
        if fit_run is None:
            raise ValueError("--fit-run is required for access to reference measurements")
        frozen = load_json(fit_run / "fit_complete.json")
        verified = {
            "design_sha256": design_sha,
            "fit_data_sha256": digest(prepared / "fit_data.npz"),
            "archive_sha256": digest(fit_run / "fitted.pt"),
        }
        if any(frozen[name] != value for name, value in verified.items()):
            raise RuntimeError("Frozen estimator integrity check failed")
    path = prepared / f"{role}_data.npz"
    if path.exists():
        raise FileExistsError(path)
    entries = design[role]
    probes = design["feature_map"]["probes"]
    matrix, audit = build_profiles(source, entries, design["controls"], probes)
    arrays = {name: np.array([row[name] for row in entries]) for name in ("drug", "dose", "plate", "parent", "layout")}
    pending = path.with_suffix(".partial")
    with pending.open("wb") as file:
        np.savez(file, delta=matrix, features=np.array(probes), **arrays)
    pending.replace(path)
    save_json(prepared / f"{role}_materialized.json", audit | {"design_sha256": design_sha, "data_sha256": digest(path)})
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "fit", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fit-run", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root)
    else:
        materialize(args.root, args.stage, args.fit_run)


if __name__ == "__main__":
    main()
