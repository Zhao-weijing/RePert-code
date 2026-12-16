"""Freeze R3 cohorts using identifiers and acquisition metadata only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROLES = ("train", "valid", "test")
SEED = 3407
LINCS_DOSES = (0.04, 0.12, 0.37, 1.11, 3.33, 10.0)
LINCS_REFERENCE = {"BRD-K50691590", "BRD-K60230970"}
LINCS_COLUMNS = [
    "Metadata_broad_sample_type", "Metadata_broad_id", "Metadata_pert_id",
    "Metadata_dose_recode", "Metadata_mmoles_per_liter", "Metadata_Plate",
    "Metadata_Well", "Metadata_Batch_Number", "Metadata_Batch_Date", "Metadata_InChIKey14",
]
BBBC_GE_COLUMNS = ["pert_type", "control_type", "pert_id", "BROAD_CPD_ID",
                   "CPD_SMILES", "det_plate", "pert_dose"]
BBBC_CP_COLUMNS = ["pert_type", "control_type", "Metadata_Plate", "Metadata_broad_sample",
                   "Metadata_pert_id", "Metadata_mmoles_per_liter2", "Metadata_Plate_Map_Name"]
GE_ACQUISITION = r"^(PAC\d+_U2OS_\d+H_X\d+)_B\d+_\w+[LR]$"


def order_key(*parts):
    return sha256(json.dumps((SEED, *parts), ensure_ascii=False).encode()).digest()


def digest(path):
    with path.open("rb") as handle:
        checksum = sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def bbbc_meta(path, modality, role):
    with np.load(path, allow_pickle=True) as source:
        rows = pd.DataFrame({
            "compound": [as_text(x) for x in source["smiles"]],
            "plate": [as_text(x) for x in source["plate"]],
            "dose": [f"{float(x):.2f}" for x in source["dose"]],
        })
    if not np.isfinite(rows["dose"].astype(float)).all():
        raise ValueError(f"Non-finite dose in {path}")
    rows["acquisition"] = rows["plate"]
    if modality == "ge":
        groups = rows["plate"].str.extract(GE_ACQUISITION)[0]
        if groups.isna().any():
            raise ValueError(f"Unknown GE plate naming in {path}")
        rows["acquisition"] = groups
    rows["role"] = role
    rows["row"] = np.arange(len(rows))
    return rows


def bbbc_well_meta(cp_path, ge_path, cp_archived, ge_archived):
    """Join raw Rosetta well records to the frozen compound, dose, plate keys."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    ge_raw = pd.read_csv(ge_path, usecols=BBBC_GE_COLUMNS, dtype=str, keep_default_na=False)
    names = set(cp_archived["compound"])
    canonical = {}
    for s in sorted(set(ge_raw["CPD_SMILES"]) - {""}):
        if s in names:
            canonical[s] = s
        else:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                key = Chem.MolToSmiles(mol)
                # Keep out-of-cohort canonical alternatives in the identity audit.
                canonical[s] = key
    ge_raw["compound"] = ge_raw["CPD_SMILES"].map(canonical)
    treated = ge_raw.loc[ge_raw["pert_type"].eq("trt") & ge_raw["compound"].notna()]
    sample_groups, broad_groups = (
        treated.loc[treated[field].ne("")].groupby(field)["compound"].agg(set)
        for field in ("pert_id", "BROAD_CPD_ID")
    )
    samples, broad_ids = (
        {name: next(iter(keys)) for name, keys in by_id.items() if len(keys) == 1}
        for by_id in (sample_groups, broad_groups)
    )
    cp_raw = pd.read_csv(cp_path, usecols=BBBC_CP_COLUMNS, dtype=str, keep_default_na=False)
    cp_raw["compound"] = cp_raw["Metadata_broad_sample"].map(samples)
    uncharted = ~cp_raw["Metadata_broad_sample"].isin(sample_groups.index)
    cp_raw.loc[uncharted, "compound"] = cp_raw.loc[uncharted, "Metadata_pert_id"].map(broad_ids)
    rows = []
    audit = {}
    for modality, raw, archive, plate, dose in (
        ("CP", cp_raw, cp_archived, "Metadata_Plate", "Metadata_mmoles_per_liter2"),
        ("GE", ge_raw, ge_archived, "det_plate", "pert_dose"),
    ):
        known = raw[plate][raw["pert_type"].eq("control") & raw["control_type"].eq("negcon")]
        keep = raw["pert_type"].eq("trt") & raw[plate].isin(known)
        kept = raw.loc[keep, ["compound", plate, dose]].rename(columns={plate: "plate", dose: "dose"})
        kept["row"] = kept.index.to_numpy()
        numeric_dose = pd.to_numeric(kept["dose"], errors="coerce")
        kept = kept.loc[np.isfinite(numeric_dose) & (numeric_dose > 0)].copy()
        kept["dose"] = numeric_dose.loc[kept.index].map(lambda d: f"{d:.2f}")
        keys = ["compound", "dose", "plate"]
        archived = archive[[*keys, "role", "acquisition"]].drop_duplicates()
        if archived.duplicated(keys).any():
            raise ValueError(f"Ambiguous archived {modality} condition")
        frame = kept.merge(archived, on=keys, how="inner", validate="many_to_one")
        audit[modality] = {
            "raw_wells": len(raw), "vehicle_wells": len(known),
            "archived_condition_plates": len(archived),
            "raw_join_condition_plates": len(frame.drop_duplicates(keys)),
            "raw_join_wells": len(frame),
        }
        rows.append(frame)
    return rows[0], rows[1], {"raw_well_to_archive_key_match": audit}


def lincs_meta(path):
    source = pd.read_csv(path, usecols=LINCS_COLUMNS, dtype=str).fillna("")
    source = source.apply(lambda col: col.str.strip())
    raw_dose = source["Metadata_dose_recode"].replace("", np.nan).fillna(
        source["Metadata_mmoles_per_liter"]
    )
    numeric_dose = pd.to_numeric(raw_dose, errors="coerce").to_numpy()
    distance = np.abs(numeric_dose[:, None] - LINCS_DOSES)
    nearest = np.argmin(distance, axis=1)
    dose = np.asarray([f"{x:g}" for x in LINCS_DOSES])[nearest]
    compound = source["Metadata_broad_id"].replace("", np.nan).fillna(source["Metadata_pert_id"])
    plate = source["Metadata_Plate"]
    controls = source["Metadata_broad_sample_type"].eq("control")
    keep = (
        source["Metadata_broad_sample_type"].eq("trt")
        & (distance.min(axis=1) <= 0.03)
        & ~compound.isin(LINCS_REFERENCE)
        & plate.isin(plate[controls])
    )
    rows = pd.DataFrame({
        "compound": compound[keep], "dose": dose[keep], "plate": plate[keep],
        "acquisition": plate[keep], "row": np.flatnonzero(keep),
        "batch": source.loc[keep, "Metadata_Batch_Number"],
        "date": source.loc[keep, "Metadata_Batch_Date"],
        "inchikey14": source.loc[keep, "Metadata_InChIKey14"],
    })
    if rows["compound"].eq("").any() or rows["plate"].eq("").any():
        raise ValueError("Empty compound or plate in retained LINCS metadata")
    compounds = np.asarray(sorted(rows["compound"].unique()))
    order = np.random.default_rng(SEED).permutation(len(compounds))
    end_train = round(0.6 * len(compounds))
    end_valid = end_train + round(0.2 * len(compounds))
    splits = dict(zip(compounds[order], ["train"] * end_train
                      + ["valid"] * (end_valid - end_train)
                      + ["test"] * (len(compounds) - end_valid)))
    rows["role"] = rows["compound"].map(splits)
    identity = rows.loc[rows["inchikey14"].str.fullmatch(r"[A-Z]{14}"),
                        ["compound", "role", "inchikey14"]].drop_duplicates()
    if identity.duplicated("compound").any():
        raise ValueError("A LINCS Broad ID maps to multiple structural identities")
    collisions = identity.groupby("inchikey14")["role"].nunique()
    # Preserve the more held-out original role for a shared structure. Choose
    # one Broad ID per structure so aliases are neither fit nor bootstrapped twice.
    identity["priority"] = identity["role"].map({"test": 0, "valid": 1, "train": 2})
    representative = identity.sort_values(["priority", "compound"]).drop_duplicates("inchikey14")
    audited = rows.loc[rows["compound"].isin(representative["compound"])].copy()
    return audited, {
        "raw_wells": len(source),
        "control_wells": int(controls.sum()),
        "treatment_wells": len(rows),
        "inventory_before_structure_deduplication": summarize(rows),
        "structure_audit": {
            "missing_inchikey14_compounds": len(compounds) - len(identity),
            "extra_broad_ids_with_shared_connectivity": len(identity) - len(representative),
            "connectivity_keys_spanning_historical_roles": int((collisions > 1).sum()),
            "excluded_compounds_by_role": (
                rows.loc[~rows["compound"].isin(representative["compound"])]
                .groupby("role")["compound"].nunique().to_dict()
            ),
        },
        "batch_counts_per_condition": histogram(
            rows.groupby(["compound", "dose"])["batch"].nunique()
        ),
        "plate_counts_per_batch": rows.groupby("batch")["plate"].nunique().to_dict(),
        "plate_counts_per_date": rows.groupby("date")["plate"].nunique().to_dict(),
    }


def histogram(values):
    return dict(sorted(Counter(int(x) for x in values).items()))


def summarize(rows):
    units = rows.groupby(["compound", "dose"])["acquisition"].nunique()
    return {
        "wells_or_rows": len(rows),
        "conditions": len(units),
        "compounds": rows["compound"].nunique(),
        "physical_plates": rows["plate"].nunique(),
        "per_condition_acquisitions": histogram(units),
        "conditions_ge4": int((units >= 4).sum()),
        "conditions_ge5": int((units >= 5).sum()),
        "compounds_ge4": int(units[units >= 4].index.get_level_values(0).nunique()),
        "compounds_ge5": int(units[units >= 5].index.get_level_values(0).nunique()),
    }


def acquisition_index(rows):
    groups = defaultdict(dict)
    for (compound, dose, acquisition), records in rows.groupby(
        ["compound", "dose", "acquisition"], sort=True
    ):
        groups[compound, dose][acquisition] = [int(i) for i in records["row"]]
    return groups


def make_plan(cp, ge, max_support, held_plates, dataset, structures=None):
    design = {}
    packet_counts = {}
    cluster = structures.__getitem__ if structures is not None else str
    for role in ROLES:
        target = acquisition_index(cp[cp["role"].eq(role)])
        source = acquisition_index(ge[ge["role"].eq(role)]) if ge is not None else None
        ref_groups = defaultdict(list)
        ge_groups = defaultdict(list)
        selected = {}
        for (compound, dose), measurements in target.items():
            for plate, indices in measurements.items():
                ref_groups[plate, dose].append((compound, indices))
            if source is not None and (compound, dose) in source:
                options = source[compound, dose]
                ge_plate = min(options, key=lambda p: order_key(dataset, "GE", p))
                selected[compound, dose] = (ge_plate, options[ge_plate])
                ge_groups[ge_plate, dose].append((compound, options[ge_plate]))

        cases = []
        for (compound, dose), measurements in target.items():
            support = sorted(measurements.keys() - held_plates,
                             key=lambda p: order_key(dataset, "CP-support", p))
            reference_options = measurements.keys() & held_plates if role == "test" else set(support)
            if source is not None and (compound, dose) not in selected:
                continue
            if len(support) < max_support + (role != "test") or not reference_options:
                continue
            held = min(reference_options, key=lambda p: order_key(dataset, "CP-reference", p))
            support = [p for p in support if p != held]
            case = {
                "compound": compound, "dose": dose, "reference_plate": held,
                "reference": measurements[held],
                "support_plates": support,
                "support": [measurements[p] for p in support],
            }
            if structures is not None:
                case["structure"] = cluster(compound)
            if source is not None:
                case["ge_acquisition"], case["ge"] = selected[compound, dose]
            cases.append(case)
        eligible = len(cases)
        if role == "test":
            for case in cases:
                compound, dose = case["compound"], case["dose"]
                donors = sorted(
                    (item for item in ref_groups[case["reference_plate"], dose]
                     if cluster(item[0]) != cluster(compound)),
                    key=lambda item: order_key(dataset, "E", compound, dose, item[0]),
                )[:32]
                case["foreign_reference"] = [indices for _, indices in donors]
                case["foreign_compounds"] = [donor for donor, _ in donors]
                if source is not None:
                    matches = sorted(
                        (item for item in ge_groups[case["ge_acquisition"], dose]
                         if cluster(item[0]) != cluster(compound)),
                        key=lambda item: order_key(dataset, "GE-foreign", compound, dose, item[0]),
                    )
                    case["ge_foreign"] = matches[0][1] if matches else []
                    case["ge_foreign_compound"] = matches[0][0] if matches else None
            cases = [
                case for case in cases if case["foreign_reference"]
                and (source is None or case["ge_foreign"])
            ]
            if source is not None:
                # A cyclic shift of a hash-sorted list gives a permutation with no self-pairs.
                shuffled = sorted(cases, key=lambda x: order_key("GE-shuffle", x["compound"], x["dose"]))
                for shift in range(1, len(shuffled)):
                    donors = shuffled[shift:] + shuffled[:shift]
                    if all(cluster(a["compound"]) != cluster(b["compound"])
                           for a, b in zip(shuffled, donors)):
                        for a, b in zip(shuffled, donors):
                            a["ge_shuffle"] = b["ge"]
                            a["ge_shuffle_compound"] = b["compound"]
                        break
                if cases and "ge_shuffle" not in cases[0]:
                    raise ValueError("No GE derangement across different compounds")
        design[role] = cases
        packet_counts[role] = {
            "conditions_before_donor_filter": eligible,
            "conditions": len(cases),
            "compounds": len({case["compound"] for case in cases}),
            "reference_plates": len({case["reference_plate"] for case in cases}),
            "min_e_donors": min((len(case.get("foreign_reference", [])) for case in cases), default=0),
            "median_e_donors": (
                float(np.median([len(case["foreign_reference"]) for case in cases]))
                if role == "test" and cases else None
            ),
        }
        if structures is not None:
            packet_counts[role]["structure_clusters"] = len({case["structure"] for case in cases})
    for role in ("train", "valid"):
        seen = {p for entry in design[role] for p in [entry["reference_plate"], *entry["support_plates"]]}
        if seen & held_plates:
            raise AssertionError("Evaluation reference plate present in development")
    compounds = {role: {cluster(entry["compound"]) for entry in design[role]} for role in ROLES}
    if sum(map(len, compounds.values())) != len(set.union(*compounds.values())):
        raise AssertionError("Compound leakage")
    return design, packet_counts


def block_bbbc_structures(cp, ge):
    from rdkit import Chem

    inventory = pd.concat([cp[["compound", "role"]], ge[["compound", "role"]]]).drop_duplicates()
    structures = {}
    for name in sorted(inventory["compound"].unique()):
        mol = Chem.MolFromSmiles(name)
        key = Chem.MolToInchiKey(mol) if mol is not None else ""
        if key:
            structures[name] = key.split("-", 1)[0]
    owner = {}
    for role in reversed(ROLES):
        for k in inventory.loc[inventory.role.eq(role), "compound"].map(structures).dropna():
            owner.setdefault(k, role)

    def restrict(df):
        retained = df["compound"].map(structures).map(owner).eq(df["role"])
        names = df.loc[~retained, ["compound", "role"]].drop_duplicates()
        return df[retained].copy(), names.groupby("role").size().to_dict()

    cp, cp_removed = restrict(cp)
    ge, ge_removed = restrict(ge)
    by_role = {
        role: set(df["compound"].map(structures))
        for role, df in pd.concat([cp, ge]).groupby("role")
    }
    if sum(map(len, by_role.values())) != len(set.union(*by_role.values())):
        raise ValueError("BBBC047 connectivity shared across roles")
    return cp, ge, structures, {
        "priority": ["test", "valid", "train"],
        "unresolved_smiles": inventory["compound"].nunique() - len(structures),
        "removed_cp_labels_by_role": cp_removed,
        "removed_ge_labels_by_role": ge_removed,
        "retained_structures_before_cohort": {role: len(keys) for role, keys in by_role.items()},
    }


def publish(out, dataset, cp, ge, paths, extra=None, structures=None, prior=None):
    held = set(prior["held_plate_ids"]) if prior is not None else {
        plate for plate in cp["plate"].unique()
        if int.from_bytes(order_key(dataset, "evaluation-plate", plate)[:4], "big") < 2**32 / 5
    }
    curve, curve_counts = make_plan(cp, None, 4, held, dataset, structures)
    # The 1R GE experiment uses the same global CP-reference mask.
    joint, joint_counts = make_plan(cp, ge, 1, held, dataset, structures) if ge is not None else (None, None)
    summary = {
        "dataset": dataset,
        "input_paths": {k: str(p.resolve()) for k, p in paths.items()},
        "source_sha256": {k: digest(p) for k, p in paths.items()},
        "seed": SEED,
        "cp_inventory": {
            name: summarize(cp if name == "all" else cp[cp["role"].eq(name)])
            for name in ("all", *ROLES)
        },
        "held_plate_ids": sorted(held),
        "curve": curve_counts,
        "joint": joint_counts,
    }
    if ge is not None:
        summary["ge_inventory_parent_acquisition"] = {
            name: summarize(ge if name == "all" else ge[ge["role"].eq(name)])
            for name in ("all", *ROLES)
        }
    if extra:
        summary.update(extra)
    if prior is not None:
        if summary["source_sha256"] != prior["source_sha256"]:
            raise ValueError("The corrected BBBC047 run must use the original raw and archive files")
        for assay, target in (("curve", curve), ("joint", joint)):
            previous = {(c["compound"], c["dose"]): c for c in prior["cases"][assay]["test"]}
            current = {(c["compound"], c["dose"]): c for c in target["test"]}
            if not current.keys() <= previous.keys():
                raise ValueError(f"New evaluation conditions appeared in {assay}")
            for key, case in current.items():
                names = ("reference", "support", "reference_plate", "support_plates", "ge", "ge_acquisition")
                if any(case.get(name) != previous[key].get(name) for name in names):
                    raise ValueError(f"Input or reference changed in {assay}: {key}")
            summary[assay]["test"]["previous_conditions"] = len(previous)
            summary[assay]["test"]["kept_reference_rows_verified"] = True
    prefix = out / dataset
    packet = {"curve": curve, "joint": joint}
    encode = lambda data: (json.dumps(data, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    summary["design_sha256"] = sha256(encode(packet)).hexdigest()
    for suffix, data in (("design", packet), ("audit", summary)):
        path = prefix.with_suffix(f".{suffix}.json")
        temp = path.with_suffix(".part")
        temp.write_bytes(encode(data))
        temp.replace(path)
    print(f"{dataset} {json.dumps({'curve': curve_counts, 'joint': joint_counts})}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbbc", type=Path, help="Directory containing the six frozen plate row NPZs")
    parser.add_argument("--bbbc-cp-wells", type=Path)
    parser.add_argument("--bbbc-ge-wells", type=Path)
    parser.add_argument("--relock-bbbc-from", type=Path, help="Original raw BBBC047 design directory")
    parser.add_argument("--lincs", type=Path, help="LINCS Pilot 1 well-level CP CSV or CSV.GZ")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bbbc is None and args.lincs is None:
        parser.error("provide at least one source")
    if bool(args.bbbc_cp_wells) != bool(args.bbbc_ge_wells) or (args.bbbc_cp_wells and not args.bbbc):
        parser.error("provide both raw BBBC047 well sources together with the frozen cohort")
    if args.relock_bbbc_from and not args.bbbc_cp_wells:
        parser.error("structure blocking requires the original raw BBBC047 sources")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.bbbc:
        paths = {
            f"{role}_{mod}": args.bbbc / f"{role}_{mod}_plate_rows.npz"
            for mod in ("cp", "ge") for role in ROLES
        }
        cp, ge = (
            pd.concat([bbbc_meta(paths[f"{role}_{mod}"], mod, role) for role in ROLES],
                      ignore_index=True)
            for mod in ("cp", "ge")
        )
        raw_audit = None
        if args.bbbc_cp_wells:
            cp, ge, raw_audit = bbbc_well_meta(args.bbbc_cp_wells, args.bbbc_ge_wells, cp, ge)
            paths.update(cp_well_csv=args.bbbc_cp_wells, ge_well_csv=args.bbbc_ge_wells)
        structures = prior = None
        if args.relock_bbbc_from:
            prior = json.loads((args.relock_bbbc_from / "BBBC047.audit.json").read_text(encoding="utf-8"))
            source = args.relock_bbbc_from / "BBBC047.design.json"
            if digest(source) != prior["design_sha256"]:
                raise ValueError("Original BBBC047 design differs from its audit")
            prior["cases"] = json.loads(source.read_text(encoding="utf-8"))
            cp, ge, structures, raw_audit["structure_relock"] = block_bbbc_structures(cp, ge)
        publish(args.out, "BBBC047", cp, ge, paths, raw_audit, structures, prior)
    if args.lincs:
        cp, extra = lincs_meta(args.lincs)
        publish(args.out, "LINCS", cp, None, {"well_csv": args.lincs}, extra)


if __name__ == "__main__":
    main()
