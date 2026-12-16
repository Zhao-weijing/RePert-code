"""Lock the source_7 test batches and the fixed five-plate cohorts using only metadata."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

S, B, P, W, J = ("Metadata_Source", "Metadata_Batch", "Metadata_Plate", "Metadata_Well", "Metadata_JCP2022")
SOURCE = "source_7"
LATE = ("20211121_Run6", "20211126_Run7", "20211211_Run9M")
ROLES = ("train", "cal", "test")
VEHICLE = "JCP2022_033924"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key(*parts):
    return hashlib.blake2b("|".join(map(str, ("jump-r3-refined-v1", *parts))).encode(), digest_size=12).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def layout(plate):
    found = re.search(r"SC1-(\d+)$", plate)
    return found.group(1) if found else plate


def chemicals(path, controls):
    import pandas as pd

    compounds = pd.read_csv(path, dtype=str, keep_default_na=False)
    valid = compounds.Metadata_InChIKey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
    identity = compounds.loc[valid, [J, "Metadata_InChIKey"]].copy()
    identity["structure"] = identity.Metadata_InChIKey.str[:14]
    identity = identity.drop_duplicates([J, "structure"])
    control_structures = set(identity[identity[J].isin(controls)].structure)
    identity = identity[~identity.duplicated(J, keep=False) & ~identity.structure.isin(control_structures)]
    return identity.set_index(J).structure.to_dict()


def read_metadata(old):
    import pandas as pd

    metadata = old / "metadata"
    controls = pd.read_csv(metadata / "perturbation_control.csv", dtype=str, keep_default_na=False)
    positive = controls.loc[controls.Metadata_pert_type.eq("poscon") & controls.Metadata_modality.eq("compound")]
    positives = positive.set_index(J).Metadata_Name.to_dict()
    identity = chemicals(metadata / "compound.csv.gz", set(controls[J]))
    index_path = old / "stage2/jump_profile_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    plate = pd.read_csv(metadata / "plate.csv.gz", dtype=str, keep_default_na=False)
    plate["id"] = plate[[S, B, P]].agg("/".join, axis=1)
    plate = plate[plate.id.isin(index)].copy()
    well = pd.read_csv(metadata / "well.csv.gz", dtype=str, keep_default_na=False)
    well[W] = well[W].str.strip().str.upper()
    # All main and pilot plates below are nominally 384-well COMPOUND.
    site = plate[(plate[S].eq(SOURCE)) & plate.Metadata_PlateType.eq("COMPOUND")].copy()
    merged = well.merge(site, on=[S, P], validate="many_to_one")
    if merged.duplicated(["id", W]).any():
        raise ValueError("An official source_7 physical well maps to more than one treatment")
    data, treatment = {}, defaultdict(dict)
    for p, group in merged.groupby("id", sort=True):
        annotations = {name: sorted(g[W].tolist()) for name, g in group.groupby(J) if name}
        dmso = annotations.get(VEHICLE, [])
        if len(dmso) < 24:
            continue
        site_name, batch, name = p.split("/", 2)
        data[p] = {**index[p], "source": site_name, "batch": batch, "barcode": name, "layout": layout(name),
                   "dmso": dmso, "positive": {k: annotations[k] for k in positives if k in annotations},
                   "n_official_wells": len(group)}
        if len(dmso) == 384:
            continue
        for compound, slots in annotations.items():
            if compound in identity:
                treatment[compound][p] = slots
    inputs = {name: sha(metadata / name) for name in ("plate.csv.gz", "well.csv.gz", "compound.csv.gz", "perturbation_control.csv")}
    inputs["jump_profile_index.json"] = sha(index_path)
    return data, treatment, identity, positives, inputs


def record(compound, structure, supports, reference, treatment, data):
    reps = [{"plate": p, "wells": treatment[compound][p]} for p in supports]
    ref = {"plate": reference, "wells": treatment[compound][reference]}
    units = {data[r["plate"]]["batch"] for r in (*reps, ref)}
    if len(reps) != 4 or len(units) != 5:
        raise ValueError(f"Require four supports and one reference in distinct batches: {compound}")
    return {"compound": compound, "structure": structure, "support": reps, "reference": ref}


def choose_test(data, treatment, identity):
    eligible = {}
    coverage = Counter()
    for drug, plates in treatment.items():
        refs = [p for p in plates if data[p]["batch"] in LATE]
        dev = [p for p in plates if data[p]["batch"] not in LATE]
        distinct = {data[p]["batch"] for p in dev}
        if refs and len(distinct) >= 4:
            eligible[drug] = (refs, dev, distinct)
            coverage.update(dev)
    roles = []
    used = set()
    for drug in sorted(eligible, key=lambda d: (-len(eligible[d][2]), key("test-structure", d))):
        structure = identity[drug]
        if structure in used:
            continue
        refs, dev, _ = eligible[drug]
        ref = min(refs, key=lambda p: key("held-reference", structure, p))
        ranking = sorted(dev, key=lambda p: (data[p]["layout"] != data[ref]["layout"],
                                              -coverage[p], key("test-support", structure, p)))
        support = {}
        for p in ranking:
            support.setdefault(data[p]["batch"], p)
        order = sorted(list(support.values())[:4], key=lambda p: key("fixed-prefix", structure, p))
        roles.append(record(drug, structure, order, ref, treatment, data))
        used.add(structure)
    return roles


def used_plates(cases):
    return {r["plate"] for c in cases for r in (*c["support"], c["reference"])}


def development_options(data, treatment, identity, test):
    held_structures = set(c["structure"] for c in test)
    options = defaultdict(list)
    for drug, plates in treatment.items():
        structure = identity[drug]
        if structure in held_structures:
            continue
        layouts = defaultdict(dict)
        for p in sorted(plates, key=lambda p: key("dev-plate", p)):
            info = data[p]
            if info["batch"] not in LATE:
                layouts[info["layout"]].setdefault(info["batch"], p)
        for block, reps in layouts.items():
            if len(reps) >= 5:
                options[block].append((structure, drug, sorted(reps.values())))
    return options


def choose_dev(data, treatment, options):
    block_structures = {block: {case[0] for case in cases} for block, cases in options.items()}
    candidate = []
    for blocks in combinations(sorted(options), 2):
        supported = set.union(*(block_structures[x] for x in blocks))
        train = set.union(*(v for x, v in block_structures.items() if x not in blocks)) - supported
        if len(supported) >= 500 and len(train) >= 2000:
            # A calibration set of two layouts with at least 500 structures keeps more train plates.
            candidate.append((abs(len(supported) - 600), -len(train), key(*blocks), blocks))
    if not candidate:
        raise ValueError("No plate-disjoint development split meets the train and calibration size goals")
    cal_blocks = set(min(candidate)[-1])
    assigned = set()
    roles = {}
    for role in ("cal", "train"):
        cases = []
        blocks = sorted(x for x in options if (x in cal_blocks) == (role == "cal"))
        for i, block in enumerate(blocks):
            for structure, drug, reps in sorted(options[block], key=lambda t: key("dev-compound", t[0], t[1])):
                if structure in assigned:
                    continue
                ref = reps[i % len(reps)]
                others = sorted(set(reps) - {ref}, key=lambda p: key("fixed-prefix", structure, p))[:4]
                cases.append(record(drug, structure, others, ref, treatment, data))
                assigned.add(structure)
        roles[role] = cases
    return roles, sorted(cal_blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, treatment, identity, positives, inputs = read_metadata(args.old)
    test = choose_test(data, treatment, identity)
    options = development_options(data, treatment, identity, test)
    dev, cal_blocks = choose_dev(data, treatment, options)
    roles = {role: (test if role == "test" else dev[role]) for role in ROLES}
    for role in roles:
        roles[role] = sorted(roles[role], key=lambda c: c["structure"])
    plates = {r: used_plates(x) for r, x in roles.items()}
    structures = {r: {c["structure"] for c in x} for r, x in roles.items()}
    overlap = {f"{a}_{b}": {"structures": len(structures[a] & structures[b]), "plates": len(plates[a] & plates[b])}
               for a, b in combinations(ROLES, 2)}
    if any(x["structures"] for x in overlap.values()) or overlap["train_cal"]["plates"]:
        raise ValueError("A chemical structure crosses roles or a training plate is used for calibration")
    if len(roles["train"]) < 2000 or len(roles["test"]) < 500:
        raise ValueError(f"Insufficient structures: { {r:len(x) for r,x in roles.items()} }")
    full_dmso_train = sorted(p for p, x in data.items() if len(x["dmso"]) == 384 and x["batch"] not in LATE)
    full_dmso_test = sorted(p for p, x in data.items() if len(x["dmso"]) == 384 and x["batch"] in LATE)
    held_references = {c["reference"]["plate"] for c in roles["test"]}
    overlap["test_reference_train"] = len(held_references & plates["train"])
    overlap["test_reference_cal"] = len(held_references & plates["cal"])
    if overlap["test_reference_train"] or overlap["test_reference_cal"]:
        raise ValueError("A test reference plate crossed into development")
    if {data[x]["batch"] for x in (plates["train"] | plates["cal"] | set(full_dmso_train))} & set(LATE):
        raise ValueError("An entire held test batch crossed into development")
    if {data[x]["batch"] for x in held_references} != set(LATE):
        raise ValueError("Expected a test reference from every sealed late batch")
    objects = {p: data[p] for p in sorted(set.union(*plates.values(), set(full_dmso_train), set(full_dmso_test)))}
    counts = {r: {"structures": len(roles[r]), "plates": len(plates[r]),
                  "references": len(set(c["reference"]["plate"] for c in roles[r])),
                  "support_batches": sorted({data[x["plate"]]["batch"] for c in roles[r] for x in c["support"]}),
                  "reference_batches": sorted({data[c["reference"]["plate"]]["batch"] for c in roles[r]})}
              for r in ROLES}
    manifest = {"source": SOURCE, "cell_line": "U2OS", "dose_uM": 0.625, "fit_roles": ["train"],
                "held_batches": LATE, "calibration_layouts": cal_blocks, "input_hashes": inputs,
                "roles": roles, "plate_sets": {r: sorted(p) for r, p in plates.items()},
                "full_dmso_train": full_dmso_train, "full_dmso_test": full_dmso_test, "positive_names": positives,
                "files": objects, "overlaps": overlap, "counts": counts, "total_bytes": sum(o["size"] for o in objects.values()),
                "design": "Choose compound identities and well lists from metadata; use four batch-distinct supports and one fixed reference per structure. Train and cal plates are disjoint. Test may reuse earlier support plates with different treatments. Later reference batches are reserved in full."}
    write_json(args.output / "COHORT_LOCK.json", manifest)
    write_json(args.output / "COHORT_COUNTS.json", {k: manifest[k] for k in (
        "source", "cell_line", "dose_uM", "held_batches", "input_hashes", "overlaps", "counts", "total_bytes",
        "full_dmso_train", "full_dmso_test", "calibration_layouts")})
    print(json.dumps(counts, indent=2), flush=True)
    print(len(objects), manifest["total_bytes"], sha(args.output / "COHORT_LOCK.json"), flush=True)


if __name__ == "__main__":
    main()
