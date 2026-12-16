"""Freeze the official sci-Plex3 drug split with a global culture-plate holdout."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import md5, sha256
from itertools import chain
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.sparse import csr_matrix

CELLS = ("A549", "K562", "MCF7")
REPS = ("rep1", "rep2")
SEEDS = (42, 2025, 3407)
LOCK_SEED = 3407
DOSES = (10, 100, 1000, 10000)
META = "GSM4150378_sciPlex3_pData.txt.gz"
CHEMISTRY = "GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz"
PLAN = "own_cell_unseen_PLAN.json"
H5 = "sciplex3.h5ad"
GENES = "sci_genes.txt.gz"
RAW_MD5 = "d1f51b9f8de35ca07638132539da9a99"
GENE_SHA = "fbe43028cfb75dc5ebf383cbbbb100da6b51e7be8e2e74f6354f7c59b9fda7c2"
HVG = 2000
NATIVE_PER_REP = 96
VEHICLE_PANEL = 64
NATIVE_CPM = 1e4
PSEUDOBULK_CPM = 1e6


def digest(path, new_hash=sha256):
    h = new_hash()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable(*values):
    h = sha256("|".join(map(str, (LOCK_SEED, *values))).encode())
    return int.from_bytes(h.digest()[:8], "big")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_npz(path, **arrays):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    temporary.replace(path)


def obs_column(group, key):
    field = group[key]
    if isinstance(field, h5py.Group):
        codes = field["codes"][:]
        data = field["categories"]
        domain = data.asstr()[:] if data.dtype.kind in ("O", "S", "U") else data[:]
        values = domain[codes.astype(np.int64).clip(0)].astype(object)
        values[codes < 0] = None
        return values
    return field.asstr()[:] if field.dtype.kind in ("O", "S", "U") else field[:]


def same_column(a, b):
    return np.array_equal(pd.Series(a).fillna("<NA>").astype(str), pd.Series(b).fillna("<NA>").astype(str))


def validate_crosswalk(inputs, metadata):
    if digest(inputs / H5, md5) != RAW_MD5 or digest(inputs / GENES) != GENE_SHA:
        raise RuntimeError("Public source digests do not match the authorized release")
    with h5py.File(inputs / H5, "r") as f:
        obs = f["obs"]
        idx = obs.attrs["_index"]
        if not same_column(obs_column(obs, idx), metadata.index):
            raise RuntimeError("GEO cell order differs from H5AD")
        names = metadata["product_name"].replace({"Vehicle": "control"})
        for observed, expected in (
            ("cell_line", metadata.cell_type), ("replicate", metadata.replicate),
            ("plate", metadata.plate_oligo), ("perturbation", names),
        ):
            if not same_column(obs_column(obs, observed), expected):
                raise RuntimeError(f"GEO cell identity cross-check failed for {observed}")
        for observed, expected in (("dose_value", metadata.dose), ("time", metadata.time_point),
                                   ("ncounts", metadata["n.umi"])):
            left = pd.to_numeric(pd.Series(obs_column(obs, observed)), errors="coerce").to_numpy()
            right = pd.to_numeric(expected, errors="coerce").to_numpy()
            if not np.array_equal(left, right, equal_nan=True):
                raise RuntimeError(f"GEO numeric cross-check failed for {observed}")
        shape = tuple(int(x) for x in f["X"].attrs["shape"])
        if shape != (len(metadata), 110984) or f["X"].attrs["encoding-type"] != "csr_matrix":
            raise RuntimeError(f"Unexpected assay shape or sparse layout {shape}")
    if not same_column(metadata["cell"], metadata.index):
        raise RuntimeError("GEO index and barcode fields differ")
    return shape


def frozen_roles(inputs):
    frozen = read_json(inputs / PLAN)
    archived = read_json(inputs / "original_split_lock.json")
    result = {}
    for line in CELLS:
        spec = frozen["folds"][line]["own_cell_unseen"]
        roles = {d: role for role in ("train", "valid", "test") for d in spec[role + "_drugs"]}
        for role, origin in (("train", "base"), ("valid", "calibration"), ("test", "confirmation")):
            if not set(spec[role + "_drugs"]).issubset(archived[origin]):
                raise RuntimeError("The frozen own-cell scope disagrees with the original split")
        if len(roles) != 183:
            raise RuntimeError("Expected 183 disjoint official drug assignments")
        result[line] = roles
    if any(result[line] != result[CELLS[0]] for line in CELLS):
        raise RuntimeError("The frozen own-cell condition universe differs by line")
    return result


def structures(inputs, single):
    RDLogger.DisableLog("rdApp.*")
    map_table = pd.read_csv(inputs / CHEMISTRY, sep="\t").dropna(subset=["SMILES"])
    raw = map_table.groupby("catalog_number").SMILES.agg(lambda s: set(s))
    by_cat = {}
    for code, aliases in raw.items():
        parsed = {Chem.MolToSmiles(mol) for s in aliases if (mol := Chem.MolFromSmiles(s)) is not None}
        if len(parsed) != 1:
            raise RuntimeError(f"Compound {code} has ambiguous structure metadata")
        by_cat[code] = next(iter(parsed))
    result = {}
    for drug, catalogs in single.groupby("product_name").catalog_number:
        mapped = {by_cat[code] for code in set(catalogs) if code in by_cat}
        if len(mapped) != 1:
            raise RuntimeError(f"Missing or ambiguous structure for {drug}")
        result[drug] = next(iter(mapped))
    return result


def pick_plates(entries):
    """Maximize sealed test drugs and conditions from metadata only."""
    plates = sorted({p for entry in entries for p in entry["plates"]})
    if len(plates) > 20:
        raise RuntimeError("Unexpected plate geometry for sci-Plex3")
    bits = {plate: 1 << i for i, plate in enumerate(plates)}
    masks = np.arange(1 << len(plates), dtype=np.uint32)
    physical = np.array([sum(bits[p] for p in e["plates"]) for e in entries], dtype=np.uint32)
    roles = np.array([e["role"] for e in entries])
    labels = np.array([e["drug"] for e in entries])
    good = np.ones(len(masks), dtype=bool)
    for role in ("train", "valid"):
        relevant = physical[roles == role]
        kept = np.zeros(len(masks), dtype=np.int32)
        for pair, frequency in Counter(relevant).items():
            kept += ((masks & pair) == 0) * frequency
        good &= 2 * kept >= len(relevant)
    candidates = masks[good]
    test_bits, test_drug = physical[roles == "test"], labels[roles == "test"]
    cover = np.zeros(len(candidates), dtype=np.int32)
    for name in np.unique(test_drug):
        has_any = np.zeros(len(candidates), dtype=bool)
        for mask in set(test_bits[test_drug == name]):
            has_any |= (candidates & mask) == mask
        cover += has_any
    finalists = candidates[cover == cover.max()]
    blocks = sorted(set(test_bits))
    def priority(mask):
        n = int(np.sum((mask & test_bits) == test_bits))
        n_pairs = sum((mask & b) == b for b in blocks)
        keep = int(np.sum(((mask & physical) == 0) & (roles == "train")))
        return (-n, -n_pairs, -keep, int(mask))
    best = min(finalists, key=priority)
    if not best or not int(cover.max()):
        raise RuntimeError("No doubly sealed test condition compatible with the official split")
    return {p for p, bit in bits.items() if best & bit}


def freeze(root):
    inputs = root / "inputs"
    m = pd.read_csv(inputs / META, sep=" ", low_memory=False)
    shape = validate_crosswalk(inputs, m)
    roles = frozen_roles(inputs)
    eligible = m[m.time_point.eq(24) & m.cell_type.isin(CELLS) & m.replicate.isin(REPS)].copy()
    eligible["source_row"] = m.index.get_indexer(eligible.index)
    if not same_column(eligible.culture_plate, eligible.plate_oligo):
        raise RuntimeError("Culture plate and archived plate join differ")
    if (eligible.groupby("culture_plate").cell_type.nunique() != 1).any():
        raise RuntimeError("Physical plates span several cell types")
    if (eligible.groupby("culture_plate").replicate.nunique() != 1).any():
        raise RuntimeError("Physical plates span biological repeats")
    controls = {p: sorted(group.source_row.tolist()) for p, group in eligible[eligible.product_name.eq("Vehicle")].groupby("culture_plate")}
    treated = eligible[eligible.product_name.isin(roles[CELLS[0]]) & eligible.dose.isin(DOSES)]
    chemistry = structures(inputs, treated)
    for role in ("train", "valid"):
        active = {chemistry[d] for d, r in roles[CELLS[0]].items() if r == role}
        held = {chemistry[d] for d, r in roles[CELLS[0]].items() if r == "test"}
        if not active.isdisjoint(held):
            raise RuntimeError("A test structure occurs in training or validation")
    by_line = {}
    for cell in CELLS:
        groups = {}
        for (d, c, dose, rep, p), group in treated[treated.cell_type.eq(cell)].groupby(
            ["product_name", "cell_type", "dose", "replicate", "culture_plate"]
        ):
            rows = sorted(group.source_row.tolist())
            if len(rows) < 50 or p not in controls:
                continue
            group_opts = groups.setdefault((d, int(dose)), {})
            previous = group_opts.get(rep)
            if previous is None or (-len(rows), p) < (-len(previous[1]), previous[0]):
                group_opts[rep] = (p, rows)
        by_line[cell] = {name: data for name, data in groups.items() if set(REPS) == set(data)}
    common = set.intersection(*(set(by_line[line]) for line in CELLS))
    expected = {(drug, int(dose)) for drug, dose in read_json(inputs / PLAN)["units"]}
    if common != expected or {d for d, _ in common} != set(roles[CELLS[0]]):
        raise RuntimeError(f"Historical common roster mismatch: {len(common - expected)} extra, {len(expected - common)} missing")
    names = sorted(chemistry)
    compound_fp = fingerprint(chemistry, names)
    identities = {
        d: (Chem.MolToSmiles(rdMolStandardize.FragmentParent(Chem.MolFromSmiles(chemistry[d]))), fp.tobytes())
        for d, fp in zip(names, compound_fp)
    }
    dev = [identities[d] for d in names if roles[CELLS[0]][d] != "test"]
    parents, signatures = {f[0] for f in dev}, {f[1] for f in dev}
    aliases = sorted(d for d in names if roles[CELLS[0]][d] == "test"
                     and (identities[d][0] in parents or identities[d][1] in signatures))
    cells, overview = {}, {}
    for line in CELLS:
        entries = []
        for drug, dose in sorted(common):
            paired = by_line[line][drug, dose]
            entries.append({
                "drug": drug, "dose": dose, "role": roles[line][drug],
                "plates": [paired[r][0] for r in REPS], "rows": [paired[r][1] for r in REPS],
            })
        eligible_entries = [e for e in entries if e["role"] != "test" or e["drug"] not in aliases]
        plate_set = pick_plates(eligible_entries)
        admitted = {}
        for role in ("train", "valid", "test"):
            pool = [e for e in entries if e["role"] == role]
            keep = [e for e in pool if e["drug"] not in aliases and set(e["plates"]) <= plate_set] if role == "test" else [
                e for e in pool if set(e["plates"]).isdisjoint(plate_set)]
            admitted[role] = keep
        training_plates = sorted({p for row in admitted["train"] for p in row["plates"]})
        fixed_controls = [i for p in training_plates for i in controls[p]]
        fixed_controls.sort(key=lambda i: stable("vehicle", line, i))
        cells[line] = {"roles": admitted, "test_plates": sorted(plate_set),
                       "training_plates": training_plates, "vehicle_panel": sorted(fixed_controls[:VEHICLE_PANEL])}
        overview[line] = {
            "design_counts": {
                role: {"compounds": len({r["drug"] for r in admitted[role]}),
                       "conditions": len(admitted[role]), "dose_counts": dict(Counter(row["dose"] for row in admitted[role])),
                       "plate_pairs": len({tuple(r["plates"]) for r in admitted[role]}),
                       "official_conditions": sum(e["role"] == role for e in entries),
                       "official_drugs": sum(value == role for value in roles[line].values())}
                for role in admitted
            },
            "test_plates": sorted(plate_set), "n_training_plates": len(training_plates),
        }
    sealed = {p for line in CELLS for p in cells[line]["test_plates"]}
    if any(sealed.intersection(r["plates"]) for cell in cells.values() for role in ("train", "valid") for r in cell["roles"][role]):
        raise RuntimeError("Globally reserved culture plate leaked into development")
    manifest = {
        "mode": "sciPlex3 own_cell_unseen, prefreeze metadata only", "cells": cells, "overview": overview,
        "common_condition_count": len(common), "matching_cell_count": len(eligible), "h5_shape": shape,
        "source_sha256": {file: digest(inputs / file) for file in (META, CHEMISTRY, GENES, PLAN, "original_split_lock.json")},
        "excluded_test_aliases": aliases,
        "h5ad_md5": RAW_MD5, "controls": controls, "structure": chemistry,
        "physical_rule": "GEO culture_plate, both original biological repeats held; retain at least half the train and validation conditions per cell. Maximize distinct test drugs, then test conditions and plate-pair coverage using metadata.",
    }
    dest = root / "prepared"
    write_json(dest / "design.json", manifest)
    write_json(dest / "overview.json", overview | {"excluded_test_aliases": aliases})
    print(json.dumps(overview, indent=2), flush=True)


def group_counts(h5, groups, columns=None, samples=()):
    """Aggregate only the selected row indices into groups and optional native cells."""
    x = h5["X"]
    total, dimension = tuple(x.attrs["shape"])
    n_features = dimension if columns is None else len(columns)
    profiles = np.zeros((len(groups), n_features), dtype=np.float64)
    library_size = np.zeros(len(groups), dtype=np.float64)
    native = np.zeros((len(samples), n_features), dtype=np.float16)
    rows = np.asarray(list(chain.from_iterable(groups)), dtype=np.int64)
    ids = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    order = rows.argsort()
    rows, ids = rows[order], ids[order]
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("A cell belongs to multiple aggregation groups")
    pointers = x["indptr"][:]
    native_ptr = np.full(total, -1, dtype=np.int32)
    if len(samples):
        native_ptr[np.asarray(samples)] = np.arange(len(samples))
    # Contiguous HDF5 accesses, with selection performed before aggregation or transforms.
    block = 4096
    for start in np.unique(rows // block * block):
        stop = min(start + block, total)
        lo, hi = int(pointers[start]), int(pointers[stop])
        sl = slice(*rows.searchsorted([start, stop]))
        selected = rows[sl]
        c = csr_matrix((x["data"][lo:hi], x["indices"][lo:hi], pointers[start:stop + 1] - lo),
                       shape=(stop - start, dimension))[selected - start]
        if c.data.min(initial=0) < 0:
            raise RuntimeError("Expected nonnegative source counts")
        depth = np.asarray(c.sum(axis=1)).ravel().astype(np.float64)
        np.add.at(library_size, ids[sl], depth)
        selector = csr_matrix((np.ones(len(c.indptr) - 1), (ids[sl], np.arange(c.shape[0]))),
                              shape=(len(groups), c.shape[0]))
        subset = c if columns is None else c[:, columns]
        entries = (selector @ subset).tocoo()
        profiles[entries.row, entries.col] += entries.data
        native_idx = native_ptr[selected]
        keep = native_idx >= 0
        if keep.any():
            if not np.all(depth[keep] > 0):
                raise RuntimeError("A sampled native cell has zero library")
            native[native_idx[keep]] = np.log1p(NATIVE_CPM * subset[keep].toarray() / depth[keep, None])
    if not np.all(library_size > 0) or np.any(profiles[:, -1] < 0):
        raise RuntimeError("Invalid pseudobulk aggregation")
    return np.log1p(PSEUDOBULK_CPM * profiles / library_size[:, None]).astype(np.float32), native


def fit_features(h5, inputs, spec, ctl):
    rows = [ctl[plate] for plate in spec["training_plates"]]
    bulk, _ = group_counts(h5, rows)
    annotation = pd.read_csv(inputs / GENES, sep=" ", dtype=str)
    if list(annotation.columns) != ["id", "gene_short_name"] or len(annotation) != 110983 or np.any(bulk[:, -1] != 0):
        raise RuntimeError("GEO gene order/tail check failed")
    ids = annotation.id.str.split(".").str[0]
    unambiguous = ids.str.startswith("ENSG") & ~ids.duplicated(keep=False)
    indices = np.flatnonzero(unambiguous.to_numpy())
    variance = bulk[:, indices].var(axis=0, ddof=1)
    keep = np.sort(indices[np.argsort(variance, kind="stable")[-HVG:]])
    if len(keep) != HVG:
        raise RuntimeError("Insufficient feature coverage")
    return keep, ids.iloc[keep].to_numpy(dtype=str)


def fingerprint(structure, drugs):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    lookup = {}
    for drug in sorted(set(drugs)):
        v = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(Chem.MolFromSmiles(structure[drug])), v)
        lookup[drug] = v
    return np.stack([lookup[d] for d in drugs])


def materialize_cell(root, h5, design, line, role, features, genes):
    spec = design["cells"][line]
    entries = spec["roles"][role]
    plate_names = sorted(set(chain.from_iterable(r["plates"] for r in entries)))
    position = {p: i for i, p in enumerate(plate_names)}
    control_rows = [design["controls"][p] for p in plate_names]
    treatment_rows = [rows for entry in entries for rows in entry["rows"]]
    native_cells, native_cond = [], []
    if role == "train":
        for i, selected in enumerate(treatment_rows):
            ids = sorted(selected, key=lambda row: stable("native", line, row))[:NATIVE_PER_REP]
            native_cells.extend(ids)
            native_cond.extend([i // 2] * len(ids))
        panel = set(spec["vehicle_panel"])
        for i in chain.from_iterable(control_rows):
            native_cells.append(i)
            native_cond.append(-1 if i in panel else -2)
    bulk, native = group_counts(h5, control_rows + treatment_rows, features, native_cells)
    control_bulk = bulk[:len(control_rows)]
    treatment_bulk = bulk[len(control_rows):].reshape(len(entries), 2, HVG)
    baseline = control_bulk[np.array([[position[p] for p in row["plates"]] for row in entries])]
    delta = treatment_bulk - baseline
    drugs = np.array([r["drug"] for r in entries])
    out = root / "prepared" / line / (role + ".npz")
    write_npz(out, gene_idx=features, gene_ids=genes, drugs=drugs,
              dose_nm=np.asarray([r["dose"] for r in entries], dtype=np.float32),
              plates=np.asarray([r["plates"] for r in entries]),
              fp=fingerprint(design["structure"], drugs), rep_delta=delta, rep_control=baseline,
              native=native, native_cond=np.asarray(native_cond, dtype=np.int32))
    print(line, role, len(entries), len(set(drugs)), native.shape, flush=True)
    return digest(out)


def materialize(root, role, line):
    prepared = root / "prepared"
    design_file = prepared / "design.json"
    design = read_json(design_file)
    inputs = root / "inputs"
    with h5py.File(inputs / H5, "r") as h5:
        if role == "development":
            idx, genes = fit_features(h5, inputs, design["cells"][line], design["controls"])
            hashes = {r: materialize_cell(root, h5, design, line, r, idx, genes) for r in ("train", "valid")}
        else:
            frozen = read_json(root / "fit" / "fit_complete.json")
            if frozen["design_sha256"] != digest(design_file):
                raise RuntimeError("Fit and archived test design do not agree")
            for filename, expected in frozen["checkpoint_sha256"].items():
                if digest(root / "fit" / filename) != expected:
                    raise RuntimeError("Frozen student checkpoint is incomplete")
            with np.load(prepared / line / "train.npz", allow_pickle=False) as train:
                idx, genes = train["gene_idx"], train["gene_ids"]
            hashes = {"test": materialize_cell(root, h5, design, line, "test", idx, genes)}
    write_json(prepared / line / f"{role}_complete.json",
               {"design_sha256": digest(design_file), "profile_sha256": hashes, "genes": len(genes)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("freeze", "development", "test"))
    parser.add_argument("--line", choices=CELLS)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root)
    else:
        if args.line is None:
            parser.error("--line is required")
        materialize(args.root, args.stage, args.line)


if __name__ == "__main__":
    main()
