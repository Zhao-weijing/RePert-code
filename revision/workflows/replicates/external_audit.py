"""Count public treatment and acquisition metadata for the R3 feasibility audit."""

import argparse
from ast import literal_eval
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ARC = "https://storage.googleapis.com/arc-institute-virtual-cell-atlas"
JUMP_COMMIT = "016e865fa0691244e0860943e41c7d6a88ed2580"
JUMP = f"https://raw.githubusercontent.com/jump-cellpainting/datasets/{JUMP_COMMIT}/metadata"
TAHOE = f"{ARC}/tahoe100M/2025-02-25/metadata"
TAHOE_OBS = (f"{TAHOE}/obs_metadata.parquet?generation=1765942135073118", 2293981573)
TAHOE_SAMPLE = f"{TAHOE}/sample_metadata.parquet?generation=1765942065021342"
TAHOE_CROSS_LINE_EXCLUSIONS = {"CVCL_1577", "CVCL_1571", "CVCL_1531"}
TAHOE_ANCHOR = '["adagrasib", "0.05"]'
VCC = f"{ARC}/virtual-cell-challenge/2025"
VCC_OBJECTS = (
    ("train", "Training", 15482497461, 1765904883947296, 1765906581937013, 2824),
    ("validation", "Validation", 6928967541, 1765905029341737, 1765906468730692, 978),
    ("test", "Test", 11950739168, 1765905295402700, 1765906557881304, 1894),
)
JUMP_FILES = {"plate.csv.gz": 9690, "well.csv.gz": 5975108, "perturbation_control.csv": 740}


def session():
    result = requests.Session()
    result.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
    )))
    return result


def bounded_download(url, size):
    with session() as client, client.get(url, timeout=(10, 60), stream=True) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(1 << 20):
            data.extend(chunk)
            if len(data) > size:
                raise ValueError(f"Size exceeds pinned metadata object: {url}")
    if len(data) != size:
        raise ValueError(f"Wrong byte count for {url}: {len(data)} != {size}")
    return bytes(data)


def fetch_range(client, url, size, start, length, timeout=(12, 60)):
    end = start + length - 1
    requested = f"bytes {start}-{end}/{size}"
    with client.get(url, headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
    }, stream=True, timeout=timeout) as response:
        if response.status_code != 206 or response.headers.get("Content-Range") != requested:
            raise OSError(f"Expected {requested}, got {response.status_code} "
                          f"{response.headers.get('Content-Range')}")
        data = response.raw.read(length)
    if len(data) != length:
        raise OSError(f"Short metadata range {requested}")
    return data


class MetadataRanges(io.RawIOBase):
    def __init__(self, url, size, byte_limit):
        self.url = url
        self.size = size
        self.byte_limit = byte_limit
        self.client = session()
        self.position = 0
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if self.position < 0:
            raise ValueError("Negative seek")
        return self.position

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Require a bounded metadata range")
        size = max(0, min(size, self.size - self.position))
        if not size:
            return b""
        if size + self.transferred > self.byte_limit:
            raise ValueError("Metadata byte limit exceeded")
        data = fetch_range(self.client, self.url, self.size, self.position, size)
        self.position += size
        self.transferred += size
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.client.close()
        super().close()


def hist(values):
    return dict(sorted(Counter(int(x) for x in values).items()))


def vcc_one(spec):
    import h5py

    split, stem, size, generation, csv_generation, csv_size = spec
    url = f"{VCC}/{split}/adata_{stem}.h5ad?generation={generation}"
    csv_url = f"{VCC}/{split}/pert_counts_{stem}.csv?generation={csv_generation}"
    csv_data = pd.read_csv(io.BytesIO(bounded_download(csv_url, csv_size)))
    with MetadataRanges(url, size, 20_000_000) as reader:
        with h5py.File(reader, "r") as source:
            obs = source["obs"]
            available = list(obs.keys())
            run_fields = list(source["uns"].keys()) if "uns" in source else []
            pieces = {}
            for name in ("target_gene", "batch", "guide_id"):
                category = obs[name]
                pieces[name] = pd.Categorical.from_codes(category["codes"][:].astype(int),
                                                          category["categories"].asstr()[:])
            frame = pd.DataFrame(pieces)
        transfer = reader.transferred
    frame["flex_group"] = frame["batch"].astype("string").str.extract(r"^(Flex_\d+)_\d+$")[0]
    if frame[["batch", "target_gene", "flex_group"]].isna().any().any():
        raise ValueError(f"Incomplete Flex or perturbation metadata: {split}")
    control = frame[frame["target_gene"].eq("non-targeting")]
    treated = frame[~frame["target_gene"].eq("non-targeting")]
    technical = {}
    for col in ("batch", "flex_group"):
        group_size = treated.groupby(["target_gene", col], observed=True).size()
        ctl_size = control.groupby(col, observed=True).size()
        technical[col] = {
            "labels": frame[col].nunique(),
            "non_targeting_per_label": [int(ctl_size.min()), int(ctl_size.max())],
            "distribution_positive_cells": hist(group_size.groupby(level=0, observed=True).size()),
            "coverage_with_both_treated_and_ntc_cells": {},
        }
        for minimum in (10, 20, 50):
            passing = (group_size >= minimum) & (
                group_size.index.get_level_values(1).map(ctl_size).fillna(0) >= minimum
            )
            per_pert = passing.groupby(level=0, observed=True).sum()
            technical[col]["coverage_with_both_treated_and_ntc_cells"][minimum] = hist(per_pert)
    return {
        "split": split, "obs_fields": available, "uns_keys": run_fields,
        "public_pert_counts_columns": csv_data.columns.tolist(),
        "public_pert_counts_rows": len(csv_data),
        "h5ad_obs_range_bytes": transfer,
        "cells": len(frame), "nontargeting_cells": len(control),
        "perturbations": treated["target_gene"].nunique(),
        "technical_label_coverage": technical,
        "genes_with_multiple_guide_labels": int(
            (treated.groupby("target_gene", observed=True)["guide_id"].nunique() > 1).sum()
        ),
        "source": url,
    }, set(treated["target_gene"].unique())


def vcc():
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(vcc_one, VCC_OBJECTS))
    sizes = [len(genes) for _, genes in results]
    union = set.union(*(genes for _, genes in results))
    return {"splits": [info for info, _ in results], "unique_perturbations_total": len(union),
            "split_labels_are_disjoint": len(union) == sum(sizes),
            "perturbations_with_verified_independent_acquisition_replicates": 0}


def jump(cache):
    objects = {}
    checksums = {}
    for filename, size in JUMP_FILES.items():
        path = cache / filename
        data = path.read_bytes() if path.exists() else bounded_download(f"{JUMP}/{filename}", size)
        if len(data) != size:
            raise ValueError(f"Wrong byte count for {filename}")
        checksums[filename] = sha256(data).hexdigest()
        if not path.exists():
            path.write_bytes(data)
        objects[filename] = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False,
                                        compression="gzip" if filename.endswith(".gz") else None)
    plate, well, control = (objects[name] for name in JUMP_FILES)
    key = ["Metadata_Source", "Metadata_Plate"]
    compound = "Metadata_JCP2022"
    plate_ids = plate[plate["Metadata_PlateType"].eq("COMPOUND")]
    rows = well.merge(plate_ids, on=key, validate="many_to_one", how="inner")
    dmso = set(control.loc[control["Metadata_Name"].str.upper().eq("DMSO"), compound])
    if not dmso:
        raise ValueError("Missing DMSO annotation")
    dmso_plates = rows.loc[rows[compound].isin(dmso), key].drop_duplicates()
    treatment = (rows.merge(dmso_plates, on=key, validate="many_to_one", how="inner")
                 .loc[lambda x: ~x[compound].isin(control[compound]) & x[compound].ne("")].copy())
    treatment["physical_plate"] = treatment["Metadata_Source"] + "/" + treatment["Metadata_Plate"]
    treatment["physical_batch"] = treatment["Metadata_Source"] + "/" + treatment["Metadata_Batch"]
    coverage = {}
    for label, data in (
        ("all_sources", treatment),
        ("nominal_10uM", treatment[treatment["Metadata_Source"].ne("source_7")]),
        ("nominal_0p625uM", treatment[treatment["Metadata_Source"].eq("source_7")]),
    ):
        num = data.groupby(compound)[["physical_plate", "physical_batch", "Metadata_Source"]].nunique()
        by_source = data.groupby(compound)["Metadata_Source"].agg(set)
        coverage[label] = {
            "compounds": len(num), "wells": len(data),
            "plates": data["physical_plate"].nunique(),
            "batches": data["physical_batch"].nunique(),
            "coverage_per_held_source": {
                s: {
                    "conditions_with_4_other_sources": int(sum(s in t and len(t) >= 5 for t in by_source)),
                    "conditions_with_5_training_sources_disjoint_from_source": int(
                        sum(s not in t and len(t) >= 5 for t in by_source)
                    ),
                }
                for s in sorted(data["Metadata_Source"].unique())
            },
            "repeat_hist": {c: hist(num[c]) for c in num},
        }
    return {
        "source_commit": JUMP_COMMIT, "source_sha256": checksums,
        "plate_columns": plate.columns.tolist(), "well_columns": well.columns.tolist(),
        "standard_compound_plates_in_index": len(plate_ids),
        "standard_compound_plates_with_dmso": len(dmso_plates),
        "nominal_dose_reference": "https://broadinstitute.github.io/jump_hub/explanations/quirks_details.html",
        "coverage": coverage,
    }


def tahoe_schema():
    import pyarrow.parquet as pq

    with MetadataRanges(*TAHOE_OBS, 16_000_000) as reader:
        dataset = pq.ParquetFile(reader)
        try:
            stats = Counter()
            for i in range(dataset.num_row_groups):
                group = dataset.metadata.row_group(i)
                for j in range(group.num_columns):
                    column = group.column(j)
                    stats[column.path_in_schema] += column.total_compressed_size
            return dataset.schema_arrow.names, dataset.num_row_groups, dataset.metadata.num_rows, stats
        finally:
            dataset.close()


def tahoe(cache):
    import pyarrow.parquet as pq

    sample = pq.read_table(io.BytesIO(bounded_download(TAHOE_SAMPLE, 65636))).to_pandas()
    metadata, groups, num_cells, byte_sizes = tahoe_schema()
    columns = ["sample", "cell_line", "pass_filter"]
    if not set(columns) <= set(metadata):
        raise ValueError(f"Missing observation metadata: {metadata}")
    def rows_in_shard(indices):
        totals = Counter()
        with MetadataRanges(*TAHOE_OBS, 160_000_000) as reader:
            parquet = pq.ParquetFile(reader)
            try:
                for i in indices:
                    table = parquet.read_row_group(i, columns=columns, use_threads=False)
                    for name in columns:
                        if table[name].null_count:
                            raise ValueError(f"Null Tahoe metadata: row group {i} {name}")
                    grouped = table.group_by(columns, use_threads=False).aggregate([("sample", "count")])
                    totals.update({
                        (row["sample"], row["cell_line"], row["pass_filter"]): row["sample_count"]
                        for row in grouped.to_pylist()
                    })
            finally:
                parquet.close()
            return totals, reader.transferred
    cache_path = cache / "tahoe_projected_cell_counts.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if saved["source"] != list(TAHOE_OBS):
            raise ValueError("Tahoe metadata cache does not match the pinned source")
        counts = Counter({tuple(row[:3]): row[3] for row in saved["counts"]})
        transferred = saved["bytes"]
    else:
        counts, transferred = Counter(), 0
        num_workers = min(groups, 8)
        with ThreadPoolExecutor(num_workers) as pool:
            for part, moved in pool.map(rows_in_shard, (range(i, groups, num_workers)
                                                        for i in range(num_workers))):
                counts.update(part)
                transferred += moved
        temp = cache_path.with_suffix(".part")
        temp.write_text(json.dumps({"counts": [list(k) + [v] for k, v in counts.items()],
                                    "bytes": transferred, "source": TAHOE_OBS}), encoding="utf-8")
        temp.replace(cache_path)
    if sum(counts.values()) != num_cells:
        raise ValueError("Parquet projection does not cover every observation")
    from itertools import product

    cells = pd.DataFrame([(*key, n) for key, n in counts.items()], columns=[*columns, "cells"])
    if "sample" not in sample or "plate" not in sample:
        raise ValueError(f"Missing sample table join keys: {sample.columns.tolist()}")
    design = sample.copy()
    if not {"drug", "drugname_drugconc"} <= set(design):
        raise ValueError(f"Missing drug-dose key: {sample.columns.tolist()}")
    design["plate_number"] = pd.to_numeric(design["plate"].astype(str).str.extract(r"(\d+)$")[0])
    design["is_control"] = design["drug"].astype(str).str.strip().str.match(r"(?i)^DMSO(?:_|$)")
    if not design["is_control"].any():
        raise ValueError("No documented DMSO sample")
    design["condition"] = "vehicle"
    design.loc[~design["is_control"], "condition"] = design.loc[
        ~design["is_control"], "drugname_drugconc"
    ].map(tahoe_drug_dose)
    merged = cells.merge(design[["sample", "plate_number", "condition", "is_control"]], on="sample",
                         how="left", validate="many_to_one")
    if merged["plate_number"].isna().any() or merged["condition"].isna().any():
        raise ValueError("Observation sample key missing from design table")
    is_control = merged["is_control"]
    plate_fields = ["cell_line", "plate_number"]
    treatment_keys = ["cell_line", "condition"]
    test_drugs = set(
        design.loc[design["plate_number"].eq(14) & ~design["is_control"], "condition"]
        .map(lambda key: json.loads(key)[0])
    )
    cross_line = ~merged["cell_line"].isin(TAHOE_CROSS_LINE_EXCLUSIONS)
    results = {}
    qc_views = {"all": np.ones(len(merged), dtype=bool)}
    for label in merged["pass_filter"].unique():
        if "full" in str(label).lower():
            qc_views[str(label)] = merged["pass_filter"].eq(label)
            qc_views[f"{label}_paper47"] = merged["pass_filter"].eq(label) & cross_line
    for (label, mask), minimum in product(qc_views.items(), (1, 20, 50, 100)):
        negative = merged.loc[mask & is_control].groupby(plate_fields)["cells"].sum()
        treated = merged.loc[mask & ~is_control].groupby(
            [*treatment_keys, "plate_number"], as_index=False
        )["cells"].sum()
        qualified = treated[(treated["cells"] >= minimum) & (
            qualified_controls(treated, negative, plate_fields) >= minimum
        )]
        replicate = qualified.groupby(treatment_keys)["plate_number"].agg(set)
        p6p14 = replicate[replicate.map(lambda p: {6, 14}.issubset(p))]
        ordinary = replicate[replicate.index.get_level_values(1) != TAHOE_ANCHOR]
        p6p14_ordinary = p6p14[p6p14.index.get_level_values(1) != TAHOE_ANCHOR]
        train = ordinary[~ordinary.index.get_level_values(1).map(
            lambda key: json.loads(key)[0] in test_drugs
        )]
        train = train[train.map(lambda p: len(p - {14}) >= 2)]
        results[f"{label}_min_cells_{minimum}"] = {
            "conditions": len(replicate),
            "cell_lines": qualified["cell_line"].nunique(),
            "drug_dose": qualified["condition"].nunique(),
            "plate_distribution": hist(replicate.map(len)),
            "shared_plate_6_14": len(p6p14),
            "shared_plate_6_14_by_line": p6p14.groupby(level=0).size().to_dict(),
            "ordinary_plate_distribution": hist(ordinary.map(len)),
            "ordinary_conditions": len(ordinary),
            "ordinary_shared_plate_6_14": len(p6p14_ordinary),
            "ordinary_shared_plate_6_14_drug_dose": p6p14_ordinary.index.get_level_values(1).nunique(),
            "ordinary_shared_plate_6_14_compounds": len({
                json.loads(k)[0] for k in p6p14_ordinary.index.get_level_values(1)
            }),
            "conditions_ge2_excluding_14": int(replicate.map(lambda p: len(p - {14}) >= 2).sum()),
            "non_test_drug_two_plus_non_14_plates_conditions": len(train),
            "non_test_drug_two_plus_non_14_plates_drug_dose": train.index.get_level_values(1).nunique(),
            "non_test_drug_two_plus_non_14_plates_drugs": len({
                json.loads(k)[0] for k in train.index.get_level_values(1)
            }),
        }
    doses = design[~design["is_control"]].groupby("condition")["plate_number"].agg(set)
    return {
        "sources": [TAHOE_SAMPLE, TAHOE_OBS[0]], "sampling_rows": len(sample),
        "design_drug_dose_distribution": hist(doses.map(len)),
        "design_drug_dose_shared_6_14": int(doses.map(lambda p: {6, 14}.issubset(p)).sum()),
        "drug_doses_present_on_3_or_more_plates": {key: sorted(plates) for key, plates in doses.items()
                                                  if len(plates) >= 3},
        "repeated_anchor": TAHOE_ANCHOR,
        "cross_line_exclusions": sorted(TAHOE_CROSS_LINE_EXCLUSIONS),
        "plate_14_drugs_used_for_fit_exclusion": len(test_drugs),
        "cell_metadata_rows": num_cells, "projected_fields": columns,
        "fields_compressed_bytes": {c: byte_sizes[c] for c in columns},
        "range_bytes": transferred,
        "observations_per_pass_filter": cells.groupby("pass_filter")["cells"].sum().to_dict(),
        "coverage": results,
    }


def tahoe_drug_dose(value):
    from decimal import Decimal

    result = []
    for name, dose, unit in literal_eval(value):
        key = str(unit).strip().lower().replace("μ", "u").replace("µ", "u")
        multiplier = {"nm": Decimal("0.001"), "um": Decimal(1), "mm": Decimal(1000)}
        micromolar = Decimal(str(dose)) * multiplier[key]
        result.append((str(name).strip().casefold(), format(micromolar.normalize(), "f")))
    if len(result) != 1:
        raise ValueError(f"Expected a single compound and dose, got {value!r}")
    return json.dumps(result[0], ensure_ascii=False)


def qualified_controls(treated, negative, fields):
    lookup = pd.MultiIndex.from_frame(treated[fields])
    return negative.reindex(lookup, fill_value=0).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("jump", "vcc", "tahoe", "tahoe-schema"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "tahoe-schema":
        data = tahoe_schema()
    elif args.dataset == "vcc":
        data = vcc()
    elif args.dataset == "jump":
        data = jump(args.out)
    else:
        data = tahoe(args.out)
    path = args.out / f"{args.dataset}.json"
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    main()
