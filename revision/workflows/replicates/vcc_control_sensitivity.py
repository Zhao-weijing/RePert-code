"""Give the second within-Flex support its own 20 non-targeting controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import threading

import h5py
import numpy as np

from external_audit import session
from stage1_design import order_key
from stage2_run import freeze_plan, verify_plan, write_profiles
from stage2_vcc import CELLS_PER_PROFILE, HeaderBlocks, NTC, cell_cpm, chunk_offset, fetch_pinned


def controls(info, window, rows):
    url, size = info["url"], info["size"]
    ptr = window["ptr"]
    local = threading.local()

    def fetch(item):
        if not hasattr(local, "client"):
            local.client = session()
        coordinate, offset, length = item
        return coordinate, fetch_pinned(local.client, url, size, offset, length)

    def read_cells(reader, dataset, pool):
        if dataset.id.get_create_plist().get_nfilters():
            raise ValueError("Expected uncompressed VCC counts")
        step = int(dataset.chunks[0])
        requested = [range(ptr[row] // step * step, ptr[row + 1], step) for row in rows]
        coordinates = sorted(set().union(*requested))
        width = step * dataset.dtype.itemsize
        if len(coordinates) * width > 30_000_000:
            raise ValueError("Control sensitivity range bound exceeded")
        trips = [(c, chunk_offset(reader, dataset, c), width) for c in coordinates]
        chunks = {c: np.frombuffer(payload, dtype=dataset.dtype) for c, payload in pool.map(fetch, trips)}
        values = [
            np.concatenate([chunks[c][max(ptr[row] - c, 0):min(ptr[row + 1] - c, step)] for c in use])
            for row, use in zip(rows, requested)
        ]
        return values, len(trips) * width

    with (ThreadPoolExecutor(12) as pool, HeaderBlocks(url, size, 12_000_000) as reader,
          h5py.File(reader, "r", rdcc_nbytes=0) as source):
        data, data_bytes = read_cells(reader, source["X"]["data"], pool)
        indices, index_bytes = read_cells(reader, source["X"]["indices"], pool)
    lookup = np.full(info["features"], -1, dtype=np.int32)
    columns = info["panel_columns"]
    lookup[columns] = np.arange(len(columns))
    values = np.stack([cell_cpm(counts, genes, lookup, len(columns))
                       for counts, genes in zip(data, indices)])
    return values, data_bytes + index_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    original = args.work / "vcc-within-flex"
    name = "vcc-within-flex-disjoint-ntc"
    out = args.work / name
    info = json.loads((args.work / "vcc_projection.json").read_text(encoding="utf-8"))["roles"]["test"]
    window = info["windows"]["1"]
    first, count = window["first_row"], CELLS_PER_PROFILE
    with HeaderBlocks(info["url"], info["size"], 8_000_000) as reader, h5py.File(reader, "r") as source:
        labels = source["obs"]["target_gene"]
        code = list(labels["categories"].asstr()[:]).index(NTC)
        rows = np.flatnonzero(labels["codes"][first:first + window["rows"]] == code).tolist()
    selected = sorted(rows, key=lambda row: order_key("vcc-cell", "test", 1, NTC, first + row))[:2 * count]
    if len(selected) != 2 * count or selected[:count] != window["groups"][NTC]:
        raise ValueError("Failed to reproduce the control row selection")
    plan = json.loads((original / "cohort.json").read_text(encoding="utf-8"))
    plan["name"] = name
    plan["scope"] = "Within Flex_1 with disjoint sets of 20 treated and 20 NTC cells"
    plan["second_support_ntc_rows"] = [first + row for row in selected[count:]]
    verify_plan(plan)
    freeze_plan(out, plan)
    ntc, num_bytes = controls(info, window, selected)
    correction = np.log1p(ntc[:count].mean(axis=0)) - np.log1p(ntc[count:].mean(axis=0))
    corrected = {r["support"][1]["id"] for r in plan["roles"]["test"]}
    with np.load(original / "test.npz", allow_pickle=False) as f:
        profiles = {rid: v + correction if rid in corrected else v
                    for rid, v in zip(f["ids"].tolist(), f["profiles"])}
        write_profiles(out, "test", profiles, f["features"].tolist())
    for role in ("train", "valid"):
        shutil.copyfile(original / f"{role}.npz", out / f"{role}.npz")
    receipt = {"additional_expression_bytes": num_bytes, "controls_per_support": count,
               "disjoint_ntc": True, "test_conditions": len(corrected)}
    (out / "PACK_COMPLETE.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    print(name, receipt)


if __name__ == "__main__":
    main()
