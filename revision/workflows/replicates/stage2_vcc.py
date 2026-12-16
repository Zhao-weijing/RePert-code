"""Extract a cell-count-matched VCC Flex benchmark using bounded CSR byte ranges."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.parse import quote, urlsplit

import h5py
import numpy as np
import requests
from urllib3.exceptions import HTTPError

from external_audit import MetadataRanges, VCC, VCC_OBJECTS, fetch_range, session
from stage1_design import order_key
from stage2_run import ROLES, add_donors, case, freeze_plan, rep, rep_ids, verify_plan, write_profiles


WINDOW_CELLS = {"train": 6144, "valid": 3072, "test": 5120}
CELLS_PER_PROFILE = 20
MAX_EXPRESSION_BYTES = 2_900_000_000
MAX_SPAN = 8 << 20
NTC = "non-targeting"
GROUPS = {"train": (1, 2), "valid": (1, 2), "test": (1, 2, 3)}


def fetch_pinned(client, url, size, start, length):
    parsed = urlsplit(url)
    bucket, key = parsed.path.split("/", 2)[1:]
    api = f"/download/storage/v1/b/{bucket}/o/{quote(key, safe='')}?alt=media&{parsed.query}&r3_range={start}"
    endpoints = (url, f"https://storage.googleapis.com{api}",
                 f"https://{bucket}.storage.googleapis.com/{key}?{parsed.query}",
                 f"https://www.googleapis.com{api}")
    timeout = (8, 22) if length >= 1 << 20 else (6, 12)
    for attempt, endpoint in enumerate(endpoints):
        try:
            return fetch_range(client, endpoint, size, start, length, timeout=timeout)
        except (requests.RequestException, HTTPError, OSError):
            if attempt == len(endpoints) - 1:
                raise
            time.sleep(.5 * (attempt + 1))


class HeaderBlocks(MetadataRanges):
    def __init__(self, url, size, byte_limit):
        super().__init__(url, size, byte_limit)
        self.blocks = {}
        self.prefetched = None
        self.chunk_width = None
        self.chunk_position = None

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded VCC HDF5 header read")
        if size == self.chunk_width:
            if self.chunk_position is not None:
                raise ValueError("Ambiguous HDF5 chunk offset lookup")
            self.chunk_position = self.position
            self.position += size
            return bytes(size)
        stop = max(self.position, min(self.position + size, self.size))
        if self.prefetched is not None:
            origin, payload = self.prefetched
            if origin <= self.position and stop <= origin + len(payload):
                data = bytes(memoryview(payload)[self.position - origin:stop - origin])
                self.position = stop
                return data
        data = []
        width = 128 << 10
        while self.position < stop:
            block = self.position // width * width
            if block not in self.blocks:
                length = min(width, self.size - block)
                if self.transferred + length > self.byte_limit:
                    raise ValueError("VCC HDF5 header request limit exceeded")
                self.blocks[block] = fetch_pinned(self.client, self.url, self.size, block, length)
                self.transferred += length
            end = min(stop, block + width)
            data.append(self.blocks[block][self.position - block:end - block])
            self.position = end
        return b"".join(data)


def strings(group):
    codes = group["codes"][:].astype(int)
    if codes.min() < 0:
        raise ValueError("Missing VCC category")
    return group["categories"].asstr()[:][codes]


def choose_windows(labels, captures, length, groups):
    categories, target_codes = np.unique(labels, return_inverse=True)
    ntc = int(np.flatnonzero(categories == NTC)[0])
    candidates = {}
    for group in groups:
        locations = np.flatnonzero(captures == group)
        if not len(locations) or (locations[-1] - locations[0] + 1 != len(locations)):
            raise ValueError("Expected a contiguous Flex group in the published matrix")
        start, stop = int(locations[0]), int(locations[-1] + 1)
        windows = []
        for left in range(start, stop - length + 1, 512):
            ordering = np.bincount(target_codes[left:left + length], minlength=len(categories))
            if ordering[ntc] >= CELLS_PER_PROFILE:
                enough = set(categories[np.flatnonzero(ordering >= CELLS_PER_PROFILE)]) - {NTC}
                split = set(categories[np.flatnonzero(ordering >= 2 * CELLS_PER_PROFILE)]) - {NTC}
                windows.append((left, enough, split))
        if not windows:
            raise ValueError("No window with sufficient controls")
        candidates[group] = windows
    choices = {}
    for group in groups:
        choices[group] = max(candidates[group], key=lambda x: (len(x[1]), -x[0]))
    # Optimize eligibility based on cell labels before any expression bytes are accessed.
    for _ in range(2):
        for group in groups:
            common = set.intersection(*(choices[x][1] for x in groups if x != group))
            choices[group] = max(candidates[group], key=lambda x: (len(common & x[1]),
                                                                    len(common & x[2]), -x[0]))
    common = set.intersection(*(choice[1] for choice in choices.values()))
    within = choices[1][2] & common
    return {g: int(x[0]) for g, x in choices.items()}, sorted(common), sorted(within)


def chunk_offset(reader, dataset, coordinate):
    step = int(dataset.chunks[0])
    reader.chunk_width = step * dataset.dtype.itemsize
    try:
        # A regular HDF5 read uses a keyed lookup. Report its file address
        # while substituting zeros for the uncompressed count bytes.
        stand_in = dataset[coordinate:coordinate + step]
        position = reader.chunk_position
        if position is None or len(stand_in) != step or stand_in.any():
            raise ValueError("No address found for the requested HDF5 chunk")
        return position
    finally:
        reader.chunk_width = None
        reader.chunk_position = None


def interval(reader, dataset, first, stop):
    if dataset.id.get_create_plist().get_nfilters() or dataset.chunks is None or len(dataset.shape) != 1:
        raise ValueError("Unexpected VCC CSR array storage")
    step = int(dataset.chunks[0])
    width = dataset.dtype.itemsize
    low = first // step * step
    high = (stop - 1) // step * step
    first_byte = chunk_offset(reader, dataset, low)
    last_byte = chunk_offset(reader, dataset, high) + step * width
    target = (high - low + step) * width
    if not target <= last_byte - first_byte <= target + 2_000_000:
        raise ValueError("VCC CSR rows are not physically contiguous within the projected window")
    return {"first": first, "end": stop, "offset": first_byte, "limit": last_byte}


def role_plan(obj, panel):
    label, stem, size, generation, *_ = obj
    role = "valid" if label == "validation" else label
    url = f"{VCC}/{label}/adata_{stem}.h5ad?generation={generation}"
    with HeaderBlocks(url, size, 65_000_000) as h, h5py.File(h, "r", rdcc_nbytes=0) as source:
        obs = source["obs"]
        labels = strings(obs["target_gene"])
        captures = np.array([int(s.split("_")[1]) for s in strings(obs["batch"])], dtype=np.int8)
        starts, common, within = choose_windows(labels, captures, WINDOW_CELLS[role], GROUPS[role])
        print("VCC metadata windows", role, starts, "eligible", len(common), flush=True)
        genes = source["var"]["_index"].asstr()[:]
        expected = {g: i for i, g in enumerate(genes)}
        if len(expected) != len(genes) or any(g not in expected for g in panel):
            raise ValueError("The published VCC panel is not unambiguous")
        x = source["X"]
        if x.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected CSR counts")
        projected = {}
        for group, first in starts.items():
            length = WINDOW_CELLS[role]
            current = labels[first:first + length]
            ptr = x["indptr"][first:first + length + 1].astype(np.int64)
            selected = {}
            labels_to_use = [NTC, *common]
            for identity in labels_to_use:
                order = sorted(np.flatnonzero(current == identity).tolist(),
                               key=lambda i: order_key("vcc-cell", role, group, identity, first + i))
                selected[identity] = order[:CELLS_PER_PROFILE]
                if role == "test" and group == 1 and identity in within:
                    selected[f"{identity}|half2"] = order[CELLS_PER_PROFILE:2 * CELLS_PER_PROFILE]
            if any(len(v) != CELLS_PER_PROFILE for v in selected.values()):
                raise ValueError("Selected windows cannot supply the fixed cell count")
            projected[str(group)] = {
                "first_row": first, "rows": length, "ptr": ptr.tolist(),
                "data": interval(h, x["data"], int(ptr[0]), int(ptr[-1])),
                "indices": interval(h, x["indices"], int(ptr[0]), int(ptr[-1])),
                "groups": selected,
            }
            print("VCC expression extent", role, group, flush=True)
        print("VCC CSR chunk index ready", role, h.transferred, flush=True)
        return role, {"url": url, "size": size, "features": len(genes),
                      "panel_columns": [expected[g] for g in panel],
                      "eligible": common, "matched_within_group": within if role == "test" else [],
                      "windows": projected, "metadata_bytes": h.transferred}


def cell_cpm(counts, indices, lookup, features):
    genes = lookup[indices]
    keep = genes >= 0
    total = counts.sum(dtype=np.float64)
    if total <= 0:
        raise ValueError("A selected VCC cell has zero library size")
    return np.bincount(genes[keep], weights=counts[keep], minlength=features) * (10000 / total)


def extract_windows(role, selected):
    url, length = selected["url"], selected["size"]
    lookup = np.full(selected["features"], -1, dtype=np.int32)
    lookup[selected["panel_columns"]] = np.arange(len(selected["panel_columns"]))
    local = threading.local()

    def fetch(span):
        a, b = span
        if not hasattr(local, "client"):
            local.client = session()
        return fetch_pinned(local.client, url, length, a, b - a)

    def materialize(dataset, recipe):
        begin, end = recipe["offset"], recipe["limit"]
        blocks = [(a, min(a + MAX_SPAN, end)) for a in range(begin, end, MAX_SPAN)]
        window = bytearray(end - begin)
        for (a, b), payload in zip(blocks, pool.map(fetch, blocks)):
            window[a - begin:b - begin] = payload
        print("VCC range read", role, dataset.name, end - begin, flush=True)
        h.prefetched = (begin, window)
        try:
            return dataset[recipe["first"]:recipe["end"]]
        finally:
            h.prefetched = None

    out = {}
    with (ThreadPoolExecutor(14) as pool, HeaderBlocks(url, length, 65_000_000) as h,
          h5py.File(h, "r") as source):
        matrix = source["X"]
        for group, window in selected["windows"].items():
            measured = materialize(matrix["data"], window["data"])
            indices = materialize(matrix["indices"], window["indices"])
            ptr = np.asarray(window["ptr"], dtype=np.int64)
            ptr -= ptr[0]
            if not np.isfinite(measured).all() or measured.min() < 0:
                raise ValueError("Invalid VCC count matrix")
            selected_rows = sorted({p for rows in window["groups"].values() for p in rows})
            values = {}
            for row in selected_rows:
                a, b = ptr[row:row + 2]
                values[row] = cell_cpm(measured[a:b], indices[a:b], lookup, len(selected["panel_columns"]))
            bg = np.log1p(np.mean([values[r] for r in window["groups"][NTC]], axis=0))
            for gene, rows in window["groups"].items():
                if gene == NTC:
                    continue
                target = gene.removesuffix("|half2")
                unit = f"Flex_{group}" + ("_half2" if gene.endswith("|half2") else "")
                out[f"{target}|{unit}"] = np.log1p(np.mean([values[r] for r in rows], axis=0)) - bg
            print("VCC raw window", role, group, window["rows"], len(selected_rows),
                  "profile vectors so far", len(out), flush=True)
            del measured, indices
    return out


def benchmark_plan(meta, kind):
    roles = {}
    for role in ROLES:
        tests = role == "test"
        selected = meta[role]
        genes = selected["eligible"]
        if tests and kind != "vcc-flex":
            genes = selected["matched_within_group"]
        refs = "Flex_3" if tests else "Flex_2"
        second = "Flex_1_half2" if kind == "vcc-within-flex" else "Flex_2"
        supports = ["Flex_1", second] if tests else ["Flex_1"]
        roles[role] = [case(gene, gene, "H1", "CRISPRi", [rep(f"{gene}|{u}", u) for u in supports],
                            rep(f"{gene}|{refs}", refs)) for gene in genes]
    roles["test"] = add_donors(roles["test"], minimum=5)
    return {"name": kind, "held_unit": "Flex_3", "roles": roles, "fit_budgets": [1],
            "budgets": [1, 2], "scope": "Flex technical units with exactly 20 treated and 20 NTC cells per profile"}


def packed_projection(out, role, spec, panel):
    packed = out / f"vcc_projected_{role}.npz"
    if packed.exists():
        with np.load(packed, allow_pickle=False) as saved:
            if saved["features"].tolist() != panel:
                raise ValueError(f"Projection panel differs for {role}")
            return dict(zip(saved["ids"].tolist(), saved["profiles"]))
    values = extract_windows(role, spec)
    write_profiles(out, role, values, panel)
    (out / f"{role}.npz").replace(packed)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("genes", type=Path)
    p.add_argument("out", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--plan-only", action="store_true")
    action.add_argument("--role", choices=ROLES, help="Cache HDF5 metadata for a single split")
    action.add_argument("--extract-role", choices=ROLES, help="Project one split from the frozen acquisition manifest")
    args = p.parse_args()
    panel = args.genes.read_text(encoding="utf-8").splitlines()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "vcc_projection.json"
    by_role = {"train": VCC_OBJECTS[0], "valid": VCC_OBJECTS[1], "test": VCC_OBJECTS[2]}
    if args.role:
        role, info = role_plan(by_role[args.role], panel)
        path = args.out / f"index_{role}.json"
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps({"genes": panel, "info": info}, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)
        return
    if manifest.exists():
        packet = json.loads(manifest.read_text(encoding="utf-8"))
        if panel != packet["genes"]:
            raise ValueError("Panel differs from frozen VCC acquisition manifest")
        spec = packet["roles"]
    else:
        # Avoid HDF5's process-wide library lock across simultaneous network file callbacks.
        spec = {}
        for role in ROLES:
            path = args.out / f"index_{role}.json"
            if path.is_file():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["genes"] != panel:
                    raise ValueError("VCC role index differs from current panel")
                spec[role] = cached["info"]
            else:
                _, spec[role] = role_plan(by_role[role], panel)
        manifest.write_text(json.dumps({"genes": panel, "roles": spec}, sort_keys=True) + "\n",
                            encoding="utf-8")
    amount = sum(w[k]["limit"] - w[k]["offset"] for m in spec.values() for w in m["windows"].values()
                 for k in ("data", "indices"))
    if amount > MAX_EXPRESSION_BYTES:
        raise ValueError(f"Required VCC projection exceeds byte bound: {amount:,}")
    print("VCC direct count projection size", amount, "treated+NTC per profile", CELLS_PER_PROFILE,
          "eligible", {r: len(m["eligible"]) for r, m in spec.items()},
          "same-group matched", len(spec["test"]["matched_within_group"]), flush=True)
    kinds = ("vcc-flex", "vcc-between-flex-matched", "vcc-within-flex")
    plans = {kind: benchmark_plan(spec, kind) for kind in kinds}
    for kind, plan in plans.items():
        verify_plan(plan)
        freeze_plan(args.out / kind, plan)
    if args.plan_only:
        return
    if args.extract_role:
        if not all((args.out / kind / "cohort.json").is_file() for kind in kinds):
            raise ValueError("The VCC test cohort must be frozen before acquisition")
        packed_projection(args.out, args.extract_role, spec[args.extract_role], panel)
        return
    for role in ROLES:
        values = packed_projection(args.out, role, spec[role], panel)
        for name, plan in plans.items():
            required = rep_ids(plan, role)
            write_profiles(args.out / name, role, {k: values[k] for k in sorted(required)}, panel)
    for name, plan in plans.items():
        info = {"projected_expression_bytes_all_arms": amount, "features": len(panel),
                "counts": {r: len(plan["roles"][r]) for r in ROLES}, "cells_per_profile": CELLS_PER_PROFILE}
        (args.out / name / "PACK_COMPLETE.json").write_text(json.dumps(info, indent=2) + "\n",
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
