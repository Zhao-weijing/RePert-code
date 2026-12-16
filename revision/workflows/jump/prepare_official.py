"""Materialize only the locked well profiles from the verified official ALL release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import requests

from lock_cohort import J, P, S, W, sha, write_json


ALL_VERSION = "/ALL/v1.0b/"
CHUNK = 32 * (1 << 20)


def part(path, record, start):
    total = record["bytes"]
    end = min(total - 1, start + CHUNK - 1)
    if path.is_file() and path.stat().st_size == end - start + 1:
        return path
    scratch = path.with_suffix(".download")
    headers = {"Range": f"bytes={start}-{end}", "If-Match": record["etag"], "Accept-Encoding": "identity"}
    for attempt in range(6):
        try:
            with requests.get(record["url"], headers=headers, timeout=(9, 35), stream=True) as r:
                if (r.status_code != 206 or r.headers.get("ETag") != record["etag"]
                        or r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"):
                    raise IOError(f"Official release range or ETag mismatch: {start}")
                with scratch.open("wb") as stream:
                    for block in r.iter_content(256 * 1024):
                        stream.write(block)
                        if stream.tell() > end - start + 1:
                            raise IOError(f"Long release range at {start}")
            if scratch.stat().st_size != end - start + 1:
                raise IOError(f"Short release range at {start}")
            scratch.replace(path)
            print(f"Range {start}-{end} verified", flush=True)
            return path
        except (requests.RequestException, OSError) as e:
            if attempt == 5:
                raise
            print(f"Retry release byte range {start}: {type(e).__name__}", flush=True)
            time.sleep(1 + attempt)


def assemble_release(directory, entry, workers):
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "ALL_v1.0b_harmony.parquet"
    if not file.is_file():
        start = list(range(0, entry["bytes"], CHUNK))
        with ThreadPoolExecutor(workers) as pool:
            values = list(pool.map(lambda n: part(directory / f"range_{n:010d}.bin", entry, n), start))
        temp = file.with_suffix(".assembling")
        with temp.open("wb") as out:
            for value in values:
                with value.open("rb") as stream:
                    shutil.copyfileobj(stream, out, length=4 << 20)
        temp.replace(file)
    if file.stat().st_size != entry["bytes"]:
        raise ValueError("The pinned official object has a different byte length")
    checksums = []
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            checksums.append(hashlib.md5(chunk).digest())
    multipart = hashlib.md5(b"".join(checksums)).hexdigest() + f"-{len(checksums)}"
    if multipart != entry["etag"].strip('"'):
        raise ValueError("Assembled object does not match the pinned 8 MiB multipart ETag")
    return file


def prepare(file, entry, manifest, output):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    lock = json.loads(manifest.read_text(encoding="utf-8"))
    requested = {p["plate"]: set() for r in lock["roles"].values() for c in r for p in (*c["support"], c["reference"])}
    for rows in lock["roles"].values():
        for c in rows:
            for r in (*c["support"], c["reference"]):
                requested[r["plate"]].update(r["wells"])
    for p, wanted in requested.items():
        wanted.update(lock["files"][p]["dmso"])
    by_barcode = {lock["files"][p]["barcode"]: p for p in requested}
    reader = pq.ParquetFile(file)
    keys = [S, P, W, J]
    features = [c for c in reader.schema_arrow.names if c not in keys]
    if features != [f"X_{i}" for i in range(1, 615)] or any(
            not pa.types.is_floating(reader.schema_arrow.field(c).type) for c in features):
        raise ValueError("Expected all 614 official Harmony coordinates")
    observed = {}
    for batch in reader.iter_batches(batch_size=8192, columns=keys + features):
        mask = pc.and_(pc.equal(batch.column(0), lock["source"]),
                       pc.is_in(batch.column(1), value_set=pa.array(list(by_barcode))))
        block = batch.filter(mask)
        if not len(block):
            continue
        relevant = [i for i, (barcode, well) in enumerate(zip(block[P].to_pylist(), block[W].to_pylist()))
                    if str(well).upper() in requested[by_barcode[barcode]]]
        block = block.take(pa.array(relevant, type=pa.int32()))
        x = np.column_stack([block[name].to_numpy(zero_copy_only=False) for name in features]).astype(np.float32)
        for barcode, well, compound, v in zip(block[P].to_pylist(), block[W].to_pylist(), block[J].to_pylist(), x):
            k = by_barcode[barcode], str(well).upper()
            if k in observed or not np.isfinite(v).all():
                raise ValueError(f"Duplicate or invalid official well: {k}")
            observed[k] = compound, v
    centers = {}
    for p in requested:
        negative = [observed[p, w][1] for w in lock["files"][p]["dmso"] if (p, w) in observed]
        if len(negative) < 16:
            raise ValueError(f"Insufficient official DMSO for the locked plate: {p}")
        centers[p] = np.median(negative, axis=0)

    output.mkdir(parents=True, exist_ok=True)
    for role, cases in lock["roles"].items():
        vectors = []
        for case in cases:
            per_plate = []
            for rep in (*case["support"], case["reference"]):
                plate = rep["plate"]
                samples = [observed[plate, w] for w in rep["wells"]]
                if any(compound != case["compound"] for compound, _ in samples):
                    raise ValueError(f"Treatment mismatch at {role} {case['compound']} {plate}")
                per_plate.append(np.median(np.stack([v for _, v in samples]), axis=0) - centers[plate])
            vectors.append(per_plate)
        matrix = np.asarray(vectors, dtype=np.float32)
        np.savez(output / f"official_{role}.npz",
                 features=np.asarray(features), structure=np.asarray([c["structure"] for c in cases]),
                 compound=np.asarray([c["compound"] for c in cases]), support=matrix[:, :4], reference=matrix[:, 4],
                 support_plates=np.asarray([[x["plate"] for x in c["support"]] for c in cases]),
                 reference_plate=np.asarray([c["reference"]["plate"] for c in cases]))
    write_json(output / "OFFICIAL_TRANSPORT.json", {
        "cohort_sha256": sha(manifest), "dataset_etag": entry["etag"], "dataset_sha256": sha(file),
        "feature_count": len(features), "global_harmony_includes_test_references": True,
        "matched_requested_wells": len(observed), "requested_wells": sum(map(len, requested.values())),
        "transform": "official Harmony coordinates minus that plate's observed DMSO median",
        "files": {role: sha(output / f"official_{role}.npz") for role in lock["roles"]},
    })
    print("Official 614-dimensional locked route ready", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("transport", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    entry, = [x for x in json.loads(a.audit.read_text())["objects"] if ALL_VERSION in x["key"]]
    file = assemble_release(a.transport, entry, a.workers)
    prepare(file, entry, a.manifest, a.output)


if __name__ == "__main__":
    main()
