"""Fetch only the public per-plate objects in a locked metadata manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from urllib.parse import quote

import requests

from lock_cohort import sha, write_json


ENDPOINTS = (
    "https://cellpainting-gallery.s3.amazonaws.com",
    "https://cellpainting-gallery.s3.us-east-1.amazonaws.com",
    "https://s3.amazonaws.com/cellpainting-gallery",
)


def raw_path(raw, plate):
    return raw / (plate.replace("/", "__") + ".parquet")


def validate(file, size):
    if file.stat().st_size != size:
        raise ValueError(f"Unexpected public plate size: {file}")
    with file.open("rb") as stream:
        start = stream.read(4)
        stream.seek(-8, 2)
        footer = stream.read(8)
    if start != b"PAR1" or footer[-4:] != b"PAR1" or not 0 < int.from_bytes(footer[:4], "little") < size - 8:
        raise ValueError(f"Invalid parquet envelope: {file}")


def fetch(raw, old, plate, entry, chunk_bytes):
    wanted = int(entry["size"])
    path = raw_path(raw, plate)
    current = raw_path(old / "stage2/jump-0p625uM/well_objects", plate)
    if not current.is_file():
        current = raw_path(old / "stage2/jump-10uM/well_objects", plate)
    if current.is_file() and current.stat().st_size == wanted and not path.exists():
        validate(current, wanted)
        path.symlink_to(current.resolve())
    if not path.exists():
        partial = path.with_suffix(".download")
        failures = 0
        with requests.Session() as client:
            while (start := partial.stat().st_size if partial.exists() else 0) < wanted:
                endpoint = ENDPOINTS[failures % len(ENDPOINTS)]
                url = f"{endpoint}/{quote(entry['path'], safe='/')}"
                end = min(start + chunk_bytes, wanted) - 1
                headers = {"Range": f"bytes={start}-{end}", "If-Match": entry["etag"], "Accept-Encoding": "identity"}
                try:
                    with client.get(url, headers=headers, timeout=(8, 16), stream=True) as response:
                        response.raise_for_status()
                        if (response.status_code != 206 or response.headers.get("ETag") != entry["etag"]
                                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{wanted}"):
                            raise ValueError(f"S3 range or identity mismatch at {plate}: {response.headers.get('Content-Range')}")
                        with partial.open("ab") as dest:
                            for chunk in response.iter_content(128 << 10):
                                dest.write(chunk)
                                if dest.tell() > end + 1:
                                    raise ValueError(f"Too many bytes at {plate}")
                            if dest.tell() != end + 1:
                                raise IOError(f"Short range at {plate}")
                except (requests.RequestException, IOError, ValueError) as exc:
                    failures += 1
                    if failures >= 8:
                        raise RuntimeError(f"Public plate cannot be retrieved: {plate}") from exc
                    time.sleep(min(3, failures))
        validate(partial, wanted)
        partial.replace(path)
    validate(path, wanted)
    return plate, {"sha256": sha(path), "bytes": wanted, "etag": entry["etag"], "previous_cache": path.is_symlink()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--chunk-mib", type=int, default=4)
    args = parser.parse_args()
    design = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = design["files"]
    args.raw.mkdir(parents=True, exist_ok=True)
    records, errors = {}, {}
    with ThreadPoolExecutor(args.workers) as pool:
        pending = {pool.submit(fetch, args.raw, args.old, p, f, args.chunk_mib << 20): p for p, f in files.items()}
        for future in as_completed(pending):
            try:
                p, record = future.result()
                records[p] = record
                print(f"{len(records)}/{len(files)} {p} {record['bytes']} bytes", flush=True)
            except Exception as exc:
                errors[pending[future]] = str(exc)
                print(f"Failed {pending[future]}: {exc}", flush=True)
    write_json(args.raw / "TRANSFER.json", {
        "cohort_sha256": sha(args.manifest), "files": records, "errors": errors,
        "total_bytes": sum(x["bytes"] for x in records.values()),
        "status": "PASS" if not errors else "INCOMPLETE",
    })
    if errors:
        raise RuntimeError(f"{len(errors)} locked objects are incomplete")


if __name__ == "__main__":
    main()
