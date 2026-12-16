"""Maintain the RePert source archive. Uses only the Python standard library."""
import argparse
import ast
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
import zipfile

from verify_package import PRIVATE, SECRETS

ROOT = Path(__file__).resolve().parents[1]
BASE = "metadata/FILE_MANIFEST.csv"
DOCS = "metadata/DOCUMENTS.csv"
MAIN = "MANIFEST.csv"
GENERATED = {BASE, DOCS, MAIN}


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tracked(root):
    # The surrounding workspace may contain private input data and logs.
    raw = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=root)
    names = [s.decode("utf-8") for s in raw.split(b"\0") if s]
    if len(names) != len({name.casefold() for name in names}):
        raise ValueError("Duplicate or case-colliding paths in the index")
    if "revision/reproduce.py" not in names or "scripts/verify_package.py" not in names:
        raise ValueError("Use a full Git checkout and add new source files to the index first")
    return sorted(names)


def inventory(root, files):
    details = {}
    for name in files:
        if name in GENERATED:
            continue
        path = root / name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root)
                or any(part in (".git", ".venv", "__pycache__") for part in path.parts)
                or path.name.startswith(".env") or path.suffix.lower() in (".pem", ".key", ".pyc")):
            raise ValueError(f"Missing or unsupported package path: {name}")
        if path.stat().st_size >= 100 * 1024**2:
            raise ValueError(f"File too large: {name}")
        if path.suffix.lower() in {".py", ".sh", ".csv", ".json", ".md", ".txt", ".tex", ".cff", ".yaml", ".yml"}:
            text = path.read_text(encoding="utf-8-sig")
            if name != "scripts/verify_package.py" and (PRIVATE.search(text) or SECRETS.search(text)):
                raise ValueError(f"Private path or token marker in {name}")
        if path.suffix == ".py":
            ast.parse(text, filename=name)
        if path.suffix.lower() == ".md":
            # Check local file links, independent of the document digest.
            for target in re.findall(r"\]\(([^)\n]+)\)", text):
                local = target.partition("#")[0]
                if local and not re.match(r"^[a-z]+:", local, re.I):
                    from urllib.parse import unquote
                    dest = (path.parent / unquote(local)).resolve()
                    if not dest.is_relative_to(root) or (not dest.exists() or (dest.is_file() and dest.relative_to(root).as_posix() not in files)):
                        raise ValueError(f"Broken documentation link in {name}: {target}")
        details[name] = (path.stat().st_size, sha(path))
    return details


def encode(rows, newline="\n"):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator=newline)
    writer.writerow(["path", "bytes", "sha256"])
    for name in sorted(rows):
        writer.writerow([name, *rows[name]])
    return buf.getvalue().encode("utf-8")


def generate(details):
    docs = {n: v for n, v in details.items() if n.lower().endswith(".md")}
    core = {n: v for n, v in details.items() if n not in docs}
    # The small original example copies the upstream tree, including its scripts.
    upstream = {n: v for n, v in core.items() if not n.startswith("revision/") and n != "CITATION.cff"}
    base = encode(upstream, "\r\n")
    core[BASE] = (len(base), hashlib.sha256(base).hexdigest())
    return {BASE: base, MAIN: encode(core), DOCS: encode(docs)}


def sync(root, action, strict=False):
    names = tracked(root)
    expected = generate(inventory(root, names))
    if action != "update" and not GENERATED.issubset(names):
        raise ValueError("Missing tracked manifest. Include all three generated files.")
    for name, content in expected.items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Invalid manifest path: {name}")
        if path.exists() and path.read_bytes() == content:
            continue
        if action == "update":
            path.write_bytes(content)
            print("Updated", name)
        elif name == DOCS and not strict:
            print("Markdown changed. Refresh documentation hashes before packaging.")
        else:
            raise ValueError(f"Stale {name}. Inspect the changes before running update.")
    return names, expected


def build(root, dest):
    if dest.is_relative_to(root):
        raise ValueError("Choose an output ZIP outside the checkout")
    names, _ = sync(root, "check", strict=True)
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in names:
            info = zipfile.ZipInfo("RePert-code/" + name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(info, (root / name).read_bytes(),
                             compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(len(names), "files", sha(dest), dest.name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("update", help="Recompute manifests from tracked working files")
    sub.add_parser("check", help="Verify tracked files").add_argument("--strict", action="store_true")
    sub.add_parser("pack", help="Strictly verify and build a new ZIP").add_argument("zip", type=Path)
    args = cli.parse_args()
    if args.action == "pack":
        build(ROOT, args.zip.resolve())
    else:
        names, _ = sync(ROOT, args.action, getattr(args, "strict", False))
        print("Checked", len(names), "tracked paths")


if __name__ == "__main__":
    main()
