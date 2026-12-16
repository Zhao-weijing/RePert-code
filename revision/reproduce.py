"""Run the revision checks in a new directory from two unchanged data archives."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def digest(file):
    with file.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def verify():
    with (PROJECT / "MANIFEST.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [row["path"] for row in rows]
    required = {"revision/reproduce.py", "revision/archives.json", "metadata/FILE_MANIFEST.csv"}
    if not required.issubset(paths) or len(set(paths)) != len(paths):
        raise ValueError("Incomplete or duplicate entries in MANIFEST.csv")
    for row in rows:
        entry = PROJECT / row["path"]
        path = entry.resolve()
        if (not path.is_relative_to(PROJECT) or entry.is_symlink() or not path.is_file()
                or path.relative_to(PROJECT).as_posix() != row["path"]
                or path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]):
            raise ValueError("Missing or changed file: " + row["path"])
    print(len(rows), "software files verified", flush=True)
    return len(rows)


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Checks require ordinary Python without optimization flags.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT.parent, help="Folder containing Supplementary Data 1.zip and 2.zip")
    parser.add_argument("--out", type=Path, default=PROJECT.parent / "replay", help="New, writable results folder")
    parser.add_argument("--no-plots", action="store_true", help="Skip rendering and PDF checks")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-data", action="store_true", help="Verify software and both data ZIPs without extracting them")
    checks.add_argument("--verify-only", action="store_true", help="Check the software manifest and exit")
    args = parser.parse_args()
    count = verify()
    if args.verify_only:
        return
    data, output = args.data.resolve(), args.out.resolve()
    hashes = json.loads((HERE/"archives.json").read_text(encoding="utf8"))
    if set(hashes) != {"Supplementary Data 1.zip", "Supplementary Data 2.zip"}:
        parser.error("Unexpected data archive list in revision/archives.json")
    problems = []
    for name, expected in hashes.items():
        archive = data / name
        if not archive.is_file():
            problems.append(f"Missing file: {archive}")
        elif digest(archive) != expected:
            problems.append(f"SHA-256 mismatch: {archive}")
    if problems:
        raise SystemExit("\n".join(problems + [
            "Use the original revision ZIP files without repacking. See revision/DATA_ACCESS.md."]))
    print("Both data archives verified", flush=True)
    if args.check_data:
        return
    if output.is_relative_to(PROJECT):
        parser.error("Choose a new output folder outside the repository.")
    if output.exists():
        parser.error(f"{output} already exists. Supply --out with a new path.")
    import pandas as pd
    import numpy as np
    output.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(output/"mpl"), PYTHONUTF8="1")
    logs = output/"logs"
    logs.mkdir()
    report = dict(software_files=count, archives=hashes, python=sys.version, pandas=pd.__version__, numpy=np.__version__, steps={})
    def run(cwd, script, *args):
        start = time.monotonic()
        log = logs/(Path(script).stem+".txt")
        with log.open("w", encoding="utf8") as f:
            proc = subprocess.run([sys.executable, "-B", script, *args], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"Failed {script}. See {log}\n" + log.read_text(encoding="utf8",errors="replace")[-1200:])
        report["steps"][Path(script).name] = round(time.monotonic()-start,2)
        print("OK",Path(script).name,flush=True)
    def same_csv(a,b):
        a,b = pd.read_csv(a),pd.read_csv(b)
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=0,atol=1e-12)
        return len(a)
    # Work only on copies. The upstream examples create their own outputs.
    original = output/"example"
    for row in csv.DictReader((PROJECT/"metadata/FILE_MANIFEST.csv").read_text(encoding="utf8").splitlines()):
        name = row["path"]
        (original/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/name,original/name)
    (original/"metadata").mkdir(exist_ok=True)
    shutil.copyfile(PROJECT/"metadata/FILE_MANIFEST.csv",original/"metadata/FILE_MANIFEST.csv")
    run(original,"scripts/run_estimator_example.py")
    run(original,"scripts/verify_package.py")
    work = output/"analysis"
    work.mkdir()
    for file in [*HERE.glob("*.py"), HERE/"typeset_rows.txt"]:
        shutil.copyfile(file,work/file.name)
    for name in hashes:
        with zipfile.ZipFile(data/name) as archive:
            archive.extractall(work)
    for script in ("check_results.py","select_weights.py","check_s16.py","render_tables.py"):
        run(work,script)
    run(work,str(HERE/"workflows/diagnostic/verify_results.py"),"Source_Data/F5/S15")
    run(HERE/"workflows/morphology","figure4.py","--out",output/"morphology")
    for f in ("morphology_compounds.csv","morphology_paired.csv"):
        report[f] = same_csv(output/"morphology"/f,work/"Source_Data/F4"/f)
    if not args.no_plots:
        import pymupdf
        import matplotlib
        report.update(matplotlib=matplotlib.__version__,pymupdf=pymupdf.__version__)
        plots = output/"plots"
        shutil.copytree(HERE/"plots",plots)
        (plots/"output").mkdir(exist_ok=True)
        run(plots,"extract.py",work/"Source_Data")
        for s in ("fig4_morphology","fig5_predictor","panels","distributions"):
            run(plots,f"scripts/{s}.py")
        run(plots,"scripts/companion.py",data/"Supplementary Data 1.zip")
        report["S6_rows"] = same_csv(plots/"input/S6.csv",work/"Source_Data/S6/observations.csv")
        refs = json.loads((HERE/"figure_hashes.json").read_text(encoding="utf8"))
        report["same_pixels"] = {}
        for name,ref in refs.items():
            with pymupdf.open(plots/"output"/name) as doc:
                assert len(doc)==1
                pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False)
                report["same_pixels"][name] = hashlib.sha256(pix.samples).hexdigest()==ref
        if not all(report["same_pixels"].values()):
            print("Rendering differs. Check fonts and package versions. See same_pixels in report.json.")
    report["numerical_checks"] = "PASS"
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Numerical checks passed. Report:",output/"report.json")


if __name__ == "__main__":
    main()
