"""Compare outputs of one or more full-data workflows with the CPU replay records."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis", type=Path, help="analysis/ directory made by reproduce.py")
    p.add_argument("--genetics",type=Path, help="genetics/work")
    p.add_argument("--diagnostic",type=Path, help="Table S15 combined results directory")
    p.add_argument("--sciplex",type=Path, help="Table S16 results directory")
    args=p.parse_args()
    ref=args.analysis
    jobs=[]
    if args.genetics:
        for dest,src in (("", ""),("fixed_holdout","holdout")):
            for name in ("per_target.csv","summary.csv"):
                jobs.append((args.genetics/dest/name,ref/"Additional_Data/Genetics"/src/name))
    if args.diagnostic:
        for name in ("check.csv","epochs.csv","results.csv","seeds.csv"):
            jobs.append((args.diagnostic/name,ref/"Source_Data/F5/S15"/name))
    if args.sciplex:
        d=ref/"Additional_Data/S16"
        for name in ("condition_metrics","diagnostic_baselines","leave_plate_out","metrics","paired","seed_metrics"):
            jobs.append((args.sciplex/(name+".csv"),d/(name+".csv")))
        obs=json.loads((args.sciplex/"diagnostic_audit.json").read_text(encoding="utf8"))["reference_audit"]
        table=pd.read_csv(d/"reference_agreement.csv")
        for line,value in table.values:
            if abs(obs[line][table.columns[1]]-value)>1e-10:
                raise ValueError("Reference agreement differs for "+line)
        print("Reference agreement verified for three cell lines.")
    if not jobs:
        p.error("Supply at least one workflow output directory.")
    for path,target in jobs:
        a,b=pd.read_csv(path),pd.read_csv(target)
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-10,rtol=0)
        delta=(a.select_dtypes("number")-b.select_dtypes("number")).abs().max().max()
        print(f"{target.relative_to(ref)}  {len(a)} rows  max abs diff {delta:.3g}")


if __name__ == "__main__":
    main()
