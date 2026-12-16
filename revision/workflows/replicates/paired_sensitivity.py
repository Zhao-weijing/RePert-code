"""Recompute planned leave-one-unit sensitivities from the frozen scores."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import pandas as pd

from external_audit import TAHOE_SAMPLE, bounded_download, tahoe_drug_dose
from stage1_design import digest
from stage1_run import METRICS, paired_tables


def reference_wells(conditions):
    import pyarrow.parquet as parquet

    source = bounded_download(TAHOE_SAMPLE, 65636)
    samples = parquet.read_table(io.BytesIO(source)).to_pandas()
    plate = samples.plate.astype(str).str.removeprefix("plate")
    vehicle = samples.drug.str.strip().str.match(r"(?i)^DMSO(?:_|$)")
    treatments = samples.loc[plate.eq("14") & ~vehicle].copy()
    treatments["target"] = treatments.drugname_drugconc.map(tahoe_drug_dose)
    targets = conditions.str.split("|", n=1).str[1]
    identifiers = treatments[treatments.target.isin(targets)].groupby("target")["sample"].agg(set)
    if set(identifiers.index) != set(targets) or any(len(v) != 1 for v in identifiers):
        raise ValueError("Need one physical plate-14 sample per selected drug–dose condition")
    selected = targets.map({i: next(iter(s)) for i, s in identifiers.items()})
    return selected, sha256(source).hexdigest()


def sensitivity(folder, tahoe):
    receipt = json.loads((folder / "SCORE_COMPLETE.json").read_text(encoding="utf-8"))
    per_condition = folder / "per_condition.csv"
    if digest(per_condition) != receipt["outputs"]["per_condition.csv"]:
        raise ValueError(f"Frozen scores changed at {per_condition}")
    frame = pd.read_csv(per_condition)
    source = {"per_condition_sha256": digest(per_condition)}
    if tahoe:
        groups, meta = reference_wells(frame.condition)
        comparisons = [("1R ReCA minus Raw", {"1R ReCA": 1, "1R Raw": -1})]
        source["sample_metadata_sha256"] = meta
        suffix = "reference_well"
    else:
        groups = frame.reference_plate
        comparisons = [
            ("ReCA gain 1->2 minus gain 2->3", {"1R ReCA": -1, "2R ReCA": 2, "3R ReCA": -1}),
            ("ReCA gain 2->3 minus gain 3->4", {"2R ReCA": -1, "3R ReCA": 2, "4R ReCA": -1}),
            ("ReCA 4R minus 3R", {"4R ReCA": 1, "3R ReCA": -1}),
        ]
        suffix = "reference_plate_plateau"
    arms = {name for _, terms in comparisons for name in terms}
    scores = {name: frame[[f"{name}::{m}" for m in METRICS]].to_numpy() for name in arms}
    ids = frame.compound.astype(str).to_numpy()
    records = []
    for group in sorted(groups.unique()):
        records.extend(paired_tables(scores, comparisons, groups.ne(group).to_numpy(), ids, f"without_{group}"))
    output = folder / f"leave_one_{suffix}.csv"
    temp = output.with_suffix(".part")
    pd.DataFrame(records).to_csv(temp, index=False)
    temp.replace(output)
    source.update({"held_units": int(groups.nunique()), "output": output.name, "sha256": digest(output)})
    (folder / f"{suffix}.json").write_text(json.dumps(source, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    for name in ("LINCS-curve", "BBBC047-curve", "tahoe-1R"):
        sensitivity(args.results / name, name == "tahoe-1R")


if __name__ == "__main__":
    main()
