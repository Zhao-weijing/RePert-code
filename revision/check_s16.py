"""Independent CPU replay of the sci-Plex3 summaries from per-condition scores."""
from pathlib import Path
from hashlib import sha256
import itertools
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent / "Additional_Data" / "S16"
ARMS = ["Raw", "ReCA-direct", "ReCA+Residual"]


def compare(actual, expected, label, tol=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, err_msg=str(label))


def main():
    frame = pd.read_csv(ROOT / "condition_metrics.csv", float_precision="round_trip")
    keys = ["line", "drug", "dose_nm"]
    assert not frame.duplicated(keys + ["arm"]).any()
    assert len(frame) == 441 and frame.groupby(keys).size().eq(3).all()
    plates = ["rep1_plate", "rep2_plate"]
    assert frame.groupby(keys)[plates].nunique().eq(1).all().all()
    unique = sorted(set(frame[plates].to_numpy().flat))
    assert len(unique) == 18
    labels = sorted(frame.line.unique())
    assert labels == ["A549", "K562", "MCF7"]
    ref = pd.read_csv(ROOT / "metrics.csv").set_index(["metric", "line", "arm"])
    pairs = pd.read_csv(ROOT / "paired.csv").set_index(["metric", "line", "arm", "reference"])
    leave = pd.read_csv(ROOT / "leave_plate_out.csv").set_index(["metric", "left_out_culture_plate", "arm"])
    seeds = pd.read_csv(ROOT / "seed_metrics.csv")
    assert set(seeds.seed) == {42, 2025, 3407}
    assert seeds.groupby(["metric","line","arm"]).size().eq(3).all()
    assert len(ref) == len(pairs) == 96 and len(leave) == 162
    seed_avg = seeds.groupby(["metric","line","arm"]).estimate.mean()
    compare(seed_avg.loc[ref.index], ref.estimate, "means across seeds")
    for metric in ref.index.unique("metric"):
        def matrix(rows):
            return rows.groupby(["line","drug","arm"])[metric].mean().unstack()[ARMS]
        table = matrix(frame)
        drugs = sorted(frame.drug.unique())
        assert len(drugs) == 21 and table.shape == (63, 3)
        seed = int.from_bytes(sha256(("3407|B-bootstrap|" + metric).encode()).digest()[:8], "big")
        counts = np.random.default_rng(seed).multinomial(21, np.full(21, 1/21), size=10000)
        cube = np.stack([table.loc[line].loc[drugs].to_numpy() for line in labels])
        for line, values in zip(labels + ["cell_line_macro"], [*cube, cube.mean(axis=0)]):
            samples = counts @ values / 21
            point = values.mean(axis=0)
            for j, arm in enumerate(ARMS):
                row = ref.loc[metric,line,arm]
                compare([point[j], *np.quantile(samples[:,j], [.025,.975])],
                        [row.estimate,row.ci_low,row.ci_high], (metric,line,arm))
            for i,j in itertools.combinations(range(3),2):
                row = pairs.loc[metric,line,ARMS[j],ARMS[i]]
                compare([point[j]-point[i], *np.quantile(samples[:,j]-samples[:,i], [.025,.975])],
                        [row.delta,row.ci_low,row.ci_high], (metric,line,i,j))
        if metric in leave.index.unique("metric"):
            for plate in unique:
                subset = matrix(frame.loc[~frame[plates].eq(plate).any(axis=1)])
                p = subset.groupby(level=0).mean().mean().to_numpy()
                for i,arm in enumerate(ARMS):
                    row = leave.loc[metric,plate,arm]
                    compare([p[i], p[i]-p[0]], [row.estimate,row.delta_vs_raw], (metric,plate,arm))
    diag = pd.read_csv(ROOT / "diagnostic_baselines.csv")
    compare(diag.delta_mse,diag.prediction_energy-diag.twice_alignment+diag.target_energy,"MSE identity",1e-8)
    assert len(pd.read_csv(ROOT / "reference_agreement.csv")) == 3
    print("S16 OK: 147 conditions, 96 estimates, 96 paired contrasts and intervals, 162 plate exclusions.")


if __name__ == "__main__":
    main()
