"""Repeat the Figure 5 prediction selection from validation scores alone.

No test file is read. Each row is the same validation identifier across all
candidates and five seeds within a replicate count. Resampling keeps them paired.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = [3407, 42, 2025, 1337, 7331]


def rank(folder, r):
    units = pd.read_csv(folder / f"validation_units_{r}R.csv", index_col="validation_row",
                        float_precision="round_trip")
    keys = sorted({v.split("__")[0] for v in units.columns})
    scores = np.stack([units[[f"{k}__{s}" for s in SEEDS]].to_numpy().T for k in keys])
    assert scores.shape == (6 if r == 2 else 16, 5, len(units))
    assert np.isfinite(scores).all() and units.index.is_unique
    seeds = pd.read_csv(folder / "seed_scores.csv").set_index(["R", "key", "seed"])
    for i, key in enumerate(keys):
        for j, seed in enumerate(SEEDS):
            assert abs(scores[i, j].mean() - seeds.loc[(r, key, seed), "delta_pcc"]) < 1e-12
    means = scores.mean(axis=(1, 2))
    order = np.argsort(-means, kind="stable")
    ranked = scores[order]
    names = [keys[i] for i in order]
    by_seed = ranked.mean(axis=2).argmax(axis=0)
    d = ranked.mean(axis=1)
    n = len(units)
    rng = np.random.default_rng(1202600 + r)
    counts = np.zeros(len(names), dtype=int)
    for _ in range(100):
        w = rng.multinomial(n, np.ones(n)/n, size=100)
        counts += np.bincount((w @ d.T).argmax(axis=1), minlength=len(names))
    table = pd.DataFrame(dict(R=r, key=names, rank=np.arange(len(names))+1, n_valid=n,
                              validation_delta_pcc=means[order],
                              versus_profile=means[order]-means[keys.index("profile")],
                              seeds_first=np.bincount(by_seed, minlength=len(names)),
                              resample_freq=counts/10000))
    return table


def repeat(folder):
    ranks = pd.concat([rank(folder, k) for k in (2, 3, 4)], ignore_index=True)
    reported = pd.read_csv(folder / "ranked_weights.csv")
    pd.testing.assert_frame_equal(ranks, reported[list(ranks)], check_dtype=False, atol=1e-12, rtol=0)
    scores = ranks.set_index(["R", "key"]).validation_delta_pcc
    for x in pd.read_csv(folder / "across_budgets.csv").itertuples():
        i, j, h = map(int, x.key[1:])
        total = scores[2, f"g{i+j}0{h}"] + scores[3, x.key] + scores[4, x.key]
        assert abs(total/3 - x.mean_valid) < 1e-12
    for r, t in ranks.groupby("R"):
        row = t.iloc[0]
        weight = [int(s)/4 for s in row.key[1:]] if row.key != "profile" else "profile"
        margin = row.validation_delta_pcc - t.iloc[1].validation_delta_pcc
        print(f"{folder.name:18} {r}R   {str(weight):20s}   mean {row.validation_delta_pcc:.8f}"
              f"   margin {margin:.8f}   selection frequency {row.resample_freq:.2%}")
    return ranks


if __name__ == "__main__":
    for subfolder in ["validation", "direct_validation"]:
        repeat(ROOT / "Source_Data" / "F5" / subfolder)
    print("Validation rankings, shared scores and paired resampling frequencies agree.")

