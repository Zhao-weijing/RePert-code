"""Independent numerical checks from the two data archives. No GPU or network required."""
from collections import Counter
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
N = Counter()
MAX = Counter()
FAIL = []


def read(name):
    filename = name if name.endswith(".gz") else name + ".csv"
    group = "Source_Data" if name[0] in "FS" else "Additional_Data"
    return pd.read_csv(ROOT / group / filename, keep_default_na=False, na_values=["", "NaN", "nan"])


def verify_digests():
    for name in ["Source_Data", "Additional_Data"]:
        p = ROOT / name
        rows = pd.read_csv(p / "INDEX.csv")
        for x in rows.itertuples():
            path = p / x.relative_path
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != x.sha256:
                    raise ValueError(f"Changed file {path}")
        print(name, len(rows), "file digests verified")


def point(group, actual, expected, n=None, n_expected=None, key="", tol=1e-6):
    N[group] += 1
    error = abs(actual - expected)
    MAX[group] = max(MAX[group], error)
    if n != n_expected or not np.isfinite(error) or error > tol:
        FAIL.append((group, str(key)[:130], actual, expected, n, n_expected))


def check(group, values, expected, n, key, statistic="mean"):
    v = values.dropna()
    point(group, getattr(v, statistic)(), expected, len(v), n, key)


def figures23():
    df = read("F2_3/fig23_per_compound.csv.gz").set_index("compound")
    scores = {k: v for k, v in df.groupby(["panel", "setting", "arm"])}
    assert all(v.index.is_unique for v in scores.values())
    for x in read("F2_3/fig23_consolidated").itertuples():
        v = scores[x.panel, x.setting, x.arm][x.metric]
        if x.comparator != "absolute":
            v = v - scores[x.panel, x.setting, x.comparator][x.metric]
        check("Figures 2 and 3a-c", v, x.point, x.n, x, x.statistic)
    assert N["Figures 2 and 3a-c"] == 816


def joint_and_curve():
    for f, mode in [("F2_3/BBBC047-joint", "joint"), ("S4/BBBC047-curve", "curve")]:
        df = read(f + "_per_condition")
        values = df.groupby("bootstrap_cluster").mean(numeric_only=True)
        table = read(f + "_paired")
        for x in table[table.stratum == "all"].itertuples():
            def arm(a):
                return values[a + "::" + x.metric]
            label = x.label
            if x.kind == "arm":
                v = arm(label)
            elif mode == "joint":
                if " correct GE minus " in label:
                    a, b = label.split(" correct GE minus ")
                    v = arm(a + "+GE") - arm(a + "+GE_" + b)
                else:
                    raw = arm("Raw+GE") - arm("Raw")
                    cal = arm("ReCA+GE") - arm("ReCA")
                    v = {"GE after Raw": raw, "GE after ReCA": cal,
                         "ReCA effect with GE": arm("ReCA+GE") - arm("Raw+GE"),
                         "ReCA effect without GE": arm("ReCA") - arm("Raw"),
                         "interaction": cal - raw}[label]
            elif label[0].isdigit():
                left, right = label.split(" minus ")
                v = arm(left) - arm(left[:3] + right)
            elif " gain " in label:
                method = label.split()[0]
                k = int(re.search(r"gain (\d)", label).group(1))
                v = 2 * arm(f"{k+1}R {method}") - arm(f"{k}R {method}") - arm(f"{k+2}R {method}")
            else:
                m, r, _, b = label.split()
                v = arm(r + " " + m) - arm(b + " " + m)
            check("BBBC047 " + mode, v, x.value, x.n_compounds, x)


def figure4():
    scores = {k: g for k, g in read("F4/morphology_compounds").groupby("endpoint")}
    for x in read("F4/morphology_paired").itertuples():
        d = scores[x.endpoint]
        y = d[x.method] if x.comparator == "absolute" else d[x.method] - d[x.comparator]
        check("Figure 4", y, x.estimate, x.n, x)


def figure5():
    df = read("F5/TEST_PER_COMPOUND.csv.gz")
    group = df.groupby(["budget", "method", "compound_id"])
    assert (group.size() == 5).all() and (group.seed.nunique() == 5).all()
    u = group[["full_target_pcc", "delta_pcc", "rmse", "E"]].mean().reset_index()
    by = {k: g.set_index("compound_id") for k, g in u.groupby(["budget", "method"])}
    for x in read("F5/TEST_METHOD_SUMMARY").itertuples():
        check("Figure 5 fixed", by[x.budget, x.method][x.metric], x.mean, x.n_compounds, x)
    for x in read("F5/TEST_PAIRED_CONTRASTS").itertuples():
        v = by[x.budget, x.method][x.metric] - by[x.budget, x.baseline][x.metric]
        check("Figure 5 paired", v, x.difference, x.n_compounds, x)
    for x in read("F5/SYMMETRIC_ABLATION").itertuples():
        a = by[x.budget, x.estimator][x.metric]
        b = by[x.budget, x.estimator + "+Residual"][x.metric]
        for data, estimate in [(a, x.direct_mean), (b, x.residual_mean), (b-a, x.residual_minus_direct)]:
            check("Table S11", data, estimate, x.n_compounds, x)
    for r in [2, 3, 4]:
        folder = f"F5/restricted_{r}R/"
        u = read(folder + "by_structure").set_index("structure")
        scores = {k: g for k, g in u.groupby("method")}
        for x in read(folder + "fig5_sensitivities").itertuples():
            if x.method not in scores or pd.notna(x.baseline) and x.baseline not in scores:
                continue  # swap and mean controls have summary data only
            v = scores[x.method][x.metric]
            if pd.notna(x.baseline):
                v = v - scores[x.baseline][x.metric]
            check("Table S12 fixed", v, x.estimate, x.n_structure_clusters, x)


def calibration():
    for kind in ["validation", "direct_validation"]:
        prefix = "F5/" + kind + "/"
        ranks = read(prefix + "ranked_weights")
        seeds = read(prefix + "seed_scores")
        for r in [2, 3, 4]:
            frame = ranks[ranks.R == r].sort_values("rank")
            assert len(frame) == (6 if r == 2 else 16)
            assert frame.validation_delta_pcc.is_monotonic_decreasing
            for x in frame.itertuples():
                v = seeds.loc[(seeds.R == r) & (seeds.key == x.key), "delta_pcc"]
                check("Table S13 validation", v, x.validation_delta_pcc, 5, x)
                if x.key != "profile":
                    assert np.allclose([x.IMR, x.Agg_IMR, x.EB], [int(z)/4 for z in x.key[1:]])
            key = frame.iloc[0].key
            expect = {2: "g400", 3: "g121", 4: "g220"}[r] if kind == "validation" else "g004"
            if key != expect:
                raise ValueError((kind, r, key, expect))
            u = read(prefix + f"per_unit_{r}R").set_index("key")
            scores = {k: g for k, g in u.groupby(["scope", "method"])}
            for x in read(prefix + f"heldout_{r}R").itertuples():
                y = scores[x.scope, x.method][x.metric]
                if pd.notna(x.baseline):
                    y = y - scores[x.scope, x.baseline][x.metric]
                check("Figure 5 " + kind, y, x.estimate, x.n_structure_clusters, x)


def jump():
    scores = read("S4/PER_STRUCTURE")
    by = {"Overall": scores}
    by.update(dict(tuple(scores.groupby("reference_batch"))))
    def get(x, n, method):
        key = "|".join([x.study, x.support_selection, f"{n}R", method, x.metric])
        return by[x.batch][key]
    for x in read("S4/ABSOLUTE").itertuples():
        check("JUMP scores", get(x, x.budget, x.method), x.mean, x.n, x)
    for x in read("S4/PAIRED").itertuples():
        n = x.budget
        if x.contrast_type == "methods":
            a, b = x.contrast.split(" - ")
            v = get(x, n, a) - get(x, n, b)
        else:
            v = get(x, n, x.method) - get(x, n - 1, x.method)
            if x.contrast_type == "change_in_marginal_gain":
                v = v - (get(x, n - 1, x.method) - get(x, n - 2, x.method))
        check("JUMP contrasts", v, x.difference, x.n, x)


def additional():
    d = read("Expression/per_drug")
    h = read("Expression/hallmark")
    for x in read("Expression/metrics").itertuples():
        if x.metric in d.columns:
            v = d.loc[(d.budget == x.budget) & (d.method == x.method), x.metric]
            check("Expression profiles", v, x.estimate, x.n_drugs, x)
        if x.metric == "hallmark_r":
            v = h.loc[(h.budget == x.budget) & (h.method == x.method), "pearson_r"]
            check("Hallmark scores", v, x.estimate, 44, x)
    for f in ["Genetics/", "Genetics/holdout/"]:
        d = read(f + "per_target")
        for x in read(f + "summary").itertuples():
            q = d[d.scope == x.scope]
            if "cell" in q and x.cell != "pooled":
                q = q[q.cell == x.cell]
            y = q.groupby(["target", "arm"])[x.metric].mean().unstack()
            v = y[x.arm]
            if x.comparator != "absolute":
                v = v - y[x.comparator]
            check("Genetic targets", v, x.point, x.n, x)


if __name__ == "__main__":
    verify_digests()
    figures23()
    joint_and_curve()
    figure4()
    figure5()
    calibration()
    jump()
    additional()
    for group in N:
        print(f"{group:30s} {N[group]:5d}   maximum absolute discrepancy {MAX[group]:.3g}")
    if FAIL:
        print(Counter(x[0] for x in FAIL))
        for k in dict.fromkeys(x[0] for x in FAIL):
            print(next(x for x in FAIL if x[0] == k))
        raise ValueError(f"{len(FAIL)} discrepancies")
    print(sum(N.values()), "checks passed")

