"""Choose weaker training-DMSO whitening using training plates and controls only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from lock_cohort import sha, write_json
from preprocess import indexes, plate_z, read_inputs, read_plate, remove_position, verify
from qc_gate import STAGES, dmso_stats, measured_wells, positive_stats, unique_pairs


GRID = (.25, .50, .75, .90, .98, 1.)


def choose(manifest, raw, previous, output):
    lock, transfer = read_inputs(manifest, raw)
    base_receipt = json.loads((previous / "PREPROCESSING_LOCK.json").read_text())
    saved = previous / "PREPROCESSOR.npz"
    if base_receipt["cohort_sha256"] != sha(manifest) or base_receipt["arrays_sha256"] != sha(saved):
        raise ValueError("Expected the original training-only recipe")
    with np.load(saved, allow_pickle=False) as f:
        params = {k: f[k] for k in f.files}
    pairs = unique_pairs(lock["roles"]["train"])
    needed = sorted({p for pair in pairs for p in pair})
    if not set(needed) <= set(base_receipt["training_plates"]):
        raise ValueError("A held or calibration plate entered alignment selection")
    verify(raw, needed, transfer)
    fits = {}
    for plate in needed:
        e = lock["files"][plate]
        all_pos = {j: indexes(w) for j, w in e["positive"].items()}
        allowed = set(indexes(e["dmso"])) | {int(i) for q in all_pos.values() for i in q}
        raw_values, present, ctl, _ = read_plate(raw, plate, e, params["features"], allowed)
        pos = {j: measured_wells(w, present) for j, w in e["positive"].items()}
        select = sorted(set(ctl) | {int(i) for q in pos.values() for i in q})
        index = {int(a): i for i, a in enumerate(select)}
        z = plate_z(raw_values, ctl, params["center"], params["scale"])
        x = remove_position(z, ctl, params["position"])[select]
        fits[plate] = (x, ctl, np.asarray([index[int(i)] for i in ctl]),
                       {j: np.asarray([index[int(i)] for i in q]) for j, q in pos.items() if len(q)})
    w, vectors = eigh(params["whitening"].astype(np.float64), check_finite=False)
    original = base_receipt["correlation_shrinkage_to_identity"]
    if (w <= 0.).any():
        raise ValueError("Training whitening matrix is not positive definite")
    eig = np.maximum((w ** -2 - original) / (1 - original), 0.)
    ledger = []
    selected = None
    for mix in (*GRID, "bounded_scale"):
        bounded = mix == "bounded_scale"
        scale = np.clip(params["sphere_scale"], .75, 1.3333333) if bounded else params["sphere_scale"]
        if bounded or mix == 1.:
            matrix = np.eye(len(eig), dtype=np.float32)
        else:
            matrix = ((vectors * (mix + (1 - mix) * eig) ** -.5) @ vectors.T).astype(np.float32)
        dmso, positive = {}, {}
        for plate, (x, positions, ctl, pos) in fits.items():
            x = (x - params["sphere_center"]) / scale
            if not bounded and mix < 1.:
                x = x @ matrix
            dmso[plate] = {s: (positions, x[ctl]) for s in STAGES}
            summary = {j: np.median(x[i], axis=0) for j, i in pos.items()}
            positive[plate] = {s: summary for s in STAGES}
        negative = dmso_stats(pairs, dmso)[STAGES[-1]]
        pc, _ = positive_stats(pairs, positive, lock["files"])
        pc = pc[STAGES[-1]]
        adequate = pc["median_r"] >= .65 and abs(negative["same_minus_other"]) <= .03 and negative["same_r"] < .05
        ledger.append({"shrinkage": mix, "train_DMSO": negative, "train_positive": pc, "qualified": bool(adequate)})
        print(mix, negative["same_r"], negative["other_r"], pc["median_r"], bool(adequate), flush=True)
        if adequate and selected is None:
            selected = mix, scale, matrix
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "TRAIN_ALIGNMENT_SEARCH.json", {"status": "PASS" if selected else "NO_QUALIFIED_ALIGNMENT",
                "training_controls_only": True, "test_controls_or_treatments_used": False,
                "method": "First candidate with training same-position r < .05, DMSO gap <= .03 and positive median r >= .65",
                "grid": ledger})
    if selected is None:
        raise ValueError("No calibration passes the development-only thresholds")
    mix, scale, matrix = selected
    np.savez(output / "PREPROCESSOR.npz", **{**params, "sphere_scale": scale, "whitening": matrix})
    write_json(output / "PREPROCESSING_LOCK.json", {**base_receipt,
        "arrays_sha256": sha(output / "PREPROCESSOR.npz"), "original_arrays_sha256": base_receipt["arrays_sha256"],
        "whitening": "Bounded training DMSO scale alignment" if mix == "bounded_scale" else "Regularized ZCA-cor on post-position training DMSO",
        "correlation_shrinkage_to_identity": mix, "alignment_selection_sha256": sha(output / "TRAIN_ALIGNMENT_SEARCH.json"),
    })
    print("Selected", mix, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    choose(a.manifest, a.raw, a.previous, a.output)


if __name__ == "__main__":
    main()
