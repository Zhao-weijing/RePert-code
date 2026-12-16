"""Verify the frozen JUMP inputs before exposing any profiles to a fit."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np
import torch


COHORT = "7d0861ab596721dd3672e5c0927df2ffac977da5c401331f7aed82cfde022f38"
COUNTS = {"train": 4256, "cal": 600, "test": 935}
DIMENSION = {1: 3634, 2: 614}
BUDGETS = (1, 2, 3, 4)
SEEDS = (3407, 42, 2025, 1337, 7331)
FOLDS = 5
METHODS = ("Raw", "PCA", "EB", "IMR", "ReCA")
PREDICTORS = ("Mean", "Raw", "EB+Res", "IMR+Res", "ReCA+Res", "EB-direct", "IMR-direct", "ReCA-direct")
METRICS = ("Pearson_r", "RMSE", "Fisher_z", "E")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load(path, device="cuda"):
    return torch.load(path, map_location=device, weights_only=True)


def code_id():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.stem in ("data", "eb", "estimators", "predict")}


def device_setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the formal run")


def layout(base, route):
    path = base / "formal_20261127" / f"route{route}"
    path.mkdir(parents=True, exist_ok=True)
    return path


class Inputs:
    def __init__(self, base, route, scoring=False):
        self.base = base
        self.route = route
        self.scoring = scoring
        manifest = base / "metadata" / "COHORT_LOCK.json"
        if digest(manifest) != COHORT:
            raise ValueError("The approved cohort lock changed")
        self.lock = read(manifest)
        roles = self.lock["roles"]
        topology = {role: {c["structure"] for c in rows} for role, rows in roles.items()}
        if {r: len(v) for r, v in topology.items()} != COUNTS or any(len(roles[r]) != COUNTS[r] for r in COUNTS):
            raise ValueError("The approved unique structure counts changed")
        if any(topology[a] & topology[b] for a, b in combinations(COUNTS, 2)):
            raise ValueError("InChIKey topology overlaps split roles")
        dev_plates = {rep["plate"] for role in ("train", "cal") for c in roles[role]
                      for rep in (*c["support"], c["reference"])}
        test_plates = {c["reference"]["plate"] for c in roles["test"]}
        if dev_plates & test_plates:
            raise ValueError("A held reference plate occurs in development")
        for rows in roles.values():
            for case in rows:
                reps = (*case["support"], case["reference"])
                if len(reps) != 5 or len({self.lock["files"][p["plate"]]["batch"] for p in reps}) != 5:
                    raise ValueError(f"Repeat acquisition batches overlap for {case['structure']}")
        self.primary = base / "results" / "aligned"
        self.primary_receipt = read(self.primary / "PACK_FROZEN.json")
        if self.primary_receipt["cohort_sha256"] != COHORT or self.primary_receipt["status"] != "PASS":
            raise ValueError("The route 1 preprocessing seal changed")
        if route == 1:
            self.receipt = self.primary_receipt
        else:
            self.receipt = read(base / "formal_20261127" / "official" / "OFFICIAL_TRANSPORT.json")
            if self.receipt["cohort_sha256"] != COHORT or self.receipt["feature_count"] != DIMENSION[2]:
                raise ValueError("The official profile input does not match the lock")

    def path(self, role):
        if role == "test" and not self.scoring:
            raise RuntimeError("Fit cannot open held profile arrays")
        if self.route == 1:
            return self.primary / f"profiles_{role}.npz"
        return self.base / "formal_20261127" / "official" / f"official_{role}.npz"

    def expected(self, role):
        if self.route == 1:
            return self.receipt["roles"][role]["sha256"]
        return self.receipt["files"][role]

    def provenance(self):
        return {"cohort": COHORT, "route": self.route, "train": self.expected("train"), "cal": self.expected("cal")}

    def profiles(self, role):
        path = self.path(role)
        if digest(path) != self.expected(role):
            raise ValueError(f"Unfrozen profiles {path}")
        rows = self.lock["roles"][role]
        expected = {
            "structure": [c["structure"] for c in rows],
            "compound": [c["compound"] for c in rows],
            "reference_plate": [c["reference"]["plate"] for c in rows],
            "support_plates": [[p["plate"] for p in c["support"]] for c in rows],
        }
        with np.load(path, allow_pickle=False) as profile:
            for key, value in expected.items():
                np.testing.assert_array_equal(profile[key], value)
            xs, ys = profile["support"], profile["reference"]
            columns = profile["features"]
            n, d = COUNTS[role], DIMENSION[self.route]
            if xs.shape != (n, 4, d) or ys.shape != (n, d) or len(set(columns)) != d:
                raise ValueError(f"Changed dimensions in {path}")
            if not np.isfinite(xs).all() or not np.isfinite(ys).all():
                raise ValueError(f"Non-finite profiles in {path}")
        return Profiles(torch.from_numpy(xs).cuda(), torch.from_numpy(ys).cuda(), columns)

    def donors(self):
        self.path("test")
        # The primary pack owns the exact donor map for both routes.
        path = self.primary / "profiles_test.npz"
        if digest(path) != self.primary_receipt["roles"]["test"]["sha256"]:
            raise ValueError("The frozen donor map no longer matches the primary pack")
        with np.load(path, allow_pickle=False) as profile:
            donors = profile["donors"]
        plate = np.asarray([c["reference"]["plate"] for c in self.lock["roles"]["test"]])
        if (donors.shape != (len(plate), 16) or np.min(donors) < 0 or np.max(donors) >= len(plate)
                or not np.all(plate[donors] == plate[:, None]) or np.any(donors == np.arange(len(plate))[:, None])
                or any(len(set(row)) != 16 for row in donors)):
            raise ValueError("Invalid frozen same-plate foreign donor map")
        return torch.from_numpy(donors.astype(np.int64)).cuda()


@dataclass
class Profiles:
    support: torch.Tensor
    ref: torch.Tensor
    features: np.ndarray

    def subset(self, mask):
        return Profiles(self.support[mask], self.ref[mask], self.features)


def repeat_means(support, budget):
    return torch.stack([support[:, sub].mean(1) for sub in combinations(range(4), budget)], dim=1)


def fold_map(cases):
    order = sorted(range(len(cases)), key=lambda i: hashlib.sha256(
        f"JUMP teacher folds|{SEEDS[0]}|{cases[i]['structure']}".encode()).hexdigest())
    assignment = np.empty(len(cases), dtype=np.int32)
    assignment[order] = np.arange(len(cases)) % FOLDS
    return torch.from_numpy(assignment).cuda()
