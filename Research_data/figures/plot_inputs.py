"""Build the plot coordinates from the result tables in the extracted archive."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
ANGLES = (2, 8, 20, 45, 90)


def read(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def controlled_curves():
    trials = defaultdict(list)
    for row in read("geometry/controlled.csv"):
        trials[int(row["angle_deg"]), int(row["seed_group"])].append(row)
    assert len(trials) == 25 and all(len(v) == 4 for v in trials.values())
    return {
        key: [median(median(float(r[key]) for r in trials[a,s]) for s in range(5)) for a in ANGLES]
        for key in ("relative_update_error", "projector_error_U", "projector_error_V",
                    "projector_bound_U", "projector_bound_V")
    }


def intervention_points():
    original = {}
    draws = defaultdict(list)
    for r in read("geometry/row_spaces.csv"):
        value = 100 * float(r["als_delta_err"])
        if r["regime"] == "public_original":
            original[r["layer"]] = value
        else:
            draws[r["layer"]].append(value)
    assert len(original)==72 and all(len(obs)==20 for obs in draws.values())
    return {name: (error,median(draws[name])) for name,error in original.items()}


def block_errors():
    by_matrix, by_block = defaultdict(list), defaultdict(list)
    for row in read("public/update_errors.csv"):
        if row["quant"] == "int8_row":
            by_matrix[row["method"], row["layer"]].append(100 * float(row["update_error"]))
    for (method, layer), values in by_matrix.items():
        assert len(values) == 8
        by_block[method, ".".join(layer.split(".")[:3])].append(mean(values))
    data = defaultdict(dict)
    for (method, block), values in by_block.items():
        data[method][block] = median(values)
    return data


def frozen_results():
    regimes = ("frozen_independent_A", "frozen_shared_A")
    updates, agreements = defaultdict(list), defaultdict(list)
    for r in read("sharing/flan_update_errors.csv"):
        updates[r["setting"],int(r["seed"])].append(float(r["update_error"]))
    for r in read("sharing/flan_predictions.csv"):
        agreements[r["setting"],int(r["seed"]),r["endpoint"]].append(float(r["agreement"]))
    pairs = [[100 * median(updates[k,j]) for k in regimes] for j in range(5)]
    scores = {}
    for endpoint, label in (("reconstruction", "reconstruction"), ("transfer", "adapter_transfer")):
        for k in regimes:
            scores[k,label] = [100 * mean(agreements[k,j,"spec_als."+endpoint]) for j in range(5)]
    return {"bf16": pairs}, scores


def accuracy_losses():
    tasks = defaultdict(list)
    for r in read("sharing/flan_predictions.csv"):
        if r["endpoint"] == "spec_als.transfer":
            tasks[r["setting"],r["task"]].append(-100 * float(r["accuracy_minus_oracle"]))
    return [[mean(tasks[k,t]) for k in ("frozen_independent_A", "frozen_shared_A")]
            for t in ("cola", "mrpc", "qnli")]


def screening_points():
    rows = [r for r in read("screening/collections.csv") if r["quant"]=="bf16"]
    assert len(rows)==21 and sum(int(r["retained"]) for r in rows)==11
    return rows, [100*float(r["cutoff"]) for r in rows]
