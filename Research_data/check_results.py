"""Verify the extracted archive and recompute selected results. Python 3.10+."""

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean, median

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Use python without -O to enable the comparisons.")


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def group(data, key):
    result = defaultdict(list)
    for row in data:
        result[row[key]].append(row)
    return result


def block_errors(data):
    by_block = defaultdict(list)
    for layer, values in group(data, "layer").items():
        by_block[".".join(layer.split(".")[:3])].append(mean(float(r["update_error"]) for r in values))
    assert len(by_block) == 24
    return {k: 100 * median(v) for k, v in by_block.items()}


def check_public():
    weights = group(rows("public/update_errors"), "quant")
    for quant, summary in group(rows("public/transfer_summary"), "quant").items():
        observations = list(rows("public/items_" + quant))
        assert len({(r["task"],r["item"]) for r in observations}) == len(observations) == 58308
        corrections = [r for r in observations if r["base.correct"] == "0" and r["oracle.correct"] == "1"]
        assert len(corrections) == 6713
        methods = group(weights[quant], "method")
        blocks = {}
        for r in summary:
            m = r["method"]
            blocks[m] = block_errors(methods[m])
            assert math.isclose(median(blocks[m].values()), float(r["block_error_pct"]))
            assert sum(x[m+".transfer.agrees"] == "0" for x in observations) == int(r["transfer_disagreements"])
            assert sum(int(x[m+".transfer.correct"]) for x in corrections) == int(r["retained"])
            assert math.isclose(100 * mean(int(x[m+".transfer.correct"]) for x in observations),
                                float(r["transfer_accuracy_pct"]))
        if quant == "int8_row":
            assert all(x < blocks["spec_als"][k] for k,x in blocks["spec"].items())
            for left,right,counts in [("spec.transfer.agrees", "spec_als.transfer.agrees", (43,12)),
                                      ("spec.transfer.correct", "spec_als.transfer.correct", (21,34)),
                                      ("direct.agrees", "spec.reconstruction.agrees", (35,75))]:
                assert tuple(sum(x[left] == a and x[right] == b for x in observations)
                             for a,b in [("0","1"),("1","0")]) == counts
        print(quant, "checked", len(summary), "methods on", len(observations), "items")
    records = list(rows("merging/recovered"))
    for endpoint, expected in [("task_arithmetic",[94.02,94.16,99.66,99.72]), ("ties",[97.30,97.38,99.79,99.79])]:
        results = []
        for method in ["naive_mean","lowrank_mean","spec","spec_als"]:
            data = [r for r in records if r["method"] == method and r["endpoint"] == endpoint]
            n = sum(int(r["n"]) for r in data)
            assert n == 58308
            results.append(round(100*sum(int(r["n"])*float(r["agreement"]) for r in data)/n,2))
        assert results == expected
        print(endpoint, "agreement (%)", results)
    for m,counts in group(rows("merging/exact_shifts"),"method").items():
        by_seed = group(counts, "group")
        changes = [sum(round(int(r["n"])*(1-float(r["agreement"]))) for r in by_seed[str(i)]) for i in range(3)]
        assert changes == {"affine_mean":[0,0,0], "task_arithmetic":[3,3,1], "ties":[29,32,39]}[m]


def check_transfer():
    data = list(rows("qwen/errors"))
    for r in rows("qwen/summary"):
        results = [s for s in data if s["method"]==r["method"] and s["adapter"]==r["adapter"]]
        assert len(results) == 112
        error = math.sqrt(sum(float(s["delta_error_sq"]) for s in results) /
                          sum(float(s["delta_norm_sq"]) for s in results))
        assert math.isclose(error,float(r["aggregate_relative_delta_error"]))
    items = group(rows("qwen/hellaswag"),"item")
    assert len(items) == 1000
    models = [{r["variant"]:r for r in item} for item in items.values()]
    corrections = [m for m in models if m["base"]["correct"] == "0" and m["masked_oracle_release"]["correct"] == "1"]
    assert len(corrections)==77
    for name, count in [("naive_mean_transfer",67),("lowrank_mean_transfer",65),("spec_transfer",77)]:
        assert sum(int(m[name]["correct"]) for m in corrections) == count
    assert sum(int(m["spec_transfer"]["agrees"]) for m in models) == 998
    print("Qwen Spec retained all 77 corrections")
    for which,expected in [("independent",(0.98,0.22)), ("shared",(55.34,5.73))]:
        setting = "frozen_" + which + "_A"
        err = [r for r in rows("sharing/flan_update_errors") if r["setting"] == setting]
        val = median(median(float(r["update_error"]) for r in batch)
                     for batch in group(err, "seed").values())
        dis = mean(1-float(r["agreement"]) for r in rows("sharing/flan_predictions")
                   if r["setting"] == setting and r["endpoint"] == "spec_als.transfer")
        assert (round(val*100,2), round(dis*100,2)) == expected
    pairs = defaultdict(dict)
    for r in rows("sharing/clip_task_pct"):
        pairs[r["group"], r["task"]][r["regime"]] = r
    assert len(pairs) == 12
    for p in pairs.values():
        for k in ["adapter_transfer_agreement", "adapter_transfer_accuracy"]:
            assert float(p["frozen_shared_A"][k]) < float(p["frozen_independent_A"][k])
    print("Checked paired FLAN-T5 and CLIP transfer")


def ranks(values):
    # Average rank of all observations tied at a given value.
    return [sum(1 if x<v else 0.5 if x==v else 0 for x in values)+0.5 for v in values]


def check_diagnostics():
    pairs = group(rows("geometry/row_spaces"), "layer")
    assert len(pairs) == 72
    for obs in pairs.values():
        by_regime = group(obs, "regime")
        assert len(by_regime["independent_rowspace"]) == 20
        assert max(float(r["als_delta_err"]) for r in by_regime["independent_rowspace"]) < \
               float(by_regime["public_original"][0]["als_delta_err"])
    for r in rows("geometry/controlled"):
        for s in "UV":
            assert float(r["projector_error_"+s]) <= float(r["projector_bound_"+s])
    finite = [r for r in rows("bounds/matrices") if not r["setting"] and r["update_bound_rms"]]
    assert len(finite)==14 and all(r["quant"]=="fp32" for r in finite)
    assert sum(bool(r["relative_bound"]) for r in finite)==11
    assert sum(bool(r["relative_bound"]) and float(r["relative_bound"])<1 for r in finite)==10
    print("Checked row-space interventions and finite bounds")
    all_data = group(rows("screening/collections"),"quant")
    for r in rows("screening/summary"):
        q, score = r["quant"], r["score"]
        data = all_data[q]
        sign = 1 if score in ("mu","relative_residual") else -1
        values = [sign*float(x[score]) for x in data]
        dis = [float(x["disagreement"]) for x in data]
        assert len(data) == 21 and all(float(x["lr"])==.001 for x in data)
        assert math.isclose(correlation(ranks(values), ranks(dis)), float(r["spearman"]), abs_tol=1e-9)
        retained = []
        for i,x in enumerate(data):
            cutoff = median(values[j] for j,y in enumerate(data) if x["seed"] != y["seed"])
            if score == "relative_residual":
                assert math.isclose(cutoff,float(x["cutoff"])) and (values[i]<cutoff)==bool(int(x["retained"]))
            if values[i] < cutoff:
                retained.append(dis[i])
        assert len(retained)==int(r["accepted"])
        assert math.isclose(mean(retained),float(r["retained_disagreement"]))
    print("Checked all 16 score and precision combinations")


def check_sensitivity():
    by_rank = group(rows("sensitivity/rank_errors"),"guess")
    expected = {8:(14.84,15),12:(9.73,2),16:(5.57,0),20:(5.78,0),24:(6.02,0),32:(6.47,0)}
    for r in rows("sensitivity/rank_transfer"):
        err = median(block_errors(by_rank[r["guess"]]).values())
        assert (round(err,2),int(r["changes"])) == expected[int(r["guess"])]
    for fmt,records in group(rows("sensitivity/initialization"),"quant").items():
        results = group(records,"method")
        for name,errors in [("mean_als8",(69.99,72.12)), ("spec_als",(3.60,15.30))]:
            assert round(100*median(float(x["update_error"]) for x in results[name]),2) == errors[fmt=="bf16"]
    drift = group((r for r in rows("sensitivity/base_drift") if float(r["eta"]) == 1),"drift")
    assert sorted(round(100*median(float(r["update_error"]) for r in v),2) for v in drift.values()) == [31.58,63.05,71.37]
    print("Checked rank, initialization and base drift")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ",1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    for table in rows("tables"):
        assert sum(1 for _ in rows(table["file"][:-4])) == int(table["rows"]), table
    check_public()
    check_transfer()
    check_diagnostics()
    check_sensitivity()
    print("All checks passed.")
