"""Summarize the paired Hyper-Sym episodic-CE ablation."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
CONTROL = "hyper-sym-classification"
METHOD = "hyper-sym-episodic-ce"


def stats(values):
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    margin = T975.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": avg, "sd": sd,
            "ci95_low": avg - margin, "ci95_high": avg + margin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_summary.json")

    meta_path = args.input.with_suffix(args.input.suffix + ".run.json")
    config = json.loads(meta_path.read_text(encoding="utf-8"))["config"]
    domains = config["datasets"]
    seeds = [int(s) for s in config["seeds"]]
    expected = {(d, s, m) for d in domains for s in seeds
                for m in (CONTROL, METHOD)}
    rows = {}
    with args.input.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["holdout"], int(row["seed"]), row["method"])
            if key in rows:
                raise ValueError("Duplicate result row: {}".format(key))
            rows[key] = row
    if set(rows) != expected:
        raise ValueError("Expected {} rows, found {}; missing={}, unexpected={}".format(
            len(expected), len(rows), len(expected - set(rows)), len(set(rows) - expected)))

    metrics = ("top1_accuracy", "pair_accuracy")
    per_seed = {metric: defaultdict(list) for metric in metrics}
    per_domain_delta = {metric: defaultdict(list) for metric in metrics}
    per_method = {metric: defaultdict(list) for metric in metrics}
    hash_mismatches = []
    for domain in domains:
        for seed in seeds:
            control = rows[(domain, seed, CONTROL)]
            method = rows[(domain, seed, METHOD)]
            if control["checkpoint_sha256"] != method["checkpoint_sha256"]:
                hash_mismatches.append((domain, seed))
            for metric in metrics:
                c, m = float(control[metric]), float(method[metric])
                per_method[metric][CONTROL].append(c)
                per_method[metric][METHOD].append(m)
                per_seed[metric][seed].append(m - c)
                per_domain_delta[metric][domain].append(m - c)
    if hash_mismatches:
        raise ValueError("Control/CE checkpoint hash differs: {}".format(hash_mismatches))

    summary = {
        "experiment": args.input.name,
        "protocol": {
            "domains": domains, "seeds": seeds, "K": config["K"],
            "M_per_class": config["M_per_class"],
            "methods": [CONTROL, METHOD],
            "paired_checkpoint_hashes": "identical within every domain/seed pair",
        },
        "mean_metrics_over_domain_seed_rows": {
            metric: {method: stats(values) for method, values in per_method[metric].items()}
            for metric in metrics
        },
        "paired_delta_method_minus_control_mean_over_domains_per_seed": {
            metric: stats([mean(per_seed[metric][seed]) for seed in seeds])
            for metric in metrics
        },
        "paired_delta_by_domain_across_seeds": {
            metric: {domain: stats(per_domain_delta[metric][domain]) for domain in domains}
            for metric in metrics
        },
    }
    timing = defaultdict(list)
    for row in rows.values():
        timing[row["method"]].append(float(row["train_time_s"]))
    summary["mean_adaptation_time_s"] = {
        method: mean(values) for method, values in timing.items()
    }
    summary["mean_adaptation_time_ratio_ce_over_control"] = (
        summary["mean_adaptation_time_s"][METHOD]
        / summary["mean_adaptation_time_s"][CONTROL])
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote summary to {}".format(output))


if __name__ == "__main__":
    main()
