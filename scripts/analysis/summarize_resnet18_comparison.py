"""Summarize layer3 LOOCV pair-ranking CSVs with seed-based 95% CIs."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


T_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _ci(values):
    n = len(values)
    avg = mean(values) if n else float("nan")
    sd = stdev(values) if n > 1 else 0.0
    critical = T_975.get(n - 1, 1.96)
    margin = critical * sd / math.sqrt(n) if n > 1 else 0.0
    return avg, sd, avg - margin, avg + margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.input.with_name(
        args.input.stem + "_summary.csv")

    # First average the held-out folds within each episode seed. This makes the
    # overall CI reflect seed variation instead of treating all domain rows as
    # independent observations.
    run_metadata_path = args.input.with_suffix(args.input.suffix + ".run.json")
    if not run_metadata_path.exists():
        raise FileNotFoundError("Missing run metadata: {}".format(run_metadata_path))
    run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    config = run_metadata["config"]
    expected = {
        (domain, int(seed), int(k), method)
        for domain in config["datasets"]
        for seed in config["seeds"]
        for k in config["K"]
        for method in config["methods"]
    }
    top1_seed = defaultdict(list)
    top1_domain = defaultdict(list)
    direct_pair_seed = defaultdict(list)
    direct_pair_domain = defaultdict(list)
    train_bce_seed = defaultdict(list)
    train_bce_domain = defaultdict(list)
    observed = set()
    per_seed = defaultdict(list)
    per_domain = defaultdict(list)
    score_types = {}
    with args.input.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            score = float(row["pair_accuracy"])
            observed.add((row["holdout"], int(row["seed"]), int(row["K"]),
                          row["method"]))
            key = (int(row["K"]), row["method"])
            score_types[key] = row.get("score_type", "")
            direct_pair = row.get("direct_pair_accuracy") or (
                row["pair_accuracy"] if row.get("score_type") == "direct_pair_similarity" else "")
            if direct_pair:
                direct_pair_seed[key + (int(row["seed"]),)].append(float(direct_pair))
                direct_pair_domain[key + (row["holdout"],)].append(float(direct_pair))
            if row.get("support_train_bce"):
                train_bce = float(row["support_train_bce"])
                train_bce_seed[key + (int(row["seed"]),)].append(train_bce)
                train_bce_domain[key + (row["holdout"],)].append(train_bce)
            if row.get("top1_accuracy"):
                top1 = float(row["top1_accuracy"])
                top1_seed[key + (int(row["seed"]),)].append(top1)
                top1_domain[key + (row["holdout"],)].append(top1)
            per_seed[key + (int(row["seed"]),)].append(score)
            per_domain[key + (row["holdout"],)].append(score)
    missing = expected - observed
    if missing:
        raise ValueError(
            "Run is incomplete ({} result rows missing); do not summarize CIs yet."
            .format(len(missing)))

    grouped_overall = defaultdict(list)
    output_rows = []
    for (k, method, seed), values in per_seed.items():
        grouped_overall[(k, method)].append(mean(values))
    for (k, method), values in grouped_overall.items():
        avg, sd, low, high = _ci(values)
        output_rows.append({
            "scope": "mean_over_domains_per_seed",
            "holdout": "ALL", "K": k, "method": method,
            "n_seeds": len(values), "mean_pair_accuracy": avg,
            "seed_std": sd, "ci95_low": low, "ci95_high": high,
        })
    for (k, method, holdout), values in per_domain.items():
        avg, sd, low, high = _ci(values)
        output_rows.append({
            "scope": "single_domain_across_seeds",
            "holdout": holdout, "K": k, "method": method,
            "n_seeds": len(values), "mean_pair_accuracy": avg,
            "seed_std": sd, "ci95_low": low, "ci95_high": high,
        })
    for row in output_rows:
        key = (row["K"], row["method"])
        row["score_type"] = score_types[key]
        for metric, by_seed, by_domain in (
            ("top1_accuracy", top1_seed, top1_domain),
            ("direct_pair_accuracy", direct_pair_seed, direct_pair_domain),
            ("support_train_bce", train_bce_seed, train_bce_domain),
        ):
            if row["holdout"] == "ALL":
                blocks = [values for (k, method, seed), values in by_seed.items()
                          if (k, method) == key]
                values = [mean(block) for block in blocks if len(block) == len(config["datasets"])]
            else:
                values = by_domain[key + (row["holdout"],)]
            if len(values) == row["n_seeds"]:
                avg, _, low, high = _ci(values)
                ci_prefix = metric.removesuffix("_accuracy")
                row.update({f"mean_{metric}": avg, f"{ci_prefix}_ci95_low": low,
                            f"{ci_prefix}_ci95_high": high})
    fields = ["scope", "holdout", "K", "method", "n_seeds", "score_type",
              "mean_top1_accuracy", "top1_ci95_low", "top1_ci95_high",
              "mean_direct_pair_accuracy", "direct_pair_ci95_low", "direct_pair_ci95_high",
              "mean_support_train_bce", "support_train_bce_ci95_low", "support_train_bce_ci95_high",
              "mean_pair_accuracy", "seed_std", "ci95_low", "ci95_high"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(output_rows,
                                key=lambda row: (row["scope"], row["K"],
                                                 row["method"], row["holdout"])))
    print("Wrote summary to {}".format(output))


if __name__ == "__main__":
    main()
