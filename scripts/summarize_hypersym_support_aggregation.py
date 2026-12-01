"""Summarize paired mean-vs-top-k support aggregation results."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T95_9 = 2.2621571629


def mean(xs):
    return sum(xs) / len(xs)


def ci95(xs):
    avg = mean(xs)
    sd = math.sqrt(sum((x - avg) ** 2 for x in xs) / (len(xs) - 1))
    half = T95_9 * sd / math.sqrt(len(xs))
    return avg - half, avg + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/hypersym_support_aggregation_k10_seeds31_40.csv")
    parser.add_argument("--output", default="results/hypersym_support_aggregation_k10_seeds31_40_summary.json")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    source, target = Path(args.input), Path(args.output)
    if not source.is_absolute():
        source = ROOT / source
    if not target.is_absolute():
        target = ROOT / target
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    seeds = sorted({int(r["seed"]) for r in rows})
    domains = sorted({r["holdout"] for r in rows})
    if len(rows) != len(seeds) * len(domains) or len(seeds) != 10:
        raise ValueError("Expected a complete 10-seed set of folds")
    lookup = {(r["holdout"], int(r["seed"])): r for r in rows}
    suffix = f"top{args.top_k}"
    metric_pairs = {
        "accuracy_at_1": ("accuracy_at_1_mean", f"accuracy_at_1_{suffix}"),
        "pair_accuracy": ("pair_accuracy_mean", f"pair_accuracy_{suffix}"),
    }
    result = {"seeds": seeds, "domains": domains, "n_episodes": len(rows),
              "aggregation": f"mean over all 10 supports vs mean of the top {args.top_k} pair scores",
              "metrics": {}, "per_fold": []}
    for metric, (mean_key, top_key) in metric_pairs.items():
        seed_means_mean = [mean([float(lookup[(d, s)][mean_key]) for d in domains])
                           for s in seeds]
        seed_means_top = [mean([float(lookup[(d, s)][top_key]) for d in domains])
                          for s in seeds]
        deltas = [b - a for a, b in zip(seed_means_mean, seed_means_top)]
        low, high = ci95(deltas)
        low_mean, high_mean = ci95(seed_means_mean)
        low_top, high_top = ci95(seed_means_top)
        result["metrics"][metric] = {
            "mean_all_support": {"mean": mean(seed_means_mean),
                                 "ci95_low": low_mean, "ci95_high": high_mean},
            f"top_{args.top_k}_support_mean": {"mean": mean(seed_means_top),
                                 "ci95_low": low_top, "ci95_high": high_top},
            "paired_topk_minus_mean_pp": 100 * mean(deltas),
            "paired_delta_ci95_low_pp": 100 * low,
            "paired_delta_ci95_high_pp": 100 * high,
        }
    for domain in domains:
        row = {"holdout": domain}
        for metric, (mean_key, top_key) in metric_pairs.items():
            deltas = [float(lookup[(domain, s)][top_key]) -
                      float(lookup[(domain, s)][mean_key]) for s in seeds]
            low, high = ci95(deltas)
            row[f"{metric}_mean_topk_minus_mean_pp"] = 100 * mean(deltas)
            row[f"{metric}_delta_ci95_low_pp"] = 100 * low
            row[f"{metric}_delta_ci95_high_pp"] = 100 * high
        result["per_fold"].append(row)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for metric, data in result["metrics"].items():
        m, t = data["mean_all_support"], data[f"top_{args.top_k}_support_mean"]
        print("{}: mean={:.4f}, top{}={:.4f}, paired delta={:+.2f}pp (95% CI {:+.2f}..{:+.2f})".format(
            metric, m["mean"], args.top_k, t["mean"],
            data["paired_topk_minus_mean_pp"],
            data["paired_delta_ci95_low_pp"], data["paired_delta_ci95_high_pp"]))
    print("Per fold (top-k minus mean, pp):")
    for row in result["per_fold"]:
        print("  {}: top1 {:+.2f}, pair {:+.2f}".format(
            row["holdout"], row["accuracy_at_1_mean_topk_minus_mean_pp"],
            row["pair_accuracy_mean_topk_minus_mean_pp"]))
    print("Saved:", target)


if __name__ == "__main__":
    main()
