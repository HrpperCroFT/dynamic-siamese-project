"""Summarize fixed Hyper-Sym scale comparisons on fresh seeds."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T95_9 = 2.2621571629


def mean(values):
    return sum(values) / len(values)


def ci95(values):
    avg = mean(values)
    sd = math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))
    half = T95_9 * sd / math.sqrt(len(values))
    return avg - half, avg + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/hypersym_alpha_scale_k10_seeds11_20.csv")
    parser.add_argument("--output", default="results/hypersym_alpha_scale_k10_seeds11_20_summary.json")
    args = parser.parse_args()
    source, target = Path(args.input), Path(args.output)
    if not source.is_absolute():
        source = ROOT / source
    if not target.is_absolute():
        target = ROOT / target
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    seeds = sorted({int(row["seed"]) for row in rows})
    domains = sorted({row["holdout"] for row in rows})
    if len(rows) != len(seeds) * len(domains) or len(seeds) != 10:
        raise ValueError("Expected complete fold × 10-seed results")
    lookup = {(r["holdout"], int(r["seed"])): r for r in rows}

    def metric(key):
        seed_means = [mean([float(lookup[(domain, seed)][key])
                            for domain in domains]) for seed in seeds]
        low, high = ci95(seed_means)
        return {"mean": mean(seed_means), "ci95_low": low,
                "ci95_high": high, "seed_means": seed_means}

    result = {
        "seeds": seeds,
        "n_folds": len(domains),
        "n_episodes": len(rows),
        "metrics": {
            "scale_0": metric("top1_scale_0"),
            "scale_0_5": metric("top1_scale_0_5"),
            "scale_0_75": metric("top1_scale_0_75"),
            "scale_1": metric("top1_scale_1"),
        },
        "paired_deltas_vs_scale_1": {},
        "per_fold": [],
        "protocol": "All 10 support images were used for adaptation. Scales were fixed before evaluating these fresh seeds.",
    }
    for scale, key in (("0.5", "top1_scale_0_5"),
                       ("0.75", "top1_scale_0_75"),
                       ("0", "top1_scale_0")):
        deltas = [mean([float(lookup[(domain, seed)][key]) -
                        float(lookup[(domain, seed)]["top1_scale_1"])
                        for domain in domains]) for seed in seeds]
        low, high = ci95(deltas)
        result["paired_deltas_vs_scale_1"][scale] = {
            "mean_pp": 100 * mean(deltas), "ci95_low_pp": 100 * low,
            "ci95_high_pp": 100 * high, "seed_deltas_pp": [100 * x for x in deltas],
        }
    for domain in domains:
        row = {"holdout": domain}
        for scale, key in (("0.5", "top1_scale_0_5"),
                           ("0.75", "top1_scale_0_75"),
                           ("1", "top1_scale_1")):
            values = [float(lookup[(domain, seed)][key]) for seed in seeds]
            low, high = ci95(values)
            row[f"scale_{scale}_mean"] = mean(values)
            row[f"scale_{scale}_ci95_low"] = low
            row[f"scale_{scale}_ci95_high"] = high
        for scale, key in (("0.5", "top1_scale_0_5"),
                           ("0.75", "top1_scale_0_75")):
            deltas = [float(lookup[(domain, seed)][key]) -
                      float(lookup[(domain, seed)]["top1_scale_1"])
                      for seed in seeds]
            low, high = ci95(deltas)
            row[f"scale_{scale}_delta_pp"] = 100 * mean(deltas)
            row[f"scale_{scale}_delta_ci95_low_pp"] = 100 * low
            row[f"scale_{scale}_delta_ci95_high_pp"] = 100 * high
        result["per_fold"].append(row)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Scale means (95% CI over 10 seed means):")
    for scale, key in (("0", "scale_0"), ("0.5", "scale_0_5"),
                       ("0.75", "scale_0_75"), ("1", "scale_1")):
        m = result["metrics"][key]
        print(f"  {scale}: {m['mean']:.4f} [{m['ci95_low']:.4f}, {m['ci95_high']:.4f}]")
    for scale in ("0.5", "0.75"):
        d = result["paired_deltas_vs_scale_1"][scale]
        print("  paired {} - 1: {:+.2f} pp [{:+.2f}, {:+.2f}]".format(
            scale, d["mean_pp"], d["ci95_low_pp"], d["ci95_high_pp"]))
    print("Per fold (delta pp vs scale 1):")
    for row in result["per_fold"]:
        print("  {}: s=.5 {:+.2f}; s=.75 {:+.2f}".format(
            row["holdout"], row["scale_0.5_delta_pp"],
            row["scale_0.75_delta_pp"]))
    print("Saved:", target)


if __name__ == "__main__":
    main()
