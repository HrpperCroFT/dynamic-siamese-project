"""Summarize query results from the support-only Hyper-Sym scale calibration."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def ci95(values):
    n = len(values)
    critical = {5: 2.7764451052, 10: 2.2621571629}.get(n)
    if critical is None:
        return "", ""
    avg = mean(values)
    sd = math.sqrt(sum((value - avg) ** 2 for value in values) / (n - 1))
    half = critical * sd / math.sqrt(n)
    return avg - half, avg + half


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, seeds):
    selected = [r for r in rows if int(r["seed"]) in seeds]
    per_seed = defaultdict(list)
    per_domain_seed = defaultdict(list)
    for r in selected:
        seed, domain = int(r["seed"]), r["holdout"]
        for name in ("query_top1_selected", "query_top1_scale_0_5",
                     "query_top1_scale_0_75", "query_top1_scale_1",
                     "query_top1_scale_0"):
            per_seed[(seed, name)].append(float(r[name]))
            per_domain_seed[(domain, seed, name)].append(float(r[name]))
    metric_names = ("query_top1_selected", "query_top1_scale_0_5",
                    "query_top1_scale_0_75", "query_top1_scale_1",
                    "query_top1_scale_0")
    metrics = {}
    for name in metric_names:
        seed_values = [mean(per_seed[(seed, name)]) for seed in seeds]
        low, high = ci95(seed_values)
        metrics[name] = {"mean": mean(seed_values), "ci95_low": low,
                         "ci95_high": high}
    deltas = {}
    for name in ("query_top1_selected", "query_top1_scale_0_5",
                 "query_top1_scale_0_75", "query_top1_scale_0"):
        delta_seed = [mean(per_seed[(seed, name)]) -
                      mean(per_seed[(seed, "query_top1_scale_1")])
                      for seed in seeds]
        low, high = ci95(delta_seed)
        deltas[name] = {"mean_pp": 100 * mean(delta_seed),
                        "ci95_low_pp": 100 * low if low != "" else "",
                        "ci95_high_pp": 100 * high if high != "" else ""}
    domain_rows = []
    domains = sorted({r["holdout"] for r in selected})
    for domain in domains:
        values = {}
        for name in metric_names:
            values[name] = mean([per_domain_seed[(domain, seed, name)][0]
                                 for seed in seeds])
        row = {
            "holdout": domain,
            "selected_scale_top1": values["query_top1_selected"],
            "fixed_1_top1": values["query_top1_scale_1"],
            "fixed_0_5_top1": values["query_top1_scale_0_5"],
            "fixed_0_75_top1": values["query_top1_scale_0_75"],
        }
        for label, metric in (("selected", "query_top1_selected"),
                              ("fixed_0_5", "query_top1_scale_0_5"),
                              ("fixed_0_75", "query_top1_scale_0_75")):
            delta_seed = [per_domain_seed[(domain, seed, metric)][0] -
                          per_domain_seed[(domain, seed, "query_top1_scale_1")][0]
                          for seed in seeds]
            low, high = ci95(delta_seed)
            row[f"{label}_minus_1_pp"] = 100 * mean(delta_seed)
            row[f"{label}_delta_ci95_low_pp"] = 100 * low if low != "" else ""
            row[f"{label}_delta_ci95_high_pp"] = 100 * high if high != "" else ""
        domain_rows.append(row)
    chosen = [float(r["selected_scale"]) for r in selected]
    return {
        "seeds": seeds,
        "n_episodes": len(selected),
        "metrics": metrics,
        "paired_deltas_vs_fixed_scale_1": deltas,
        "selected_scale_mean": mean(chosen),
        "selected_scale_median": sorted(chosen)[len(chosen) // 2],
        "selected_scale_counts": dict(sorted(Counter(chosen).items())),
        "domains": domain_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/hypersym_support_calibration_k10_10seeds.csv")
    parser.add_argument("--output", default="results/hypersym_support_calibration_k10_10seeds_summary.json")
    args = parser.parse_args()
    source = Path(args.input)
    target = Path(args.output)
    if not source.is_absolute():
        source = ROOT / source
    if not target.is_absolute():
        target = ROOT / target
    rows = read_rows(source)
    if len(rows) != 60:
        raise ValueError(f"Expected 60 episodes, found {len(rows)}")
    all_result = summarize(rows, list(range(1, 11)))
    fresh_result = summarize(rows, list(range(6, 11)))
    output = {
        "protocol": "per-episode scale selected on 2 held-out support examples/class; query labels used only for final evaluation",
        "all_10_seeds": all_result,
        "fresh_seeds_6_to_10": fresh_result,
        "warning": "Seeds 1-5 query episodes were previously inspected; seeds 6-10 are the new query split subset. Scale grid and procedure remain exploratory, not an independent preregistered replication.",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for title, result in (("All 10 seeds", all_result),
                          ("Fresh seeds 6-10", fresh_result)):
        print("\n" + title)
        for name, metric in result["metrics"].items():
            print(f"{name}: {metric['mean']:.4f} "
                  f"(95% CI {metric['ci95_low']:.4f}..{metric['ci95_high']:.4f})")
        print("Selected minus scale 1:",
              json.dumps(result["paired_deltas_vs_fixed_scale_1"]["query_top1_selected"]))
        print("Selected scales:", result["selected_scale_counts"])
        print("Per fold:")
        for domain in result["domains"]:
            print("  {}: selected={:.4f} (delta={:+.2f}pp), scale0.5={:.4f} (delta={:+.2f}pp), scale0.75={:.4f} (delta={:+.2f}pp), scale1={:.4f}".format(
                domain["holdout"], domain["selected_scale_top1"],
                domain["selected_minus_1_pp"], domain["fixed_0_5_top1"],
                domain["fixed_0_5_minus_1_pp"], domain["fixed_0_75_top1"],
                domain["fixed_0_75_minus_1_pp"], domain["fixed_1_top1"]))
    print("Saved:", target)


if __name__ == "__main__":
    main()
