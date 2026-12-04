"""Summarize benchmark CSVs using paired seed-level 95% t intervals."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


# Two-sided 95% Student-t critical values (df = n - 1), for n = 2..30.
T_CRITICAL_95 = {
    2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
    8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201,
    13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131, 17: 2.120,
    18: 2.110, 19: 2.101, 20: 2.093, 21: 2.086, 22: 2.080,
    23: 2.074, 24: 2.069, 25: 2.064, 26: 2.060, 27: 2.056,
    28: 2.052, 29: 2.048, 30: 2.045,
}


def _mean_ci(values):
    values = list(values)
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], float("nan")
    critical = T_CRITICAL_95.get(len(values), 1.96)
    ci = critical * statistics.stdev(values) / math.sqrt(len(values))
    return statistics.mean(values), ci


def summarize(input_path, output_path):
    input_path = Path(input_path)
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No result rows found in {}".format(input_path))

    config_path = input_path.with_suffix(input_path.suffix + ".config.json")
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected = {
            (target, str(shot), int(seed), arch)
            for target in config["target_roots"]
            for shot in config["shots"]
            for seed in config["seeds"]
            for arch in config["architectures"]
        }
        observed = {
            (row["target"], str(row["shots"]), int(row["seed"]), row["arch"])
            for row in rows
        }
        missing = expected - observed
        if missing:
            raise ValueError(
                "Refusing to summarize incomplete run: {} target/shot/seed/"
                "architecture blocks are missing ({} expected, {} found)."
                .format(len(missing), len(expected), len(observed)))
        wrong_episode_counts = [
            (row["target"], row["shots"], row["seed"], row["arch"],
             row["episodes"])
            for row in rows
            if int(row["episodes"]) != int(config["episodes_per_seed"])
        ]
        if wrong_episode_counts:
            raise ValueError("Some rows have fewer episodes than the saved run config")

    by_cell = defaultdict(dict)
    for row in rows:
        key = (row["benchmark"], row["target"], row["arch"], str(row["shots"]))
        seed = row["seed"]
        if seed in by_cell[key]:
            raise ValueError("Duplicate seed {} for {}".format(seed, key))
        by_cell[key][seed] = {
            "top1": float(row["top1_accuracy_mean"]),
            "pair": float(row["pair_accuracy_mean"]),
            "direct": (float(row["direct_pair_accuracy_mean"])
                       if row.get("direct_pair_accuracy_mean") else None),
            "episodes": int(row["episodes"]),
        }

    out_rows = []
    macro_by_seed = defaultdict(dict)
    for (benchmark, target, arch, shots), seed_rows in sorted(by_cell.items()):
        seeds = sorted(seed_rows)
        top1_mean, top1_ci = _mean_ci(seed_rows[s]["top1"] for s in seeds)
        pair_mean, pair_ci = _mean_ci(seed_rows[s]["pair"] for s in seeds)
        direct_mean, direct_ci = _mean_ci(
            seed_rows[s]["direct"] for s in seeds if seed_rows[s]["direct"] is not None)
        out_rows.append({
            "benchmark": benchmark, "scope": target, "arch": arch,
            "shots": shots, "n_seeds": len(seeds),
            "episodes_per_seed": min(seed_rows[s]["episodes"] for s in seeds),
            "top1_seed_mean": top1_mean, "top1_seed_ci95": top1_ci,
            "pair_seed_mean": pair_mean, "pair_seed_ci95": pair_ci,
            "direct_pair_seed_mean": direct_mean, "direct_pair_seed_ci95": direct_ci,
        })
        macro_key = (benchmark, arch, shots)
        for seed in seeds:
            macro_by_seed[macro_key].setdefault(seed, []).append(seed_rows[seed])

    for (benchmark, arch, shots), seeds in sorted(macro_by_seed.items()):
        top1_by_seed = {
            seed: statistics.mean(row["top1"] for row in cell_rows)
            for seed, cell_rows in seeds.items()
        }
        pair_by_seed = {
            seed: statistics.mean(row["pair"] for row in cell_rows)
            for seed, cell_rows in seeds.items()
        }
        top1_mean, top1_ci = _mean_ci(top1_by_seed.values())
        pair_mean, pair_ci = _mean_ci(pair_by_seed.values())
        direct_mean, direct_ci = _mean_ci(
            statistics.mean(row["direct"] for row in cell_rows)
            for cell_rows in seeds.values() if all(row["direct"] is not None for row in cell_rows))
        out_rows.append({
            "benchmark": benchmark, "scope": "macro_targets", "arch": arch,
            "shots": shots, "n_seeds": len(seeds),
            "episodes_per_seed": "paired target macro-average",
            "top1_seed_mean": top1_mean, "top1_seed_ci95": top1_ci,
            "pair_seed_mean": pair_mean, "pair_seed_ci95": pair_ci,
            "direct_pair_seed_mean": direct_mean, "direct_pair_seed_ci95": direct_ci,
        })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    return out_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    rows = summarize(args.input, args.output)
    print("Wrote {} seed-level summaries to {}".format(len(rows), args.output))


if __name__ == "__main__":
    main()
