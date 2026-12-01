"""Summarize the per-query Hyper-Sym head contribution diagnostic."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def ci95(values):
    # Student t critical value for five paired seeds (df=4).
    if len(values) != 5:
        return "", ""
    avg = mean(values)
    sd = math.sqrt(sum((x - avg) ** 2 for x in values) / (len(values) - 1))
    half = 2.7764451051977987 * sd / math.sqrt(len(values))
    return avg - half, avg + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/hypersym_head_contribution_k10.csv")
    parser.add_argument("--control", default="results/proto_routed_hyper_k10.csv")
    parser.add_argument("--output", default="results/hypersym_head_contribution_k10_summary.csv")
    args = parser.parse_args()
    input_path = Path(args.input)
    control_path = Path(args.control)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not control_path.is_absolute():
        control_path = ROOT / control_path
    rows = read_csv(input_path)

    episodes = defaultdict(list)
    for row in rows:
        episodes[(row["holdout"], int(row["seed"]))].append(row)
    controls = {(r["holdout"], int(r["seed"])): r for r in read_csv(control_path)
                if r["method"] == "hyper-sym-classification"}

    episode_summary = []
    for (domain, seed), items in sorted(episodes.items()):
        count = len(items)
        cosine = mean([int(r["cosine_correct"]) for r in items])
        full = mean([int(r["hypersym_correct"]) for r in items])
        fixed = sum(int(r["fixed_error"]) for r in items)
        introduced = sum(int(r["introduced_error"]) for r in items)
        changed = sum(int(r["decision_changed"]) for r in items)
        alpha = mean([float(r["alpha"]) for r in items])
        control = controls.get((domain, seed))
        saved_full = float(control["top1_accuracy"]) if control else float("nan")
        episode_summary.append({
            "holdout": domain, "seed": seed, "n_queries": count,
            "cosine_top1": cosine, "hypersym_top1": full,
            "delta_pp": 100 * (full - cosine),
            "fixed_errors": fixed, "introduced_errors": introduced,
            "net_fixed_errors": fixed - introduced,
            "changed_decisions": changed,
            "mean_alpha": alpha,
            "saved_E18_top1": saved_full,
            "reconstruction_delta_pp": 100 * (full - saved_full),
        })

    domains = sorted({r["holdout"] for r in episode_summary})
    seeds = sorted({r["seed"] for r in episode_summary})
    by_seed = defaultdict(list)
    for row in episode_summary:
        by_seed[row["seed"]].append(row)
    delta_by_seed = [mean([r["delta_pp"] for r in by_seed[s]]) for s in seeds]
    ci_low, ci_high = ci95(delta_by_seed)
    overall = {
        "n_episodes": len(episode_summary),
        "n_queries": len(rows),
        "n_domains": len(domains),
        "n_seeds": len(seeds),
        "cosine_top1": mean([r["cosine_top1"] for r in episode_summary]),
        "hypersym_top1": mean([r["hypersym_top1"] for r in episode_summary]),
        "delta_pp": mean([r["delta_pp"] for r in episode_summary]),
        "delta_ci95_low_pp": ci_low,
        "delta_ci95_high_pp": ci_high,
        "fixed_errors": sum(r["fixed_errors"] for r in episode_summary),
        "introduced_errors": sum(r["introduced_errors"] for r in episode_summary),
        "net_fixed_errors": sum(r["net_fixed_errors"] for r in episode_summary),
        "changed_decisions": sum(r["changed_decisions"] for r in episode_summary),
        "changed_decisions_pct": 100 * sum(r["changed_decisions"] for r in episode_summary) / len(rows),
        "mean_alpha": mean([r["mean_alpha"] for r in episode_summary]),
        "saved_E18_top1": mean([r["saved_E18_top1"] for r in episode_summary]),
        "reconstruction_delta_pp": mean([r["reconstruction_delta_pp"] for r in episode_summary]),
    }

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(episode_summary[0])
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(episode_summary)
    summary_path = out_path.with_name(out_path.stem + "_overall.json")
    summary_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")

    print("Domain means (percentage points unless accuracy):")
    for domain in domains:
        group = [r for r in episode_summary if r["holdout"] == domain]
        print("{} cosine={:.4f} Hyper-Sym={:.4f} delta={:+.2f}pp fixed={} introduced={} changed={}".format(
            domain, mean([r["cosine_top1"] for r in group]),
            mean([r["hypersym_top1"] for r in group]),
            mean([r["delta_pp"] for r in group]),
            sum(r["fixed_errors"] for r in group),
            sum(r["introduced_errors"] for r in group),
            sum(r["changed_decisions"] for r in group)))
    print("Overall:", json.dumps(overall, sort_keys=True))
    print("Saved:", out_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
