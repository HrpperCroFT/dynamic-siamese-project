"""Post-hoc, diagnostic sweep of the Hyper-Sym dynamic-head multiplier."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def ci95(values):
    if len(values) != 5:
        return "", ""
    avg = mean(values)
    sd = math.sqrt(sum((value - avg) ** 2 for value in values) / 4)
    half = 2.7764451051977987 * sd / math.sqrt(5)
    return avg - half, avg + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/hypersym_head_logits_k10.pt")
    parser.add_argument("--output", default="results/hypersym_alpha_scale_k10.csv")
    parser.add_argument("--scales", default=",".join(str(x) for x in DEFAULT_SCALES))
    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    scales = [float(value) for value in args.scales.split(",")]
    artifact = torch.load(input_path, map_location="cpu", weights_only=False)
    episodes = artifact["episodes"]
    if len(episodes) != 30:
        raise ValueError(f"Expected 30 complete episodes, found {len(episodes)}")

    by_episode = {}
    for scale in scales:
        for episode in episodes:
            scores = (episode["cosine_logits"] +
                      scale * episode["alpha"] * episode["raw_head_logits"])
            accuracy = (scores.argmax(1) == episode["labels"]).float().mean().item()
            by_episode[(scale, episode["holdout"], int(episode["seed"]))] = accuracy

    domains = sorted({episode["holdout"] for episode in episodes})
    seeds = sorted({int(episode["seed"]) for episode in episodes})
    rows = []
    for scale in scales:
        domain_means = {}
        for domain in domains:
            values = [by_episode[(scale, domain, seed)] for seed in seeds]
            domain_means[domain] = mean(values)
            low, high = ci95(values)
            rows.append({
                "scale": scale, "holdout": domain,
                "episodes": len(values), "accuracy_at_1": mean(values),
                "seed_ci95_low": low, "seed_ci95_high": high,
                "delta_vs_scale_1_pp": 100 * (mean(values) -
                    mean([by_episode[(1.0, domain, seed)] for seed in seeds])),
            })
        seed_means = [mean([by_episode[(scale, domain, seed)] for domain in domains])
                      for seed in seeds]
        low, high = ci95(seed_means)
        paired_delta = [seed_means[i] - mean([
            by_episode[(1.0, domain, seed)] for domain in domains])
                        for i, seed in enumerate(seeds)]
        delta_low, delta_high = ci95(paired_delta)
        rows.append({
            "scale": scale, "holdout": "ALL_DOMAINS",
            "episodes": len(episodes), "accuracy_at_1": mean(seed_means),
            "seed_ci95_low": low, "seed_ci95_high": high,
            "delta_vs_scale_1_pp": 100 * mean(paired_delta),
            "delta_ci95_low_pp": 100 * delta_low if delta_low != "" else "",
            "delta_ci95_high_pp": 100 * delta_high if delta_high != "" else "",
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["scale", "holdout", "episodes", "accuracy_at_1", "seed_ci95_low",
              "seed_ci95_high", "delta_vs_scale_1_pp", "delta_ci95_low_pp",
              "delta_ci95_high_pp"]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "source_logits": str(input_path),
        "source_manifest": artifact.get("source_manifest"),
        "scales": scales,
        "interpretation": "post-hoc diagnostic only; target query labels were used for evaluation, so this sweep must not be used to select a deployment scale",
        "aggregation": "mean over six domains per seed, then mean and t-based 95% CI over five seeds",
    }
    output_path.with_suffix(output_path.suffix + ".json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print("scale  accuracy@1  delta vs scale 1 (pp)  seed-level 95% CI")
    for scale in scales:
        row = next(r for r in rows if r["scale"] == scale and r["holdout"] == "ALL_DOMAINS")
        print("{:<5}  {:.4f}      {:+.2f}                  {} .. {}".format(
            scale, row["accuracy_at_1"], row["delta_vs_scale_1_pp"],
            row["seed_ci95_low"], row["seed_ci95_high"]))
    print("Saved:", output_path)
    print("Saved:", output_path.with_suffix(output_path.suffix + ".json"))


if __name__ == "__main__":
    main()
