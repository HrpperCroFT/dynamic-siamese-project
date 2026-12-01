"""Rebuild the preliminary LOOCV report from completed, matched runs."""
import csv
import json
from pathlib import Path
from statistics import mean

from summarize_resnet18_comparison import _ci


ROOT = Path(__file__).resolve().parents[2] / "results"
BASE = "loocv_resnet18_k10_classification_25plus"
FINAL = "hypersym_cross_layer_k10_seed1-2-3-4-5_hyper-sym-classification_l4_to_l4_epochs10"
SEEDS = range(1, 6)
METRICS = ("top1_accuracy", "pair_accuracy", "direct_pair_accuracy")


def load(stem, reference=None):
    path = ROOT / (stem + ".csv")
    manifest = json.loads(path.with_suffix(".csv.manifest.json").read_text(
        encoding="utf-8"))["splits"]
    if reference is not None and manifest != reference:
        raise ValueError(f"Different episodes or source weights: {path.name}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for row in rows:
        domain, seed = row["holdout"], int(row["seed"])
        key = (domain, seed)
        method = data.setdefault(row["method"], {})
        if key in method or row["K"] != "10" or (
                row["checkpoint_sha256"] != manifest[domain]["checkpoint_sha256"]):
            raise ValueError(f"Unexpected episode in {path.name}: {key}")
        method[key] = row
    expected = {(domain, seed) for domain in manifest for seed in SEEDS}
    if not data or any(set(rows) != expected for rows in data.values()):
        raise ValueError(f"Incomplete run: {path.name}")
    return data, manifest


def interval(rows, metric, domains, reference=None):
    if not all(rows[domain, seed].get(metric) for domain in domains for seed in SEEDS):
        return "—"
    values = [
        mean(float(rows[domain, seed][metric]) -
             (float(reference[domain, seed][metric]) if reference is not None else 0)
             for domain in domains) * 100
        for seed in SEEDS
    ]
    avg, _, lo, hi = _ci(values)
    if reference is not None:
        return f"{avg:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    return f"{avg:.2f} [{lo:.2f}, {hi:.2f}]"


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def main():
    baseline, manifest = load(BASE)
    final = next(iter(load(FINAL, manifest)[0].values()))
    methods = {k: v for k, v in baseline.items() if k != "hyper-sym-classification"}
    methods["Hyper-Sym (10 epochs)"] = final
    domains = sorted(manifest)
    sections = [
        "# Preliminary six-domain LOOCV results",
        "K=10, 50 classes per domain, 10 query images per class, at least 25 "
        "images per eligible class. All matched rows reuse the E29 episodes and "
        "frozen ResNet-18 checkpoints. Baselines are from E29. The selected "
        "Hyper-Sym row comes from the E31 follow-up on those same episodes "
        "and uses layer4 for the generator and convolution, 10 support "
        "epochs at LR 0.0003, two kernels, 16 output channels per kernel, "
        "GAP, alpha initialization 0.1 and inference scale 1.",
        "Cells show mean [95% Student-t interval], in percent or percentage "
        "points for deltas. Intervals use five paired episode seeds, averaging "
        "the six fixed folds within each seed for overall estimates. They do "
        "not account for selecting configurations or comparing multiple "
        "methods. These are exploratory results on the internal benchmark.",
        "## Overall methods",
        table(["Method", "Accuracy@1", "Class-profile pair accuracy", "Direct pair accuracy"],
              [[name, *(interval(rows, m, domains) for m in METRICS)]
               for name, rows in sorted(methods.items(), key=lambda item: -mean(
                   float(r["top1_accuracy"]) for r in item[1].values()))]),
    ]
    for metric, title in zip(METRICS[:2], ("Accuracy@1", "Class-profile pair accuracy")):
        comparators = ("tsa-resnet18", "cosclf-rn18") if metric == METRICS[0] else (
            "tsa-resnet18", "relationgcn-full")
        candidates = {k: v for k, v in methods.items() if v is not final}
        fold_rows = []
        for domain in domains:
            scope = [domain]
            leader = max(candidates, key=lambda k: mean(
                float(candidates[k][domain, seed][metric]) for seed in SEEDS))
            fold_rows.append([domain, interval(final, metric, scope), *(
                interval(methods[k], metric, scope) for k in comparators),
                leader, interval(candidates[leader], metric, scope),
                *(interval(final, metric, scope, methods[k]) for k in comparators)])
        sections.extend([
            f"## {title} by fold",
            table(["Fold", "Hyper-Sym", *comparators, "Best comparator",
                   "Best comparator mean", *(f"Hyper-Sym minus {k}" for k in comparators)],
                  fold_rows + [["All", interval(final, metric, domains), *(
                      interval(methods[k], metric, domains) for k in comparators),
                      "tsa-resnet18", interval(methods["tsa-resnet18"], metric, domains),
                      *(interval(final, metric, domains, methods[k]) for k in comparators)]]),
        ])
    sections.extend([
        "## Direct Hyper-Sym pair accuracy by fold",
        table(["Fold", "Direct pair accuracy"],
              [[d, interval(final, METRICS[2], [d])] for d in domains]),
        "Direct pair ranking uses a single Hyper-Sym similarity per image "
        "pair. The common comparison instead uses cosine similarity between "
        "query class-score vectors. Direct scores have no same-definition "
        "entries for the other classifiers in E29.",
        "## Spatial and training-budget ablations",
    ])
    groups = {
        "E31 (application layer and epochs)": "hypersym_cross_layer_k10_seed1-2-3-4-5_hyper-sym-classification_l4_to_",
        "E32 (spatial downsampling)": "hypersym_spatial_downsample_k10_l3_",
        "E33 (residual refinements)": "hypersym_spatial_refinement_k10_l3_",
        "E34 (long adaptation)": "hypersym_long_adaptation_k10_l4_to_",
    }
    for title, prefix in groups.items():
        variants = []
        for path in sorted(ROOT.glob(prefix + "*.csv")):
            if path.stem.endswith("_summary"):
                continue
            data, _ = load(path.stem, manifest)
            for rows in data.values():
                epoch = next(iter(rows.values()))["adapt_epochs"]
                variants.append([path.stem.removeprefix(prefix), epoch,
                                 interval(rows, METRICS[0], domains),
                                 interval(rows, METRICS[2], domains)])
        sections.extend(["### " + title, table(
            ["Variant", "Epochs", "Accuracy@1", "Direct pair accuracy"], variants)])
    output = ROOT / "preliminary_loocv_summary.md"
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
