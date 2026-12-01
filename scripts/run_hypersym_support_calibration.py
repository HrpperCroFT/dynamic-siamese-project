"""Choose Hyper-Sym's inference head scale on held-out support images."""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import cross_validate as cv
from analyze_hypersym_head_contribution import _logit_components
from dynamic_siamese import SiameseBaseline
from dynamic_siamese.networks import FrozenEpisodeFeatures
from dynamic_siamese.profiler import get_stats, reset_stats
from run_resnet18_comparison import (
    _load_target, _maps, _nested_episode, _seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="../../data")
    parser.add_argument("--base-split-manifest",
                        default="results/proto_routed_hyper_k10.csv.manifest.json")
    parser.add_argument("--datasets", default="cub,cars,dogs,flowers,nabirds,aircraft")
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--M-per-class", type=int, default=10)
    parser.add_argument("--eval-classes", type=int, default=50)
    parser.add_argument("--min-target-images-per-class", type=int, default=30)
    parser.add_argument("--calibration-per-class", type=int, default=2)
    parser.add_argument("--adapt-epochs", type=int, default=10)
    parser.add_argument("--lr-side", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-kernels", type=int, default=2)
    parser.add_argument("--out-ch", type=int, default=16)
    parser.add_argument("--feature-level", choices=("l1", "l2", "l3", "l4"), default="l4")
    parser.add_argument("--hyper-alpha-init", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", default="runs/loocv_resnet18_k5_k10")
    parser.add_argument("--output", default="results/hypersym_support_calibration_k10_10seeds.csv")
    parser.add_argument("--validation-output",
                        default="results/hypersym_support_calibration_k10_10seeds_validation.csv")
    parser.add_argument("--scales", default=",".join(
        [f"{i / 10:.1f}" for i in range(0, 21)] + ["2.5", "3.0"]))
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def split_support(supports, seed, calibration_count):
    rng = random.Random(42_000_000 + seed)
    train, calibration = {}, {}
    for cls, images in supports.items():
        if len(images) <= calibration_count:
            raise ValueError(f"Class {cls} has too few support images")
        order = list(range(len(images)))
        rng.shuffle(order)
        val_ids = set(order[:calibration_count])
        train[cls] = [image for i, image in enumerate(images) if i not in val_ids]
        calibration[cls] = [image for i, image in enumerate(images) if i in val_ids]
    return train, calibration


def top1(logits, labels):
    return float((logits.argmax(1) == labels).float().mean().item())


def main():
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    scales = [float(x) for x in args.scales.split(",") if x.strip()]
    if len(set(scales)) != len(scales) or not scales:
        raise ValueError("Scale values must be nonempty and unique")
    if args.calibration_per_class < 1 or args.K <= args.calibration_per_class:
        raise ValueError("Need at least one adaptation support and one calibration support")

    def project_path(value):
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    data_root = project_path(args.data_root)
    base_manifest_path = project_path(args.base_split_manifest)
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    base_splits = base_manifest.get("splits", {})
    output = project_path(args.output)
    validation_output = project_path(args.validation_output)
    manifest_output = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or validation_output.exists() or manifest_output.exists():
        raise FileExistsError("Calibration output already exists; choose new output paths")

    config = {
        "datasets": datasets, "seeds": seeds, "K": args.K,
        "M_per_class": args.M_per_class, "eval_classes": args.eval_classes,
        "min_target_images_per_class": args.min_target_images_per_class,
        "adapt_support_per_class": args.K - args.calibration_per_class,
        "calibration_per_class": args.calibration_per_class,
        "adapt_epochs": args.adapt_epochs, "lr_side": args.lr_side,
        "batch_size": args.batch_size, "feature_level": args.feature_level,
        "n_kernels": args.n_kernels, "out_ch": args.out_ch,
        "alpha_init": args.hyper_alpha_init, "scales": scales,
        "device": args.device, "source_manifest": str(base_manifest_path),
        "calibration_rule": "maximize support-calibration top-1; ties choose scale closest to 1 then lower scale",
        "query_policy": "query labels are only used for final metrics, never for scale choice",
    }
    manifest_output.write_text(json.dumps({"config": config, "splits": {}}, indent=2),
                               encoding="utf-8")

    result_fields = ["holdout", "seed", "K", "adapt_shots", "calibration_shots",
                     "val_top1_at_selected_scale", "selected_scale", "trained_alpha",
                     "query_top1_selected", "query_top1_scale_0", "query_top1_scale_0_5",
                     "query_top1_scale_0_75", "query_top1_scale_1", "adapt_epochs",
                     "optimizer_updates", "train_time_s", "checkpoint_sha256"]
    validation_fields = ["holdout", "seed", "scale", "support_validation_top1",
                         "selected", "n_validation_queries"]
    result_rows, validation_rows, split_manifest = [], [], {}
    write_rows(output, result_rows, result_fields)
    write_rows(validation_output, validation_rows, validation_fields)

    for holdout in datasets:
        print(f"Fold: {holdout}", flush=True)
        target = _load_target(str(data_root), holdout)
        checkpoint_path = project_path(args.checkpoint_dir) / f"baseline_loo_{holdout}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        fold = base_splits.get(holdout, {})
        split_manifest[holdout] = {
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
            "seed_episodes": {},
        }

        for seed in seeds:
            _seed(seed)
            base_indices = fold.get("seed_episodes", {}).get(str(seed))
            episode, used = _nested_episode(
                target, [args.K], args.M_per_class, seed,
                args.eval_classes, base_indices=base_indices,
                min_images_per_class=args.min_target_images_per_class)
            supports = {cls: entry["support_by_k"][args.K]
                        for cls, entry in episode.items()}
            queries = _maps(episode, "query")
            train_supports, calibration_queries = split_support(
                supports, seed, args.calibration_per_class)
            all_images = [image for cls in supports
                          for image in supports[cls] + queries[cls]]
            base_model = SiameseBaseline(embedding_dim=128, pretrained=False)
            baseline_init_rng = torch.get_rng_state()
            base_model.tower.load_state_dict(checkpoint["tower"])
            base_model.emb_head.load_state_dict(checkpoint["head"])
            base_model = base_model.to(args.device).eval()
            cache = FrozenEpisodeFeatures(
                base_model.tower, args.device, all_images,
                levels=(args.feature_level,))

            _seed(seed)
            torch.set_rng_state(baseline_init_rng)
            model = cv.build_from_baseline("hyper-sym", checkpoint, argparse.Namespace(
                n_kernels=args.n_kernels, feature_level=args.feature_level,
                out_ch=args.out_ch, device=args.device,
                hyper_alpha_init=args.hyper_alpha_init, hyper_head_pooling="gap"))
            adapt_args = argparse.Namespace(
                device=args.device, lr_side=args.lr_side, adapt_epochs=args.adapt_epochs,
                adapt_scheduler="none", batch_size=args.batch_size,
                cache_frozen_pair_features=True, max_adapt_pos_pairs_per_class=0,
            )
            reset_stats()
            model = cv.adapt_model(model, train_supports, adapt_args, "hyper-sym",
                                   feature_cache=cache)
            stats = get_stats()
            model.eval()
            alpha = float(model.combine_alpha.detach().cpu().item())

            val_cos, val_head, _, val_labels = _logit_components(
                model, train_supports, calibration_queries, cache, args.device)
            val_scores = {}
            for scale in scales:
                val_scores[scale] = top1(
                    val_cos + scale * alpha * val_head, val_labels)
            best_val = max(val_scores.values())
            selected = min((scale for scale, score in val_scores.items()
                            if abs(score - best_val) < 1e-12),
                           key=lambda scale: (abs(scale - 1.0), scale))
            for scale in scales:
                validation_rows.append({
                    "holdout": holdout, "seed": seed, "scale": scale,
                    "support_validation_top1": val_scores[scale],
                    "selected": int(scale == selected),
                    "n_validation_queries": len(val_labels),
                })

            query_cos, query_head, _, query_labels = _logit_components(
                model, supports, queries, cache, args.device)
            query_metrics = {
                scale: top1(query_cos + scale * alpha * query_head, query_labels)
                for scale in (0.0, 0.5, 0.75, 1.0, selected)
            }
            result_rows.append({
                "holdout": holdout, "seed": seed, "K": args.K,
                "adapt_shots": args.K - args.calibration_per_class,
                "calibration_shots": args.calibration_per_class,
                "val_top1_at_selected_scale": val_scores[selected],
                "selected_scale": selected, "trained_alpha": alpha,
                "query_top1_selected": query_metrics[selected],
                "query_top1_scale_0": query_metrics[0.0],
                "query_top1_scale_0_5": query_metrics[0.5],
                "query_top1_scale_0_75": query_metrics[0.75],
                "query_top1_scale_1": query_metrics[1.0],
                "adapt_epochs": stats.get("adapt_epochs", args.adapt_epochs),
                "optimizer_updates": stats.get("optimizer_updates", ""),
                "train_time_s": stats.get("train_time_s", ""),
                "checkpoint_sha256": sha256(checkpoint_path),
            })

            # Store source indices and the train/calibration split for every episode.
            index_entry = used
            for cls in index_entry:
                original = index_entry[cls]["support_indices"]
                source_cls = cls
                image_to_position = {id(image): i for i, image in enumerate(supports[cls])}
                train_pos = [image_to_position[id(image)] for image in train_supports[cls]]
                val_pos = [image_to_position[id(image)] for image in calibration_queries[cls]]
                index_entry[cls]["adapt_support_indices"] = [original[i] for i in train_pos]
                index_entry[cls]["calibration_indices"] = [original[i] for i in val_pos]
                index_entry[cls]["source_class"] = str(index_entry[cls]["source_class"])
            split_manifest[holdout]["seed_episodes"][str(seed)] = index_entry
            write_rows(output, result_rows, result_fields)
            write_rows(validation_output, validation_rows, validation_fields)
            manifest_output.write_text(json.dumps({
                "config": config, "splits": split_manifest,
            }, indent=2), encoding="utf-8")
            print("  seed={} selected={:.1f} val={:.3f} query={:.3f} (s=1:{:.3f})".format(
                seed, selected, val_scores[selected], query_metrics[selected],
                query_metrics[1.0]), flush=True)

    print(f"Saved {len(result_rows)} episodes to {output}", flush=True)
    print(f"Saved validation scale grid to {validation_output}", flush=True)


if __name__ == "__main__":
    main()
