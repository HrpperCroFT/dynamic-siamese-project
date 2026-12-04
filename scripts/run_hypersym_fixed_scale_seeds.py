"""Evaluate preregistered Hyper-Sym inference scales on new LOOCV seeds."""
import argparse
import csv
import hashlib
import json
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
from run_resnet18_comparison import _load_target, _maps, _nested_episode, _seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="../../data")
    parser.add_argument("--source-manifest", default="results/proto_routed_hyper_k10.csv.manifest.json")
    parser.add_argument("--datasets", default="cub,cars,dogs,flowers,nabirds,aircraft")
    parser.add_argument("--seeds", default="11,12,13,14,15,16,17,18,19,20")
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--M-per-class", type=int, default=10)
    parser.add_argument("--eval-classes", type=int, default=50)
    parser.add_argument("--min-target-images-per-class", type=int, default=30)
    parser.add_argument("--adapt-epochs", type=int, default=10)
    parser.add_argument("--lr-side", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-kernels", type=int, default=2)
    parser.add_argument("--out-ch", type=int, default=16)
    parser.add_argument("--feature-level", choices=("l1", "l2", "l3", "l4"), default="l4")
    parser.add_argument("--alpha-init", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", default="runs/loocv_resnet18_k5_k10")
    parser.add_argument("--output", default="results/hypersym_alpha_scale_k10_seeds11_20.csv")
    parser.add_argument("--primary-scale", choices=("0.5", "0.75"), default="0.5",
                        help="Mark the predeclared scale compared with 1.0")
    return parser.parse_args()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    def project_path(value):
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    data_root = project_path(args.data_root)
    source_manifest_path = project_path(args.source_manifest)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    output = project_path(args.output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Output already exists; choose another --output path")

    config = {
        "datasets": datasets, "seeds": seeds, "K": args.K,
        "M_per_class": args.M_per_class, "eval_classes": args.eval_classes,
        "min_target_images_per_class": args.min_target_images_per_class,
        "adapt_epochs": args.adapt_epochs, "lr_side": args.lr_side,
        "batch_size": args.batch_size, "n_kernels": args.n_kernels,
        "out_ch": args.out_ch, "feature_level": args.feature_level,
        "alpha_init": args.alpha_init, "scales_tested_fixed": [0.0, 0.5, 0.75, 1.0],
        "primary_fixed_scale_vs_1": args.primary_scale,
        "device": args.device, "source_manifest": str(source_manifest_path),
        "protocol": "all K support images used for adaptation; scale is fixed before these new seeds; query labels used only for evaluation",
    }
    fields = ["holdout", "seed", "K", "M_per_class", "n_classes", "n_queries",
              "alpha", "top1_scale_0", "top1_scale_0_5", "top1_scale_0_75",
              "top1_scale_1", "adapt_epochs", "optimizer_updates", "train_time_s",
              "checkpoint_sha256"]
    rows, split_manifest = [], {}
    write(output, rows, fields)
    manifest_path.write_text(json.dumps({
        "config": config, "source_checkpoint_manifest": str(source_manifest_path),
        "splits": split_manifest,
    }, indent=2), encoding="utf-8")

    for holdout in datasets:
        print(f"Fold: {holdout}", flush=True)
        target = _load_target(str(data_root), holdout)
        checkpoint_path = project_path(args.checkpoint_dir) / f"baseline_loo_{holdout}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_hash = digest(checkpoint_path)
        split_manifest[holdout] = {
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
            "seed_episodes": {},
        }
        for seed in seeds:
            _seed(seed)
            episode, indices = _nested_episode(
                target, [args.K], args.M_per_class, seed, args.eval_classes,
                min_images_per_class=args.min_target_images_per_class)
            supports = {cls: entry["support_by_k"][args.K]
                        for cls, entry in episode.items()}
            queries = _maps(episode, "query")
            images = [image for cls in supports
                      for image in supports[cls] + queries[cls]]
            base_model = SiameseBaseline(embedding_dim=128, pretrained=False)
            baseline_init_rng = torch.get_rng_state()
            base_model.tower.load_state_dict(checkpoint["tower"])
            base_model.emb_head.load_state_dict(checkpoint["head"])
            base_model = base_model.to(args.device).eval()
            cache = FrozenEpisodeFeatures(
                base_model.tower, args.device, images,
                levels=(args.feature_level,))

            _seed(seed)
            torch.set_rng_state(baseline_init_rng)
            model = cv.build_from_baseline("hyper-sym", checkpoint, argparse.Namespace(
                n_kernels=args.n_kernels, feature_level=args.feature_level,
                out_ch=args.out_ch, device=args.device,
                hyper_alpha_init=args.alpha_init, hyper_head_pooling="gap"))
            adapt_args = argparse.Namespace(
                device=args.device, lr_side=args.lr_side, adapt_epochs=args.adapt_epochs,
                adapt_scheduler="none", batch_size=args.batch_size,
                cache_frozen_pair_features=True, max_adapt_pos_pairs_per_class=0,
            )
            reset_stats()
            model = cv.adapt_model(model, supports, adapt_args, "hyper-sym",
                                   feature_cache=cache)
            stats = get_stats()
            model.eval()
            cosine, head, _, labels = _logit_components(
                model, supports, queries, cache, args.device)
            alpha = float(model.combine_alpha.detach().cpu().item())
            accuracies = {}
            for scale in (0.0, 0.5, 0.75, 1.0):
                logits = cosine + scale * alpha * head
                accuracies[scale] = float(
                    (logits.argmax(1) == labels).float().mean().item())
            rows.append({
                "holdout": holdout, "seed": seed, "K": args.K,
                "M_per_class": args.M_per_class, "n_classes": len(supports),
                "n_queries": len(labels), "alpha": alpha,
                "top1_scale_0": accuracies[0.0],
                "top1_scale_0_5": accuracies[0.5],
                "top1_scale_0_75": accuracies[0.75],
                "top1_scale_1": accuracies[1.0],
                "adapt_epochs": stats.get("adapt_epochs", args.adapt_epochs),
                "optimizer_updates": stats.get("optimizer_updates", ""),
                "train_time_s": stats.get("train_time_s", ""),
                "checkpoint_sha256": checkpoint_hash,
            })
            split_manifest[holdout]["seed_episodes"][str(seed)] = indices
            write(output, rows, fields)
            manifest_path.write_text(json.dumps({
                "config": config, "source_checkpoint_manifest": str(source_manifest_path),
                "splits": split_manifest,
            }, indent=2), encoding="utf-8")
            print("  seed={} s={} {:.4f} vs s=1 {:.4f} (alpha={:.3f})".format(
                seed, args.primary_scale, accuracies[float(args.primary_scale)],
                accuracies[1.0], alpha), flush=True)
    print(f"Saved {len(rows)} episode rows to {output}", flush=True)


if __name__ == "__main__":
    main()
