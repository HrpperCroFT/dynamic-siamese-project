"""Compare mean vs top-k support-score aggregation for Hyper-Sym."""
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
import torch.nn.functional as F

import cross_validate as cv
from benchmark_episode_runner import _classification_pair_accuracy, _flatten_queries
from dynamic_siamese import SiameseBaseline
from dynamic_siamese.networks import FrozenEpisodeFeatures
from dynamic_siamese.profiler import get_stats, reset_stats
from run_resnet18_comparison import _load_target, _maps, _nested_episode, _seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="../../data")
    parser.add_argument("--source-manifest", default="results/proto_routed_hyper_k10.csv.manifest.json")
    parser.add_argument("--datasets", default="cub,cars,dogs,flowers,nabirds,aircraft")
    parser.add_argument("--seeds", default="31,32,33,34,35,36,37,38,39,40")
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
    parser.add_argument("--head-scale", type=float, default=1.0,
                        help="Fixed multiplier for the adapted dynamic-head contribution")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", default="runs/loocv_resnet18_k5_k10")
    parser.add_argument("--output", default="results/hypersym_support_aggregation_k10_seeds31_40.csv")
    return parser.parse_args()


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@torch.no_grad()
def _class_logits(model, supports, queries, cache, device, top_k, head_scale):
    classes, support_images, _, query_images, labels = _flatten_queries(supports, queries)
    pooled, maps = cache.get(support_images + query_images, model.feature_level)
    support_count = len(support_images)
    support_maps, query_maps = maps[:support_count], maps[support_count:]
    support_z, query_z = pooled[:support_count], pooled[support_count:]
    kernels = model.kernel_gen(maps, pooled)
    support_kernels, query_kernels = kernels[:support_count], kernels[support_count:]
    cosine = F.normalize(model.emb_head(pooled), dim=-1)
    support_cos, query_cos = cosine[:support_count], cosine[support_count:]

    mean_columns, topk_columns = [], []
    support_offset = 0
    for cls in classes:
        count = len(supports[cls])
        if not 1 <= top_k <= count:
            raise ValueError("top_k must be between one and the support count")
        class_maps = support_maps[support_offset:support_offset + count]
        class_kernels = support_kernels[support_offset:support_offset + count]
        class_cos = support_cos[support_offset:support_offset + count]
        support_offset += count
        class_mean, class_topk = [], []
        batch_size = min(8, max(1, 64 // count))
        for start in range(0, len(query_maps), batch_size):
            q_maps = query_maps[start:start + batch_size]
            q_kernels = query_kernels[start:start + batch_size]
            q_cos = query_cos[start:start + batch_size]
            n_query = len(q_maps)
            forward = model.head(
                q_maps[:, None].expand(-1, count, *q_maps.shape[1:]).reshape(
                    n_query * count, *q_maps.shape[1:]),
                class_kernels[None].expand(n_query, *class_kernels.shape).reshape(
                    n_query * count, *class_kernels.shape[1:]),
            ).reshape(n_query, count)
            reverse = model.head(
                class_maps[None].expand(n_query, *class_maps.shape).reshape(
                    n_query * count, *class_maps.shape[1:]),
                q_kernels[:, None].expand(-1, count, *q_kernels.shape[1:]).reshape(
                    n_query * count, *q_kernels.shape[1:]),
            ).reshape(n_query, count)
            pair_scores = q_cos @ class_cos.T
            pair_scores = pair_scores + head_scale * model.combine_alpha * 0.5 * (forward + reverse)
            class_mean.append(pair_scores.mean(1))
            class_topk.append(pair_scores.topk(top_k, dim=1).values.mean(1))
        mean_columns.append(torch.cat(class_mean))
        topk_columns.append(torch.cat(class_topk))
    return torch.stack(mean_columns, dim=1).cpu(), torch.stack(topk_columns, dim=1).cpu(), labels.cpu()

def main():
    args = parse_args()
    fixed_scale = args.head_scale

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    def project_path(value):
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    data_root = project_path(args.data_root)
    source_manifest = project_path(args.source_manifest)
    output = project_path(args.output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Output already exists; choose another --output")
    config = {
        "datasets": datasets, "seeds": seeds, "K": args.K,
        "M_per_class": args.M_per_class, "eval_classes": args.eval_classes,
        "min_target_images_per_class": args.min_target_images_per_class,
        "adapt_epochs": args.adapt_epochs, "lr_side": args.lr_side,
        "batch_size": args.batch_size, "feature_level": args.feature_level,
        "n_kernels": args.n_kernels, "out_ch": args.out_ch,
        "alpha_init": args.alpha_init, "head_scale": fixed_scale,
        "aggregations": ["mean_all_support", f"top_{args.top_k}_support_mean"],
        "device": args.device,
        "protocol": "one Hyper-Sym adaptation per episode; same query/support pairs and learned weights for both fixed aggregations; query labels used only for scoring",
    }
    fields = ["holdout", "seed", "K", "n_classes", "n_queries", "learned_alpha",
              "head_scale", "accuracy_at_1_mean", f"accuracy_at_1_top{args.top_k}",
              "pair_accuracy_mean", f"pair_accuracy_top{args.top_k}",
              "adapt_epochs", "optimizer_updates", "train_time_s", "checkpoint_sha256"]
    rows, split_manifest = [], {}
    _write(output, rows, fields)
    manifest_path.write_text(json.dumps({
        "config": config, "source_checkpoint_manifest": str(source_manifest),
        "splits": split_manifest,
    }, indent=2), encoding="utf-8")

    for holdout in datasets:
        print(f"Fold: {holdout}", flush=True)
        target = _load_target(str(data_root), holdout)
        checkpoint_path = project_path(args.checkpoint_dir) / f"baseline_loo_{holdout}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_hash = _digest(checkpoint_path)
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
            base = SiameseBaseline(embedding_dim=128, pretrained=False)
            baseline_init_rng = torch.get_rng_state()
            base.tower.load_state_dict(checkpoint["tower"])
            base.emb_head.load_state_dict(checkpoint["head"])
            base = base.to(args.device).eval()
            cache = FrozenEpisodeFeatures(base.tower, args.device, images,
                                          levels=(args.feature_level,))

            _seed(seed)
            torch.set_rng_state(baseline_init_rng)
            model = cv.build_from_baseline("hyper-sym", checkpoint, argparse.Namespace(
                n_kernels=args.n_kernels, feature_level=args.feature_level,
                out_ch=args.out_ch, device=args.device,
                hyper_alpha_init=args.alpha_init, hyper_head_pooling="gap"))
            adapt_args = argparse.Namespace(
                device=args.device, lr_side=args.lr_side,
                adapt_epochs=args.adapt_epochs, adapt_scheduler="none",
                batch_size=args.batch_size, cache_frozen_pair_features=True,
                max_adapt_pos_pairs_per_class=0)
            reset_stats()
            model = cv.adapt_model(model, supports, adapt_args, "hyper-sym",
                                   feature_cache=cache)
            stats = get_stats()
            model.eval()

            # Compute raw per-pair components, then aggregate by mean/top-k.
            mean_logits, topk_logits, labels = _class_logits(
                model, supports, queries, cache, args.device, args.top_k,
                fixed_scale)
            mean_pair = _classification_pair_accuracy(mean_logits, labels, seed)
            topk_pair = _classification_pair_accuracy(topk_logits, labels, seed)
            alpha = float(model.combine_alpha.detach().cpu().item())
            rows.append({
                "holdout": holdout, "seed": seed, "K": args.K,
                "n_classes": len(supports), "n_queries": len(labels),
                "learned_alpha": alpha, "head_scale": fixed_scale,
                "accuracy_at_1_mean": float((mean_logits.argmax(1) == labels).float().mean()),
                f"accuracy_at_1_top{args.top_k}": float((topk_logits.argmax(1) == labels).float().mean()),
                "pair_accuracy_mean": mean_pair,
                f"pair_accuracy_top{args.top_k}": topk_pair,
                "adapt_epochs": stats.get("adapt_epochs", args.adapt_epochs),
                "optimizer_updates": stats.get("optimizer_updates", ""),
                "train_time_s": stats.get("train_time_s", ""),
                "checkpoint_sha256": checkpoint_hash,
            })
            split_manifest[holdout]["seed_episodes"][str(seed)] = indices
            _write(output, rows, fields)
            manifest_path.write_text(json.dumps({
                "config": config, "source_checkpoint_manifest": str(source_manifest),
                "splits": split_manifest,
            }, indent=2), encoding="utf-8")
            print("  seed={} mean={:.4f} top{}={:.4f} alpha={:.3f}".format(
                seed, rows[-1]["accuracy_at_1_mean"], args.top_k,
                rows[-1][f"accuracy_at_1_top{args.top_k}"], alpha), flush=True)
    print(f"Saved {len(rows)} episode rows to {output}", flush=True)


if __name__ == "__main__":
    main()
