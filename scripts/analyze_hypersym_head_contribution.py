"""Measure the adapted Hyper-Sym head's contribution on the E18 K=10 episodes."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import cross_validate as cv
from dynamic_siamese import SiameseBaseline
from dynamic_siamese.networks import FrozenEpisodeFeatures
from benchmark_episode_runner import _flatten_queries
from run_resnet18_comparison import _load_target, _maps, _nested_episode, _seed


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="results/proto_routed_hyper_k10.csv.manifest.json")
    parser.add_argument("--output", default="results/hypersym_head_contribution_k10.csv")
    parser.add_argument("--logits-output", default="results/hypersym_head_logits_k10.pt",
                        help="Torch artifact with cosine logits, raw head logits and labels")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-episodes", type=int, default=0,
                        help="Optional episode cap for a quick diagnostic; 0 runs all episodes")
    return parser.parse_args()


def _logit_components(model, supports, queries, cache, device):
    classes, support_images, _, query_images, labels = _flatten_queries(supports, queries)
    pooled, maps = cache.get(support_images + query_images, model.feature_level)
    support_count = len(support_images)
    support_maps, query_maps = maps[:support_count], maps[support_count:]
    support_z, query_z = pooled[:support_count], pooled[support_count:]
    kernels = model.kernel_gen(maps, pooled)
    support_kernels, query_kernels = kernels[:support_count], kernels[support_count:]
    cosine_embeddings = F.normalize(model.emb_head(pooled), dim=-1)
    support_cos, query_cos = cosine_embeddings[:support_count], cosine_embeddings[support_count:]

    cosine_columns, head_columns = [], []
    support_offset = 0
    with torch.no_grad():
        for class_name in classes:
            count = len(supports[class_name])
            class_cos = support_cos[support_offset:support_offset + count]
            class_maps = support_maps[support_offset:support_offset + count]
            class_kernels = support_kernels[support_offset:support_offset + count]
            support_offset += count
            cosine_columns.append((query_cos @ class_cos.T).mean(1))

            column = []
            batch_size = min(8, max(1, 64 // count))
            for start in range(0, len(query_maps), batch_size):
                q_maps = query_maps[start:start + batch_size]
                q_kernels = query_kernels[start:start + batch_size]
                n_query = len(q_maps)
                # Match the symmetric Hyper-Sym score: support-conditioned forward
                # and query-conditioned reverse responses, averaged over supports.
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
                column.append((0.5 * (forward + reverse)).mean(1))
            head_columns.append(torch.cat(column))

    cosine_logits = torch.stack(cosine_columns, dim=1)
    head_logits = torch.stack(head_columns, dim=1)
    full_logits = cosine_logits + model.combine_alpha * head_logits
    return cosine_logits.cpu(), head_logits.cpu(), full_logits.cpu(), labels


def main():
    args = _args()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["config"]
    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    logits_output = Path(args.logits_output)
    if not logits_output.is_absolute():
        logits_output = PROJECT_ROOT / logits_output
    if logits_output.exists():
        raise FileExistsError(f"Logits output already exists: {logits_output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    logits_output.parent.mkdir(parents=True, exist_ok=True)
    output_manifest = output.with_suffix(output.suffix + ".manifest.json")
    output_manifest.write_text(json.dumps({
        "source_manifest": str(manifest_path),
        "protocol": "E18 support/query splits; re-adapt Hyper-Sym; compare cosine-only logits with cosine + alpha * symmetric dynamic-head logits",
        "config": config,
        "head_contribution": "full_logit - cosine_logit = learned combine_alpha * mean symmetric head response",
    }, indent=2), encoding="utf-8")

    data_root = config["data_root"]
    datasets = config["datasets"]
    rows = []
    logit_episodes = []
    episode_count = 0
    for holdout in datasets:
        print(f"Fold: {holdout}", flush=True)
        target = _load_target(data_root, holdout)
        fold = manifest["splits"][holdout]
        checkpoint_path = Path(fold["checkpoint"])
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for seed in config["seeds"]:
            if args.max_episodes and episode_count >= args.max_episodes:
                break
            _seed(seed)
            base_indices = fold["seed_episodes"][str(seed)]
            episode, _ = _nested_episode(
                target, [10], config["M_per_class"], seed,
                config.get("eval_classes") or 50,
                base_indices=base_indices,
                min_images_per_class=config["min_target_images_per_class"],
            )
            supports = {cls: entry["support_by_k"][10] for cls, entry in episode.items()}
            queries = _maps(episode, "query")
            images = [image for cls in episode
                      for image in supports[cls] + queries[cls]]
            base_model = SiameseBaseline(embedding_dim=128, pretrained=False)
            baseline_init_rng = torch.get_rng_state()
            base_model.tower.load_state_dict(checkpoint["tower"])
            base_model.emb_head.load_state_dict(checkpoint["head"])
            base_model = base_model.to(args.device).eval()
            cache = FrozenEpisodeFeatures(
                base_model.tower, args.device, images, levels=("l4",))

            _seed(seed)
            torch.set_rng_state(baseline_init_rng)
            model = cv.build_from_baseline("hyper-sym", checkpoint, argparse.Namespace(
                n_kernels=2, feature_level="l4", out_ch=16, device=args.device,
                hyper_alpha_init=0.1, hyper_head_pooling="gap"))
            adapt_args = argparse.Namespace(
                device=args.device,
                lr_side=config["lr_side"], adapt_epochs=config["adapt_epochs"],
                adapt_scheduler=config["adapt_scheduler"], batch_size=config["batch_size"],
                cache_frozen_pair_features=True, max_adapt_pos_pairs_per_class=0,
            )
            model = cv.adapt_model(model, supports, adapt_args, "hyper-sym",
                                   feature_cache=cache)
            model.eval()
            cosine, head, full, truth = _logit_components(
                model, supports, queries, cache, args.device)
            cosine_pred = cosine.argmax(1)
            full_pred = full.argmax(1)
            truth = truth.cpu()
            alpha = float(model.combine_alpha.detach().cpu().item())
            logit_episodes.append({
                "holdout": holdout, "seed": seed, "alpha": alpha,
                "cosine_logits": cosine, "raw_head_logits": head,
                "labels": truth,
            })
            for i in range(len(truth)):
                rows.append({
                    "holdout": holdout, "seed": seed, "query_index": i,
                    "true_class": int(truth[i]),
                    "cosine_pred": int(cosine_pred[i]),
                    "hypersym_pred": int(full_pred[i]),
                    "cosine_correct": int(cosine_pred[i] == truth[i]),
                    "hypersym_correct": int(full_pred[i] == truth[i]),
                    "decision_changed": int(cosine_pred[i] != full_pred[i]),
                    "fixed_error": int(cosine_pred[i] != truth[i] and full_pred[i] == truth[i]),
                    "introduced_error": int(cosine_pred[i] == truth[i] and full_pred[i] != truth[i]),
                    "alpha": alpha,
                    "cosine_true_logit": float(cosine[i, truth[i]]),
                    "full_true_logit": float(full[i, truth[i]]),
                    "true_class_head_delta": float((full[i, truth[i]] - cosine[i, truth[i]])),
                    "head_delta_l2": float((full[i] - cosine[i]).norm()),
                    "top1_margin_cosine": float(cosine[i].topk(2).values.diff().abs().item()),
                    "top1_margin_full": float(full[i].topk(2).values.diff().abs().item()),
                })
            episode_count += 1
            # Persist progress after each episode so an interrupted sweep can
            # still use the completed logits without repeating adaptation.
            temp_logits = logits_output.with_suffix(logits_output.suffix + ".tmp")
            torch.save({
                "source_manifest": str(manifest_path),
                "formula": "cosine_logits + scale * episode_alpha * raw_head_logits",
                "episodes": logit_episodes,
            }, temp_logits)
            temp_logits.replace(logits_output)
            fields = list(rows[0])
            with output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            cos_acc = (cosine_pred == truth).float().mean().item()
            full_acc = (full_pred == truth).float().mean().item()
            print(f"  seed={seed}: cosine={cos_acc:.4f}, Hyper-Sym={full_acc:.4f}, alpha={alpha:.4f}", flush=True)
        if args.max_episodes and episode_count >= args.max_episodes:
            break

    print(f"Saved {len(rows)} query rows ({episode_count} episodes) to {output}", flush=True)
    print(f"Saved class logits for {episode_count} episodes to {logits_output}", flush=True)


if __name__ == "__main__":
    main()
