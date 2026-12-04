"""Run the controlled frozen ResNet-18 adapter LOOCV experiment.

No training is started by importing this module. Invocation example and the
exact paired/nested split protocol are documented in experiments_plan.md.
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
from types import SimpleNamespace
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import cross_validate as cv
from dynamic_siamese import GenericMLDataset, SiameseBaseline
from dynamic_siamese.baselines import DISPATCH
from dynamic_siamese.hyper_comparator import SPATIAL_HEAD_MODES
from dynamic_siamese.layer3_methods import (
    tsa_resnet18_pair_accuracy,
    vpg_resnet18_l3_pair_accuracy,
)
from dynamic_siamese.networks import FrozenEpisodeFeatures, ResNetTower
from dynamic_siamese.profiler import Timer, get_stats, reset_stats


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--datasets", default="cub,cars,dogs,flowers,nabirds,aircraft")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--K-list", default="5,10,15")
    parser.add_argument("--M-per-class", type=int, default=10)
    parser.add_argument("--eval-classes", type=int, default=0,
                        help="0 uses all available classes")
    parser.add_argument("--min-target-images-per-class", type=int, default=25,
                        help="minimum images required for each target class")
    parser.add_argument("--classes-per-dataset", type=int, default=None)
    parser.add_argument("--samples-per-class", type=int, default=None)
    parser.add_argument("--baseline-epochs", type=int, default=12)
    parser.add_argument("--baseline-lr", type=float, default=1e-4)
    parser.add_argument("--baseline-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--adapt-epochs", type=int, default=5)
    parser.add_argument("--eval-at-epochs", default="",
                        help="Evaluate Hyper-Sym at comma-separated epochs of one adaptation")
    parser.add_argument("--log-support-bce", action="store_true",
                        help="Record Hyper-Sym support pair BCE averaged over the last epoch")
    parser.add_argument("--episodic-ce-weight", type=float, default=1.0,
                        help="weight of the support-only episodic CE auxiliary gradient")
    parser.add_argument("--target-adapt-updates", type=int, default=0,
                        help="For Hyper-Sym, derive epochs to reach this update budget")
    parser.add_argument("--adapt-scheduler", choices=("none", "cosine"),
                        default="none", help="Learning-rate schedule for adaptation")
    parser.add_argument("--lr-side", type=float, default=3e-4)
    parser.add_argument("--relationnet-epochs", type=int, default=30)
    parser.add_argument("--relationnet-lr", type=float, default=1e-3)
    parser.add_argument("--relationnet-hidden", type=int, default=64)
    parser.add_argument("--relationgcn-epochs", type=int, default=15)
    parser.add_argument("--relationgcn-lr", type=float, default=1e-3)
    parser.add_argument("--relationgcn-full-kernels", type=int, default=4)
    parser.add_argument("--tsa-epochs", type=int, default=40,
                        help="TSA support optimization iterations")
    parser.add_argument("--tsa-lr", type=float, default=0.5)
    parser.add_argument("--tsa-beta-lr", type=float, default=1.0)
    parser.add_argument("--n-kernels", type=int, default=2)
    parser.add_argument("--out-ch", type=int, default=16)
    parser.add_argument("--hyper-alpha-init", type=float, default=0.1,
                        help="Initial cosine-residual scale for Hyper-Sym")
    parser.add_argument("--hyper-head-pooling", choices=("gap", "gap_top5"),
                        default="gap", help="Spatial pooling in the Hyper-Sym head")
    parser.add_argument("--adapter-pretrain-steps", type=int, default=200,
                        help="Source-pair updates before target few-shot adaptation")
    parser.add_argument("--adapter-pretrain-lr", type=float, default=3e-4)
    parser.add_argument("--feature-level", choices=ResNetTower.STAGE_CHANNELS,
                        default="l3", help="Hyper-Sym input stage")
    parser.add_argument("--generator-level", choices=ResNetTower.STAGE_CHANNELS,
                        default="l4", help="GAP stage for the Hyper-Sym kernel generator")
    parser.add_argument("--hyper-head-downsample", choices=SPATIAL_HEAD_MODES,
                        default="none", help="Spatial downsampling in the Hyper-Sym head")
    parser.add_argument("--classification-metrics", action="store_true",
                        help="Evaluate LOOCV baselines via their classification heads")
    parser.add_argument("--methods", default=None,
                        help="Comma-separated subset of methods to run; defaults to all")
    parser.add_argument("--relationgcn-feature-level", choices=ResNetTower.STAGE_CHANNELS,
                        default="l3", help="Input stage for both RelationGCN variants")
    parser.add_argument("--neg-same-domain-ratio", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", default="runs/loocv_resnet18")
    parser.add_argument("--output", default="results/loocv_resnet18_adapters.csv")
    parser.add_argument("--force-baselines", action="store_true")
    parser.add_argument("--force-output", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-split-manifest", default=None,
                        help="extend support while preserving a previous split's queries")
    parser.add_argument("--exact-base-split", action="store_true",
                        help="require the reference support, queries and checkpoint hash")
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation_hash():
    files = [
        Path(__file__), Path(__file__).with_name("proto_routed_hyper.py"),
        Path(__file__).with_name("benchmark_episode_runner.py"),
        PROJECT_ROOT / "scripts" / "cross_validate.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "layer3_methods.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "baselines.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "relationgcn_baseline.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "hyper_comparator.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "networks.py",
        PROJECT_ROOT / "src" / "dynamic_siamese" / "profiler.py",
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def _load_or_train_fold(holdout, datasets, args, config_hash):
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / ("baseline_loo_{}.pt".format(holdout))
    meta_path = ckpt_path.with_suffix(".json")
    expected = {"config_hash": config_hash, "holdout": holdout,
                "source_datasets": [d for d in datasets if d != holdout]}
    if ckpt_path.exists() and meta_path.exists() and not args.force_baselines:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(metadata.get(k) == v for k, v in expected.items()):
            checkpoint = torch.load(ckpt_path, map_location="cpu",
                                    weights_only=False)
            return checkpoint, ckpt_path, metadata
    sources = cv.load_source_datasets(
        [d for d in datasets if d != holdout], args.data_root, args)
    if len(sources) != len(datasets) - 1:
        raise RuntimeError("Missing source dataset(s) in fold {}".format(holdout))
    checkpoint = cv.train_baseline_multi(sources, args)
    torch.save(checkpoint, ckpt_path)
    metadata = {**expected, "baseline_seed": args.baseline_seed,
                "baseline_epochs": args.baseline_epochs,
                "baseline_lr": args.baseline_lr}
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return checkpoint, ckpt_path, metadata


def _load_target(root, name):
    return GenericMLDataset(root, name, split="test", transform=cv.eval_tf(),
                            max_per_class=None, max_classes=None)


def _nested_episode(dataset, k_values, queries_per_class, seed,
                    max_classes=None, base_indices=None,
                    min_images_per_class=25):
    """One seeded support order; nested supports and identical query images."""
    labels = getattr(dataset, "targets", None)
    if labels is None:
        labels = [dataset[i][1] for i in range(len(dataset))]
    class_to_indices = {}
    for index, label in enumerate(labels):
        class_to_indices.setdefault(label, []).append(index)
    max_k = max(k_values)
    minimum = max(min_images_per_class, max_k + queries_per_class)
    classes = sorted(class_to_indices)
    # Keep the previous deterministic priority, replacing only ineligible classes.
    if max_classes and max_classes < len(classes):
        random.Random(42).shuffle(classes)
    eligible = [cls for cls in classes if len(class_to_indices[cls]) >= minimum]
    if max_classes and len(eligible) < max_classes:
        raise ValueError(f"Need {max_classes} target classes with >= {minimum} images; "
                         f"only {len(eligible)} qualify")
    classes = sorted(eligible[:max_classes] if max_classes else eligible)
    rng = random.Random(seed)
    episode = {}
    used_indices = {}
    for local_class, source_class in enumerate(classes):
        indices = class_to_indices[source_class][:]
        if base_indices is not None:
            previous = base_indices.get(str(local_class))
            if previous is None or str(previous["source_class"]) != str(source_class):
                raise ValueError("Base split does not match selected target classes")
            support_indices = list(previous["support_indices"])
            query_indices = list(previous["query_indices"])
            if len(query_indices) != queries_per_class:
                raise ValueError("Base split query count differs from this run")
            # Base manifests store the largest support set. Smaller K runs use
            # its prefix so that support nesting and the exact query set remain
            # unchanged when a single K is rerun independently.
            support_indices = support_indices[:max_k]
            used = set(support_indices + query_indices)
            available = [index for index in indices if index not in used]
            rng.shuffle(available)
            support_indices.extend(available[:max_k - len(support_indices)])
            if len(support_indices) < max_k:
                raise RuntimeError("Not enough unused images to extend support set")
        else:
            rng.shuffle(indices)
            if len(indices) < max_k + queries_per_class:
                continue
            support_indices = indices[:max_k]
            query_indices = indices[max_k:max_k + queries_per_class]
        support_images = [dataset[i][0] for i in support_indices]
        episode[local_class] = {
            "support_by_k": {k: support_images[:k]
                             for k in k_values},
            "query": [dataset[i][0] for i in query_indices],
        }
        used_indices[local_class] = {
            "source_class": str(source_class),
            "support_indices": support_indices,
            "query_indices": query_indices,
        }
    if len(episode) < 2:
        raise RuntimeError("Need at least two classes with >= max(K)+M images")
    return episode, used_indices


def _maps(episode, key):
    return {cls: entry[key] for cls, entry in episode.items()}


def _support_profile_pair_accuracy(model, supports, queries, feature_cache, seed,
                                   device, batch_size=8):
    """Rank query pairs by cosine similarity of support-class score profiles.

    Each column is the Hyper-Sym score against the mean frozen feature map of
    one support class. Averaging support features first makes this practical
    while preserving the class-profile evaluation idea.
    """
    model.eval()
    classes = sorted(supports)
    query_images = [image for cls in classes for image in queries[cls]]
    query_class_ids = [cls for cls in classes for _ in queries[cls]]
    query_pooled, query_maps = feature_cache.get(query_images,
                                                  model.feature_level)
    support_pooled, support_maps = [], []
    for cls in classes:
        pooled, maps = feature_cache.get(supports[cls], model.feature_level)
        support_pooled.append(pooled.mean(dim=0, keepdim=True))
        support_maps.append(maps.mean(dim=0, keepdim=True))
    support_pooled = torch.cat(support_pooled, dim=0)
    support_maps = torch.cat(support_maps, dim=0)
    profile = torch.zeros((len(query_images), len(classes)), device=device)
    with torch.no_grad():
        for q_start in range(0, len(query_images), batch_size):
            q_end = min(q_start + batch_size, len(query_images))
            q_indices = torch.arange(q_start, q_end, device=device)
            s_indices = torch.arange(len(classes), device=device)
            q_idx = q_indices.repeat_interleave(len(classes))
            s_idx = s_indices.repeat(len(q_indices))
            profile[q_start:q_end] = model.score_features(
                query_pooled[q_idx], query_maps[q_idx],
                support_pooled[s_idx], support_maps[s_idx],
            ).reshape(len(q_indices), len(classes))
    profile = F.normalize(profile, dim=1)
    similarities = profile @ profile.T
    rng = random.Random(seed)
    from itertools import combinations
    indices_by_class = {cls: [i for i, label in enumerate(query_class_ids)
                              if label == cls] for cls in classes}
    positive_pairs, negative_pairs = [], []
    pairs_per_class = 5  # exactly match cv.eval_pair_acc
    for cls in classes:
        class_indices = indices_by_class[cls]
        all_pairs = list(combinations(class_indices, 2))
        rng.shuffle(all_pairs)
        positive_pairs.extend(float(similarities[i, j])
                              for i, j in all_pairs[:pairs_per_class])
        other_classes = [value for value in classes if value != cls]
        for _ in range(pairs_per_class):
            other = rng.choice(other_classes)
            i = rng.choice(class_indices)
            j = rng.choice(indices_by_class[other])
            negative_pairs.append(float(similarities[i, j]))
    return cv.pair_accuracy(
        torch.tensor(positive_pairs), torch.tensor(negative_pairs),
    )


def _kernel_swap_diagnostic(model, supports, queries, feature_cache, seed, device):
    """Compare query-pair accuracy with own, same-class, and other-class kernels."""
    from itertools import combinations

    model.eval()
    classes = list(queries)
    query_images = [image for cls in classes for image in queries[cls]]
    query_labels = [cls for cls in classes for _ in queries[cls]]
    query_z, query_maps = feature_cache.get(query_images, model.feature_level)
    query_kernels = model.kernel_gen(query_maps, query_z)
    query_embeddings = F.normalize(model.emb_head(query_z), dim=-1)

    support_images = [image for cls in classes for image in supports[cls]]
    support_z, support_maps = feature_cache.get(support_images, model.feature_level)
    support_kernels = model.kernel_gen(support_maps, support_z)
    support_offsets = {}
    offset = 0
    for cls in classes:
        support_offsets[cls] = offset
        offset += len(supports[cls])

    rng = random.Random(seed)
    query_indices = {cls: [i for i, label in enumerate(query_labels)
                           if label == cls] for cls in classes}
    positive, negative = [], []
    for cls in classes:
        same_indices = query_indices[cls]
        pairs = list(combinations(same_indices, 2))
        rng.shuffle(pairs)
        positive.extend(pairs[:5])
        other_classes = [value for value in classes if value != cls]
        for _ in range(5):
            other = rng.choice(other_classes)
            negative.append((rng.choice(same_indices),
                             rng.choice(query_indices[other])))

    same_kernel_index = [support_offsets[cls] for cls in query_labels]
    other_kernel_index = []
    for cls in query_labels:
        other = rng.choice([value for value in classes if value != cls])
        other_kernel_index.append(support_offsets[other])
    conditions = {
        "own": query_kernels,
        "same": support_kernels[same_kernel_index],
        "other": support_kernels[other_kernel_index],
    }
    results = {}
    with torch.no_grad():
        for name, kernels in conditions.items():
            pos_scores, neg_scores = [], []
            for pairs, destination in ((positive, pos_scores), (negative, neg_scores)):
                for start in range(0, len(pairs), 64):
                    batch = pairs[start:start + 64]
                    first = torch.tensor([pair[0] for pair in batch], device=device)
                    second = torch.tensor([pair[1] for pair in batch], device=device)
                    forward = model.head(query_maps[second], kernels[first])
                    reverse = model.head(query_maps[first], kernels[second])
                    dynamic = 0.5 * (forward + reverse)
                    cosine = (query_embeddings[first] * query_embeddings[second]).sum(-1)
                    destination.extend((cosine + model.combine_alpha * dynamic).cpu())
            results[name] = cv.pair_accuracy(
                torch.stack(pos_scores), torch.stack(neg_scores))
    return results


def _pretrain_hyper_adapter(model, checkpoint, holdout, datasets, args,
                            checkpoint_sha):
    """Pretrain only Hyper-Sym's generator/head on non-holdout train classes."""
    from torch.optim import AdamW
    from dynamic_siamese import CombinedBalancedDataset

    source_names = [name for name in datasets if name != holdout]
    adapter_path = Path(args.checkpoint_dir) / (
        "hyper_adapter_loo_{}_steps{}_{}.pt".format(
            holdout, args.adapter_pretrain_steps, model.feature_level))
    meta_path = adapter_path.with_suffix(".json")
    expected = {
        "holdout": holdout, "source_names": source_names,
        "checkpoint_sha256": checkpoint_sha,
        "steps": args.adapter_pretrain_steps,
        "lr": args.adapter_pretrain_lr,
        "feature_level": model.feature_level,
        "n_kernels": args.n_kernels, "out_ch": args.out_ch,
        "implementation_sha256": _implementation_hash(),
    }
    if adapter_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) == expected:
            state = torch.load(adapter_path, map_location=args.device,
                               weights_only=True)
            model.load_state_dict(state, strict=False)
            return

    sources = cv.load_source_datasets(source_names, args.data_root, args)
    if len(sources) != len(source_names):
        raise RuntimeError("Could not load all source datasets for adapter pretraining")
    combined = CombinedBalancedDataset(sources)
    by_class = {}
    for index, label in enumerate(combined.targets):
        by_class.setdefault(label, []).append(index)
    classes = list(by_class)
    class_domain = {label: combined.domains[indices[0]]
                    for label, indices in by_class.items()}
    if len(classes) < 2:
        raise RuntimeError("Need at least two source classes for adapter pretraining")

    for parameter in model.parameters():
        parameter.requires_grad = False
    parameters = model.adapt_params()
    for parameter in parameters:
        parameter.requires_grad = True
    model.eval()
    model.kernel_gen.train()
    model.head.train()
    optimizer = AdamW(parameters, lr=args.adapter_pretrain_lr)
    generator = random.Random(args.baseline_seed)
    domains = sorted(set(class_domain.values()))
    model_device = torch.device(args.device)
    model_tower_device = next(model.tower_a.parameters()).device

    for _ in range(args.adapter_pretrain_steps):
        batch_classes = generator.sample(classes, min(8, len(classes)))
        selected, labels, batch_domains = [], [], []
        for label in batch_classes:
            indices = by_class[label]
            chosen = generator.sample(indices, min(4, len(indices)))
            selected.extend(chosen)
            labels.extend([label] * len(chosen))
            batch_domains.extend([class_domain[label]] * len(chosen))
        if len(selected) < 4:
            continue
        images = torch.stack([combined[index][0] for index in selected]).to(
            model_device, non_blocking=model_device.type == "cuda")
        label_to_local = {}
        for local, label in enumerate(labels):
            label_to_local.setdefault(label, []).append(local)
        pos, neg = [], []
        for local, label in enumerate(labels):
            same = [value for value in label_to_local[label] if value != local]
            pos.append(generator.choice(same))
            target_domain = batch_domains[local]
            same_domain = [value for value, other in enumerate(labels)
                           if other != label and batch_domains[value] == target_domain]
            cross_domain = [value for value, other in enumerate(labels)
                            if other != label and batch_domains[value] != target_domain]
            prefer_same = generator.random() < args.neg_same_domain_ratio
            candidates = same_domain if prefer_same else cross_domain
            if not candidates:
                candidates = cross_domain or same_domain
            neg.append(generator.choice(candidates))
        with torch.no_grad():
            pooled, maps = model.tower_a.forward_features(
                images, level=model.feature_level)
        pos_idx = torch.tensor(pos, device=model_tower_device)
        neg_idx = torch.tensor(neg, device=model_tower_device)
        pos_scores = model.score_features(
            pooled, maps, pooled[pos_idx], maps[pos_idx])
        neg_scores = model.score_features(
            pooled, maps, pooled[neg_idx], maps[neg_idx])
        scores = torch.cat([pos_scores, neg_scores]) * 5.0
        targets = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        loss = F.binary_cross_entropy_with_logits(scores, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()
             if key.startswith(("kernel_gen.", "head.", "combine_alpha"))}
    torch.save(state, adapter_path)
    meta_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")


def _write_rows(output, rows, fields):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)


CLASSIFICATION_BASELINES = {
    "baseline-rn18", "protonet-rn18", "linear-rn18", "cosclf-rn18",
    "relationnet-rn18", "relationgcn", "relationgcn-full", "tsa-resnet18",
    "vpg-resnet-l3", "vpg-resnet-l4",
}


def _run_method(name, checkpoint, base_model, supports, queries, args, seed,
                feature_cache, baseline_init_rng, holdout=None,
                checkpoint_sha=None):
    if args.classification_metrics and name in CLASSIFICATION_BASELINES:
        from benchmark_episode_runner import _evaluate_arch
        top1, pair = _evaluate_arch(
            name, checkpoint, supports, queries, args, seed, base_model,
            feature_cache, baseline_init_rng)
        return {"top1": top1, "own": pair}
    if name == "prototype-router":
        from proto_routed_hyper import evaluate
        return evaluate(name, base_model, supports, queries, feature_cache, seed, args.device)
    if name == "baseline-rn18":
        return cv.eval_pair_acc(base_model, queries, 5, seed=seed,
                                feature_cache=feature_cache)
    if name == "vpg-resnet-l3":
        return vpg_resnet18_l3_pair_accuracy(
            base_model.tower, supports, queries, args.device, seed=seed,
            feature_cache=feature_cache)
    if name == "tsa-resnet18":
        # TSA wraps the ResNet convolutions in-place; make a fresh copy so its
        # task adapters cannot leak into another method or K setting.
        tsa_model = SiameseBaseline(embedding_dim=128, pretrained=False)
        tsa_model.tower.load_state_dict(checkpoint["tower"])
        tsa_model.emb_head.load_state_dict(checkpoint["head"])
        tsa_model = tsa_model.to(args.device).eval()
        return tsa_resnet18_pair_accuracy(
            tsa_model.tower, supports, queries, args.device,
            max_iter=args.tsa_epochs, lr_adapter=args.tsa_lr,
            lr_beta=args.tsa_beta_lr, seed=seed)
    if name in {"protonet-rn18", "linear-rn18", "cosclf-rn18", "relationnet-rn18"}:
        # Preserve the head initialization after removing proxy ResNet creation.
        torch.set_rng_state(baseline_init_rng)
        proxy = SimpleNamespace(
            eval=base_model.eval, emb_head=base_model.emb_head, feature_dim=512,
            embed_images=lambda images: F.normalize(feature_cache.get(images), dim=-1),
        )
        base_name = name[:-5]
        extra = {}
        if base_name == "relationnet":
            extra = {"epochs": args.relationnet_epochs,
                     "lr": args.relationnet_lr,
                     "hidden": args.relationnet_hidden}
        elif base_name in {"linear", "cosclf"}:
            extra = {"epochs": args.relationnet_epochs,
                     "lr": args.relationnet_lr}
        return DISPATCH[base_name](proxy, supports, queries, args.device,
                                  seed=seed, **extra)
    if name == "relationgcn":
        return DISPATCH["relationgcn"](
            base_model, supports, queries, args.device,
            ft_epochs=args.relationgcn_epochs,
            lr=args.relationgcn_lr, seed=seed,
            feature_level=args.relationgcn_feature_level, feature_cache=feature_cache)
    if name == "relationgcn-full":
        return DISPATCH["relationgcn-full"](
            base_model, supports, queries, args.device,
            ft_epochs=args.relationgcn_epochs,
            lr=args.relationgcn_lr,
            n_kernels=args.relationgcn_full_kernels, seed=seed,
            feature_level=args.relationgcn_feature_level, feature_cache=feature_cache)
    if name in {"hyper-sym", "hyper-sym-profile", "hyper-sym-pretrained",
                "hyper-sym-compact", "hyper-sym-compact-noskip",
                "hyper-sym-multiscale", "hyper-sym-spatial-context",
                "hyper-sym-kernel-diagnostic", "hyper-sym-episodic-ce", "class-kernel-hyper", "proto-routed-hyper", "hyper-sym-classification"}:
        effective_epochs = args.adapt_epochs
        if args.target_adapt_updates:
            positive_pairs = sum(len(images) * (len(images) - 1) // 2
                                 for images in supports.values())
            negative_pairs = max(positive_pairs, 200)
            updates_per_epoch = math.ceil(
                (positive_pairs + negative_pairs) / args.batch_size)
            effective_epochs = math.ceil(
                args.target_adapt_updates / updates_per_epoch)
        from dynamic_siamese.profiler import record
        record("adapt_epochs", effective_epochs)
        model_args = argparse.Namespace(
            n_kernels=args.n_kernels, feature_level=args.feature_level, out_ch=args.out_ch,
            generator_level=args.generator_level,
            device=args.device, residual_levels="l3", levels="l2,l3",
            side_ch=32, multi_hidden=32,
            combine_alpha_init=args.hyper_alpha_init,
            head_pooling=args.hyper_head_pooling,
            hyper_head_downsample=args.hyper_head_downsample,
            compact_channels=(32 if name in {
                "hyper-sym-compact", "hyper-sym-compact-noskip"} else 0),
            compact_residual=(name == "hyper-sym-compact"),
            aux_feature_level=("l3" if name == "hyper-sym-multiscale" else None),
            spatial_context_channels=(16 if name == "hyper-sym-spatial-context" else 0),
        )
        model = cv.build_from_baseline("hyper-sym", checkpoint, model_args)
        if name == "hyper-sym-pretrained":
            _pretrain_hyper_adapter(
                model, checkpoint, holdout, args.datasets.split(","), args,
                checkpoint_sha)
        adapt_args = argparse.Namespace(
            episodic_ce=(name == "hyper-sym-episodic-ce"), episode_seed=seed,
            episodic_ce_weight=args.episodic_ce_weight,
            device=args.device, lr_side=args.lr_side, adapt_epochs=effective_epochs,
            adapt_scheduler=args.adapt_scheduler,
            batch_size=args.batch_size, cache_frozen_pair_features=True,
            log_support_bce=args.log_support_bce,
            max_adapt_pos_pairs_per_class=0,
        )
        if args.evaluation_epochs:
            from proto_routed_hyper import evaluate
            milestones = []
            device = torch.device(args.device)

            def evaluate_epoch(current, epoch, updates, bce, train_time):
                result = evaluate(name, current, supports, queries, feature_cache,
                                  seed, device)
                stats = get_stats()
                peak = (torch.cuda.max_memory_allocated(device) / 1e6
                        if device.type == "cuda" else 0.0)
                milestones.append({
                    "method": f"{name}@{epoch}", "adapt_epochs": epoch,
                    "top1_accuracy": result["top1"], "pair_accuracy": result["own"],
                    "direct_pair_accuracy": result["direct_pair"],
                    "support_train_bce": bce, "optimizer_updates": updates,
                    "train_time_s": train_time, "infer_time_s": stats["infer_time_s"],
                    "total_time_s": train_time + stats["infer_time_s"], "peak_mb": peak,
                })

            cv.adapt_model(model, supports, adapt_args, "hyper-sym",
                           feature_cache=feature_cache, evaluation_epochs=args.evaluation_epochs,
                           on_epoch=evaluate_epoch)
            return {"milestones": milestones}
        model = cv.adapt_model(model, supports, adapt_args, "hyper-sym",
                               feature_cache=feature_cache)
        if name in {"hyper-sym-episodic-ce", "class-kernel-hyper", "proto-routed-hyper", "hyper-sym-classification"}:
            from proto_routed_hyper import evaluate
            return evaluate("hyper-sym-classification" if name == "hyper-sym-episodic-ce" else name,
                            model, supports, queries, feature_cache, seed, args.device)
        if name == "hyper-sym-profile":
            return _support_profile_pair_accuracy(
                model, supports, queries, feature_cache, seed, args.device)
        if name == "hyper-sym-kernel-diagnostic":
            return _kernel_swap_diagnostic(
                model, supports, queries, feature_cache, seed, args.device)
        return cv.eval_pair_acc(model, queries, 5, seed=seed,
                                feature_cache=feature_cache)
    raise ValueError("Unknown layer3 method: {}".format(name))


def main():
    args = _args()
    if args.exact_base_split and (not args.base_split_manifest or args.force_baselines):
        raise ValueError("Exact base split requires a reference manifest and fixed checkpoints")
    reference_splits = None
    if args.base_split_manifest:
        base_path = PROJECT_ROOT / args.base_split_manifest
        reference_splits = json.loads(base_path.read_text(encoding="utf-8"))["splits"]
    args.evaluation_epochs = sorted({int(value) for value in args.eval_at_epochs.split(",")
                                     if value.strip()})
    if args.evaluation_epochs:
        if args.evaluation_epochs[0] < 1 or args.target_adapt_updates:
            raise ValueError("Epoch evaluations require positive epochs and a fixed epoch budget")
        args.adapt_epochs = args.evaluation_epochs[-1]
    datasets = [part.strip() for part in args.datasets.split(",") if part.strip()]
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    k_values = sorted({int(part) for part in args.K_list.split(",") if part.strip()})
    if not k_values or min(k_values) < 1 or args.M_per_class < 1:
        raise ValueError("K values and M-per-class must be positive")
    if args.min_target_images_per_class < 1:
        raise ValueError("min-target-images-per-class must be positive")
    if args.target_adapt_updates < 0:
        raise ValueError("target-adapt-updates cannot be negative")
    if len(datasets) < 2 or len(seeds) < 1:
        raise ValueError("Need at least two datasets and one seed")

    args.rn_epochs = args.relationnet_epochs
    args.rn_lr = args.relationnet_lr
    args.rn_hidden = args.relationnet_hidden
    args.rn_max_pairs_per_class = 25
    args.relationgcn_max_pairs_per_class = 25
    args.relationgcn_kernels = args.relationgcn_full_kernels
    eff_cls, eff_per, budget_rows = cv.compute_global_budget(
        datasets, args.data_root, args)
    args._eff_classes, args._eff_per_class = eff_cls, eff_per
    all_methods = ["baseline-rn18", "protonet-rn18", "linear-rn18",
                   "cosclf-rn18", "relationnet-rn18", "relationgcn",
                   "relationgcn-full", "hyper-sym", "hyper-sym-profile",
                   "hyper-sym-pretrained",
                   "hyper-sym-compact", "hyper-sym-compact-noskip",
                   "hyper-sym-multiscale",
                   "hyper-sym-spatial-context", "hyper-sym-kernel-diagnostic",
                   "vpg-resnet-l3",
                   "tsa-resnet18"]
    methods = ([part.strip() for part in args.methods.split(",") if part.strip()]
               if args.methods else all_methods)
    unknown_methods = sorted(set(methods) - set(all_methods) - {"vpg-resnet-l4", "hyper-sym-episodic-ce", "class-kernel-hyper", "proto-routed-hyper", "hyper-sym-classification", "prototype-router"})
    if not methods or unknown_methods:
        raise ValueError("Unknown or empty --methods selection: {}".format(
            unknown_methods or args.methods))
    if "vpg-resnet-l4" in methods and not args.classification_metrics:
        raise ValueError("vpg-resnet-l4 requires --classification-metrics")
    if args.hyper_head_downsample == "dynamic-residual" and set(methods) - {
            "hyper-sym", "hyper-sym-classification"}:
        raise ValueError("Dynamic refinement supports hyper-sym and hyper-sym-classification")
    if args.evaluation_epochs and methods != ["hyper-sym-classification"]:
        raise ValueError("Epoch evaluations require --methods hyper-sym-classification")
    result_methods = {
        method: ([f"{method}@{epoch}" for epoch in args.evaluation_epochs]
                 if args.evaluation_epochs else [method])
        for method in methods
    }
    reported_methods = [result for variants in result_methods.values() for result in variants]
    config = {
        "datasets": datasets, "K": k_values, "M_per_class": args.M_per_class,
        "seeds": seeds, "data_root": str(Path(args.data_root).resolve()),
        "methods": reported_methods,
        "balanced_source": [eff_cls, eff_per],
        "min_target_images_per_class": max(
            args.min_target_images_per_class,
            max(k_values) + args.M_per_class),
        "baseline_seed": args.baseline_seed,
        "baseline_epochs": args.baseline_epochs,
        "baseline_lr": args.baseline_lr,
        "batch_size": args.batch_size,
        "neg_same_domain_ratio": args.neg_same_domain_ratio,
        "adapt_epochs": args.adapt_epochs, "lr_side": args.lr_side,
        "target_adapt_updates": args.target_adapt_updates,
        "adapt_scheduler": args.adapt_scheduler,
        "relationnet": [args.relationnet_epochs, args.relationnet_lr,
                        args.relationnet_hidden],
        "relationgcn": [args.relationgcn_epochs, args.relationgcn_lr,
                        args.relationgcn_feature_level],
        "relationgcn_full_kernels": args.relationgcn_full_kernels,
        "tsa": [args.tsa_epochs, args.tsa_lr, args.tsa_beta_lr],
        "generator_level": args.generator_level,
        "hyper_head_downsample": args.hyper_head_downsample,
        "hyper_sym": [args.n_kernels, args.out_ch, args.feature_level,
                      args.hyper_alpha_init, args.hyper_head_pooling,
                      args.episodic_ce_weight],
        "adapter_pretrain": [args.adapter_pretrain_steps,
                             args.adapter_pretrain_lr],
        "eval_classes": args.eval_classes,
        "device": args.device,
        "implementation_sha256": _implementation_hash(),
    }
    if args.classification_metrics:
        config["classification_metrics"] = True
        config["classification_pair_caps"] = {
            "relationnet": args.rn_max_pairs_per_class,
            "relationgcn": args.relationgcn_max_pairs_per_class,
        }
    if args.log_support_bce:
        config["log_support_bce"] = True
    if args.evaluation_epochs:
        config["evaluation_epochs"] = args.evaluation_epochs
    if args.exact_base_split:
        config["exact_base_split_sha256"] = _sha256(base_path)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    baseline_config = {
        key: config[key] for key in (
            "datasets", "data_root", "balanced_source", "baseline_seed",
            "baseline_epochs", "baseline_lr", "batch_size",
            "neg_same_domain_ratio")
    }
    baseline_config["training_sha256"] = hashlib.sha256(
        "".join(inspect.getsource(function) for function in (
            cv.train_baseline_multi, cv.build_pairs, cv.load_source_datasets,
            cv.CombinedBalancedDataset, cv.MPerClassBatchSampler,
            cv.SiameseBaseline, ResNetTower.forward, ResNetTower.__init__,
        )).encode()).hexdigest()
    baseline_config_hash = hashlib.sha256(
        json.dumps(baseline_config, sort_keys=True).encode()).hexdigest()
    output = Path(args.output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if args.resume and args.force_output:
        raise ValueError("Use either --resume or --force-output, not both")
    if args.resume and args.force_baselines:
        raise ValueError("Do not combine --resume with --force-baselines")
    if output.exists() and not (args.force_output or args.resume):
        raise FileExistsError(
            "Output exists: {}. Choose another --output or pass --force-output."
            .format(output))
    fields = ["holdout", "seed", "K", "M_per_class", "method", "score_type",
              "route_top1", "route_top3", "top1_accuracy", "pair_accuracy",
              "direct_pair_accuracy", "train_time_s", "infer_time_s", "total_time_s",
              "peak_mb", "trainable_params", "adapt_epochs", "optimizer_updates",
              "support_train_bce",
              "kernel_same_class_accuracy", "kernel_other_class_accuracy",
              "checkpoint_sha256"]
    records, manifests, completed = [], {}, set()
    run_metadata = output.with_suffix(output.suffix + ".run.json")
    if args.resume:
        if not output.exists() or not run_metadata.exists():
            raise FileNotFoundError("--resume requires both the CSV and its .run.json")
        saved_config = json.loads(run_metadata.read_text(encoding="utf-8"))
        if saved_config.get("config_hash") != config_hash:
            raise ValueError("Saved run configuration differs; use a new output path")
        with output.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        completed = {(r["holdout"], int(r["seed"]), int(r["K"]), r["method"])
                     for r in records}
        if manifest_path.exists():
            manifests = json.loads(manifest_path.read_text(encoding="utf-8")) \
                .get("splits", {})
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        run_metadata.write_text(json.dumps({
            "config_hash": config_hash, "config": config,
            "methods": reported_methods, "seeds": seeds,
        }, indent=2), encoding="utf-8")
        _write_rows(output, records, fields)
    for holdout in datasets:
        print("Fold: {}".format(holdout))
        if args.exact_base_split:
            reference = reference_splits[holdout]
            checkpoint_path = PROJECT_ROOT / reference["checkpoint"]
            checkpoint_sha = _sha256(checkpoint_path)
            if checkpoint_sha != reference["checkpoint_sha256"]:
                raise ValueError(f"Reference checkpoint changed for {holdout}: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        else:
            checkpoint, checkpoint_path, _meta = _load_or_train_fold(
                holdout, datasets, args, baseline_config_hash)
            checkpoint_sha = _sha256(checkpoint_path)
        previous_hashes = {row["checkpoint_sha256"] for row in records
                           if row["holdout"] == holdout}
        if previous_hashes and previous_hashes != {checkpoint_sha}:
            raise ValueError(
                "Fold checkpoint changed since the partial run for {}. "
                "Use a fresh output path instead of resuming.".format(holdout))
        target = _load_target(args.data_root, holdout)
        fold_manifest = {"checkpoint": str(checkpoint_path),
                         "checkpoint_sha256": checkpoint_sha,
                         "seed_episodes": dict(manifests.get(holdout, {}).get(
                             "seed_episodes", {}))}
        for seed in seeds:
            if all((holdout, seed, k, method) in completed
                   for k in k_values for method in reported_methods):
                continue
            _seed(seed)
            base_indices = None
            if reference_splits is not None:
                try:
                    base_indices = reference_splits[holdout]["seed_episodes"][str(seed)]
                except KeyError as exc:
                    raise ValueError("Base split manifest is missing this fold/seed") from exc
            episode, sampled_indices = _nested_episode(
                target, k_values, args.M_per_class, seed,
                args.eval_classes or eff_cls, base_indices=base_indices,
                min_images_per_class=args.min_target_images_per_class)
            if args.exact_base_split and {
                    str(cls): indices for cls, indices in sampled_indices.items()
            } != base_indices:
                raise ValueError(f"Reference support or queries changed for {holdout}, seed={seed}")
            fold_manifest["seed_episodes"][str(seed)] = sampled_indices
            base_model = SiameseBaseline(embedding_dim=128, pretrained=False)
            baseline_init_rng = torch.get_rng_state()
            base_model.tower.load_state_dict(checkpoint["tower"])
            base_model.emb_head.load_state_dict(checkpoint["head"])
            base_model = base_model.to(args.device).eval()
            queries = _maps(episode, "query")
            images = [image for entry in episode.values()
                      for image in entry["support_by_k"][max(k_values)] + entry["query"]]
            feature_cache = FrozenEpisodeFeatures(
                base_model.tower, args.device, images,
                levels=("l3", args.feature_level, args.relationgcn_feature_level,
                        *(("l4",) if "vpg-resnet-l4" in methods else ())))
            previous_baseline = next((float(row["pair_accuracy"]) for row in records
                                      if row["holdout"] == holdout and int(row["seed"]) == seed
                                      and row["method"] == "baseline-rn18"), None)
            for k in k_values:
                supports = {
                    cls: entry["support_by_k"][k]
                    for cls, entry in episode.items()}
                for method in methods:
                    if all((holdout, seed, k, result) in completed
                           for result in result_methods[method]):
                        continue
                    # Isolate each method's stochastic adaptation from the
                    # execution order of previously run methods.
                    _seed(seed)
                    reset_stats()
                    timer = Timer(args.device)
                    timer.__enter__()
                    if (method == "baseline-rn18" and previous_baseline is not None
                            and not args.classification_metrics):
                        score = previous_baseline
                    else:
                        score = _run_method(method, checkpoint, base_model,
                                            supports, queries, args, seed,
                                            feature_cache, baseline_init_rng,
                                            holdout=holdout,
                                            checkpoint_sha=checkpoint_sha)
                        if method == "baseline-rn18":
                            previous_baseline = score
                    timer.__exit__(None, None, None)
                    stats = get_stats()
                    if isinstance(score, dict) and "milestones" in score:
                        milestones, score = score["milestones"], {"own": ""}
                    else:
                        milestones = [{}]
                    row = {
                        "holdout": holdout, "seed": seed, "K": k,
                        "M_per_class": args.M_per_class, "method": method,
                        "score_type": (
                            "cosine_of_episode_class_scores"
                            if (args.classification_metrics and method in CLASSIFICATION_BASELINES)
                            or method in {"prototype-router", "hyper-sym-classification",
                                          "protonet-rn18", "linear-rn18",
                                          "cosclf-rn18", "vpg-resnet-l3",
                                          "tsa-resnet18"}
                            else "cosine_of_support_class_profiles"
                            if method == "hyper-sym-profile"
                            else "direct_pair_similarity"),
                        "route_top1": score.get("route_top1", "") if isinstance(score, dict) else "",
                        "route_top3": score.get("route_top3", "") if isinstance(score, dict) else "",
                        "top1_accuracy": score.get("top1", "") if isinstance(score, dict) else "",
                        "pair_accuracy": score["own"] if isinstance(score, dict) else score,
                        "direct_pair_accuracy": score.get("direct_pair", "") if isinstance(score, dict) else "",
                        "train_time_s": stats.get("train_time_s", 0.0),
                        "infer_time_s": stats.get("infer_time_s", 0.0),
                        "total_time_s": timer.time_s,
                        "peak_mb": timer.peak_mb,
                        "trainable_params": stats.get("trainable_params", 0),
                        "adapt_epochs": stats.get("adapt_epochs", ""),
                        "optimizer_updates": stats.get("optimizer_updates", 0),
                        "support_train_bce": stats.get("support_train_bce", ""),
                        "kernel_same_class_accuracy": (
                            score.get("same", "") if isinstance(score, dict) else ""),
                        "kernel_other_class_accuracy": (
                            score.get("other", "") if isinstance(score, dict) else ""),
                        "checkpoint_sha256": checkpoint_sha,
                    }
                    for milestone in milestones:
                        observed = {**row, **milestone}
                        key = (holdout, seed, k, observed["method"])
                        if key in completed:
                            continue
                        records.append(observed)
                        completed.add(key)
                        if milestone:
                            print(f"  {holdout} seed={seed} K={k} {observed['method']}"
                                  f" top1={observed['top1_accuracy']:.4f}"
                                  f" direct_pair={observed['direct_pair_accuracy']:.4f}")
                    _write_rows(output, records, fields)
                    manifests[holdout] = fold_manifest
                    manifest_path.write_text(json.dumps({
                        "config": config, "methods": reported_methods,
                        "seed_list": seeds, "budget_rows": budget_rows,
                        "splits": manifests,
                    }, indent=2), encoding="utf-8")
                    if args.evaluation_epochs:
                        continue
                    if isinstance(score, dict) and "top1" in score:
                        print(f"  {holdout} seed={seed} K={k} {method} top1={score['top1']:.4f} pair={score['own']:.4f}")
                    elif isinstance(score, dict):
                        print("  seed={} K={} kernel own/same/other={:.4f}/{:.4f}/{:.4f}".format(
                            seed, k, score["own"], score["same"], score["other"]))
                    else:
                        print("  seed={} K={} {:<18} pair_acc={:.4f}".format(
                            seed, k, method, score))
        manifests[holdout] = fold_manifest

    manifest_path.write_text(json.dumps({
        "config": config, "methods": reported_methods, "seed_list": seeds,
        "budget_rows": budget_rows, "splits": manifests,
        "interpretation": {
            "vpg-resnet-l3": "VPG-style ResNet layer3 port; not DINO VPG reproduction",
            "tsa-resnet18": "TSA matrix adapters across ResNet residual stages plus pre-classifier alignment/NCC",
            "protonet-rn18": "ResNet18 final-GAP ProtoNet; not DINOv2-ProtoNet",
        },
    }, indent=2), encoding="utf-8")
    print("Saved {} rows to {}".format(len(records), output))
    print("Saved split/checkpoint manifest to {}".format(manifest_path))


if __name__ == "__main__":
    main()
