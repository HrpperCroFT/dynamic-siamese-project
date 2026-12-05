"""Shared episodic classification runner for external benchmarks."""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

import torch
import torch.nn.functional as F
from PIL import Image

import cross_validate as cv
from dynamic_siamese.baselines import BASELINE_ARCHS, embed_images
from dynamic_siamese.relationgcn_baseline import relationgcn_classification_logits
from dynamic_siamese.layer3_methods import (
    extract_layer3, tsa_resnet18_classification_logits,
)
from dynamic_siamese.networks import FrozenEpisodeFeatures, ResNetTower
from dynamic_siamese.profiler import PhaseTimer, Timer, get_stats, record, reset_stats

EVAL_TRANSFORM = cv.eval_tf()


BENCHMARKS = {
    "bscd-fsl": {
        "default_root": "data/bscd_fsl",
        "default_output": "results/bscd_fsl_classification.csv",
        "sources": {"miniImageNet": "miniImageNet/train"},
        "targets": {
            "CropDiseases": "CropDiseases",
            "EuroSAT": "EuroSAT",
            "ISIC": "ISIC",
            "ChestX": "ChestX",
        },
        "default_shots": "5,20,50",
        "default_queries": 15,
        "episodes_per_seed": 600,
        "description": "BSCD-FSL four-domain OOD image-classification split",
    },
    "meta-omnium": {
        "default_root": "data/meta_omnium",
        "default_output": "results/meta_omnium_classification.csv",
        "sources": {
            "BCT_Mini_Trn": "BCT_Mini_Trn",
            "BRD_Mini_Trn": "BRD_Mini_Trn",
            "CRS_Mini_Trn": "CRS_Mini_Trn",
        },
        "targets": {
            "PLT_VIL_Mini": "PLT_VIL_Mini",
            "RESISC_Mini": "RESISC_Mini",
            "SPT_Mini": "SPT_Mini",
            "TEX_Mini": "TEX_Mini",
        },
        "default_shots": "variable,5",
        "default_queries": 5,
        "episodes_per_seed": 600,
        "description": "Meta Omnium classification OOD test splits only",
    },
    "meta-album-micro": {
        "default_root": "data/meta_album_micro",
        "default_output": "results/meta_album_micro_support.csv",
        "sources": {
            "BCT_Mini_Trn": "../meta_omnium/BCT_Mini_Trn",
            "BRD_Mini_Trn": "../meta_omnium/BRD_Mini_Trn",
            "CRS_Mini_Trn": "../meta_omnium/CRS_Mini_Trn",
        },
        "targets": {"FNG_Micro": "FNG_Micro", "TEX_ALOT_Micro": "TEX_ALOT_Micro"},
        "default_shots": "5,10,20",
        "default_queries": 5,
        "episodes_per_seed": 150,
        "checkpoint_namespace": "meta_omnium",
        "nested_supports": True,
        "description": "Controlled shot ablation on two Meta-Album Micro datasets",
    },
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_ARCHES = (
    "baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,relationnet-rn18,"
    "relationgcn,relationgcn-full,hyper-sym,tsa-resnet18,vpg-resnet-l3"
)
VPG_RESNET_LEVELS = {"vpg-resnet-l3": "l3", "vpg-resnet-l4": "l4"}
CSV_FIELDS = [
    "benchmark", "target", "arch", "seed", "way", "shots",
    "queries_per_class", "episodes", "top1_accuracy_mean",
    "top1_accuracy_ci95", "pair_accuracy_mean", "pair_accuracy_ci95",
    "source_train_time_s", "episode_time_s_mean",
]


class FolderSourceDataset:
    """Minimal source dataset interface consumed by CombinedBalancedDataset."""
    def __init__(self, path, max_classes=0, max_images_per_class=100, seed=0):
        self.samples = []
        path = Path(path)
        classes = sorted(p for p in path.iterdir() if p.is_dir())
        rng = random.Random(seed)
        if max_classes and len(classes) > max_classes:
            classes = sorted(rng.sample(classes, max_classes))
        for label, class_dir in enumerate(classes):
            images = sorted(p for p in class_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            rng.shuffle(images)
            if max_images_per_class:
                images = images[:max_images_per_class]
            self.samples.extend((str(image), label) for image in images)
        self.targets = [label for _, label in self.samples]
        self.path = path


class FolderEpisodeDataset:
    def __init__(self, path, image_cache_size=0):
        self.path = Path(path)
        self.class_to_paths = {}
        self.class_names = {}
        for label, class_dir in enumerate(sorted(
                p for p in self.path.iterdir() if p.is_dir())):
            images = sorted(p for p in class_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if images:
                self.class_to_paths[label] = images
                self.class_names[label] = class_dir.name
        if not self.class_to_paths:
            raise ValueError(
                "No class-folder images found at {}. Expected "
                "<dataset>/<class_name>/<image>. Use the benchmark's "
                "official preprocessing to create this layout.".format(path)
            )
        self.load = lru_cache(maxsize=image_cache_size)(self._load)

    @staticmethod
    def _load(path):
        with Image.open(path) as image:
            return EVAL_TRANSFORM(image.convert("RGB"))


def _resolve_spec(root, spec):
    """Parse NAME=PATH overrides; relative paths are relative to data-root."""
    if not spec or "=" not in spec:
        raise argparse.ArgumentTypeError("Expected NAME=PATH, got {!r}".format(spec))
    name, value = spec.split("=", 1)
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return name.strip(), path.resolve()


def _discover_episode(ds, way, shots, queries, seed, nested_max=None):
    if nested_max is not None:
        manifest = _sample_episode_manifest(ds, way, shots, queries, seed, nested_max)
        return (*_restore_episode(ds, manifest), manifest)
    rng = random.Random(seed)
    eligible = [label for label, paths in ds.class_to_paths.items()
                if len(paths) >= shots + queries]
    if len(eligible) < way:
        counts = sorted(len(ds.class_to_paths[c]) for c in eligible)
        raise ValueError(
            "{} has only {} classes with >= {} images; need {} classes. "
            "Eligible class counts: {}".format(
                ds.path, len(eligible), shots + queries, way, counts[:12])
        )
    selected = rng.sample(eligible, way)
    supports, query_set, episode_classes = {}, {}, []
    for local_label, source_label in enumerate(selected):
        paths = rng.sample(ds.class_to_paths[source_label], shots + queries)
        episode_classes.append({
            "class": ds.class_names[source_label],
            "support": [p.relative_to(ds.path).as_posix() for p in paths[:shots]],
            "query": [p.relative_to(ds.path).as_posix() for p in paths[shots:]],
        })
        supports[local_label] = [ds.load(p) for p in paths[:shots]]
        query_set[local_label] = [ds.load(p) for p in paths[shots:]]
    manifest = {"way": way, "shots": shots, "queries_per_class": queries,
                "classes": episode_classes}
    return supports, query_set, manifest


def _sample_episode_manifest(ds, way, shots, queries, seed, nested_max=None):
    """Sample the same task as _discover_episode without decoding images."""
    rng = random.Random(seed)
    support_budget = shots if nested_max is None else nested_max
    eligible = [label for label, paths in ds.class_to_paths.items()
                if len(paths) >= support_budget + queries]
    if len(eligible) < way:
        raise ValueError("Not enough classes to build a resumable episode at {}"
                         .format(ds.path))
    selected = rng.sample(eligible, way)
    episode_classes = []
    for source_label in selected:
        paths = rng.sample(ds.class_to_paths[source_label], support_budget + queries)
        episode_classes.append({
            "class": ds.class_names[source_label],
            "support": [p.relative_to(ds.path).as_posix() for p in paths[:shots]],
            "query": [p.relative_to(ds.path).as_posix() for p in paths[support_budget:]],
        })
    return {"way": way, "shots": shots, "queries_per_class": queries,
            "classes": episode_classes}


def _restore_episode(ds, entry):
    """Load an episode from a previously saved relative-path manifest."""
    supports, queries = {}, {}
    name_to_label = {name: label for label, name in ds.class_names.items()}
    for local_label, item in enumerate(entry["classes"]):
        if item["class"] not in name_to_label:
            raise ValueError("Manifest class {!r} not found under {}".format(
                item["class"], ds.path))
        supports[local_label] = [ds.load(ds.path / relative) for relative in item["support"]]
        queries[local_label] = [ds.load(ds.path / relative) for relative in item["query"]]
    return supports, queries


class DinoV2Encoder:
    """Frozen DINOv2 ViT-S/14 encoder used by the published ProtoNet baseline."""
    def __init__(self, device, checkpoint=None):
        try:
            self.model = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vits14",
                pretrained=checkpoint is None,
            )
        except Exception as exc:
            raise RuntimeError(
                "DINOv2 baseline requires the official torch.hub repository and "
                "weights on first use, or an available local torch.hub cache. "
                "See benchmark_protocols.md."
            ) from exc
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(device).eval()
        self.device = device
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def embed(self, images):
        values = images if torch.is_tensor(images) else torch.stack(images)
        values = values.to(self.device)
        outputs = self.model.forward_features(values)
        return F.normalize(outputs["x_norm_clstoken"].float(), dim=-1)

    @torch.no_grad()
    def embed_tokens(self, images):
        values = images if torch.is_tensor(images) else torch.stack(images)
        values = values.to(self.device)
        outputs = self.model.forward_features(values)
        cls = F.normalize(outputs["x_norm_clstoken"].float(), dim=-1)
        patches = F.normalize(outputs["x_norm_patchtokens"].float(), dim=-1)
        return cls, patches


class DinoV3Encoder:
    """Frozen official DINOv3 ViT-S/16 backbone with local licensed weights."""
    def __init__(self, device, repo, weights):
        repo = Path(repo).resolve()
        weights = Path(weights).resolve()
        if not repo.is_dir() or not (repo / "hubconf.py").is_file():
            raise FileNotFoundError(
                "--dinov3-repo must point to a local clone of "
                "https://github.com/facebookresearch/dinov3")
        if not weights.is_file():
            raise FileNotFoundError(
                "DINOv3 checkpoint not found: {}. Obtain it from the official "
                "model page after accepting Meta's license.".format(weights))
        try:
            self.model = torch.hub.load(
                str(repo), "dinov3_vits16", source="local",
                weights=str(weights),
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not load DINOv3 ViT-S/16 from the supplied local repo "
                "and checkpoint. See benchmark_protocols.md for setup.") from exc
        self.model = self.model.to(device).eval()
        self.device = device
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def embed(self, images):
        values = images if torch.is_tensor(images) else torch.stack(images)
        values = values.to(self.device)
        outputs = self.model.forward_features(values)
        return F.normalize(outputs["x_norm_clstoken"].float(), dim=-1)


def _flatten_queries(supports, queries):
    classes = sorted(supports)
    query_images, query_labels = [], []
    support_images, support_labels = [], []
    for local, cls in enumerate(classes):
        support_images.extend(supports[cls])
        support_labels.extend([local] * len(supports[cls]))
        query_images.extend(queries[cls])
        query_labels.extend([local] * len(queries[cls]))
    return (classes, support_images, torch.tensor(support_labels),
            query_images, torch.tensor(query_labels))


@torch.no_grad()
def _prototype_logits(embed, supports, queries, device, embed_episode_images=None):
    classes, support_images, support_labels, query_images, query_labels = \
        _flatten_queries(supports, queries)
    # The project encoder expects a batched Tensor; the frozen DINO wrappers
    # also accept this form because iterating a Tensor yields its image rows.
    if embed_episode_images is None:
        support_features = embed(torch.stack(support_images).to(device))
        query_features = embed(torch.stack(query_images).to(device))
    else:
        support_features = embed_episode_images(support_images)
        query_features = embed_episode_images(query_images)
    support_labels_device = support_labels.to(support_features.device)
    prototypes = torch.stack([
        F.normalize(support_features[support_labels_device == i].mean(0), dim=0)
        for i in range(len(classes))
    ])
    logits = query_features @ prototypes.T
    return logits.cpu(), query_labels, (query_features, support_features)


@torch.no_grad()
def _vpg_logits(encoder, supports, queries, pi=0.7, epsilon=0.01, alpha=0.6):
    """Variational Patch Gating: frozen DINOv2 local/global evidence fusion."""
    classes, support_images, support_labels, query_images, query_labels = \
        _flatten_queries(supports, queries)
    support_cls, support_patches = encoder.embed_tokens(support_images)
    query_cls, query_patches = encoder.embed_tokens(query_images)
    support_labels = support_labels.to(support_cls.device)
    class_logits = []
    logit_prior = torch.logit(torch.tensor(pi, device=support_cls.device))
    for index in range(len(classes)):
        class_mask = support_labels == index
        support_global = F.normalize(support_cls[class_mask].mean(0), dim=0)
        support_dictionary = support_patches[class_mask].reshape(
            -1, support_patches.shape[-1])
        local_chunks = []
        support_count = support_dictionary.shape[0]
        log_support_count = torch.log(torch.tensor(
            support_count, device=support_dictionary.device))
        for start in range(0, len(query_patches), 8):
            # Chunk queries to keep the [Q, patches, support-patches] tensor
            # bounded even in the 50-shot BSCD-FSL setting.
            query_chunk = query_patches[start:start + 8]
            cosine = torch.einsum("qpd,sd->qps", query_chunk,
                                  support_dictionary)
            costs = 1.0 - cosine
            log_mean_exp = torch.logsumexp(-costs / epsilon, dim=-1) \
                - log_support_count
            softmin_cost = -epsilon * log_mean_exp
            local_chunks.append(
                F.softplus(logit_prior - softmin_cost).mean(dim=-1))
        local_evidence = torch.cat(local_chunks)
        global_similarity = query_cls @ support_global
        class_logits.append((1.0 - alpha) * local_evidence
                            + alpha * global_similarity)
    return torch.stack(class_logits, dim=1).cpu(), query_labels


def _linear_probe_logits(model, supports, queries, device, cosine=False, epochs=30):
    """Fit the standard support-set linear/cosine classifier for one episode."""
    classes, support_images, support_labels, query_images, query_labels = \
        _flatten_queries(supports, queries)
    with torch.no_grad():
        sup = embed_images(model, support_images, device)
        qry = embed_images(model, query_images, device)
    head = torch.nn.Linear(sup.shape[-1], len(classes), bias=not cosine).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)
    y = support_labels.to(device)
    with PhaseTimer(device) as train_timer:
        for _ in range(epochs):
            if cosine:
                logits = 10.0 * F.normalize(sup, dim=-1) @ F.normalize(head.weight, dim=-1).T
            else:
                logits = head(sup)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with PhaseTimer(device) as infer_timer, torch.no_grad():
        if cosine:
            logits = 10.0 * F.normalize(qry, dim=-1) @ F.normalize(head.weight, dim=-1).T
        else:
            logits = head(qry)
    record("train_time_s", train_timer.time_s)
    record("infer_time_s", infer_timer.time_s)
    record("trainable_params", sum(parameter.numel() for parameter in head.parameters()))
    record("optimizer_updates", epochs)
    return logits.cpu(), query_labels


def _relationnet_logits(model, supports, queries, device, epochs=10,
                        lr=5e-4, hidden=64, max_pairs_per_class=25,
                        seed=0):
    """RelationNet head over final pooled frozen ResNet-18 features."""
    classes, support_images, support_labels, query_images, query_labels = \
        _flatten_queries(supports, queries)
    with torch.no_grad():
        support = embed_images(model, support_images, device)
        query = embed_images(model, query_images, device)
    labels = support_labels.tolist()
    positives, negatives = [], []
    rng = random.Random(seed)
    for cls in range(len(classes)):
        ids = [i for i, label in enumerate(labels) if label == cls]
        class_pairs = [(i, j) for x, i in enumerate(ids) for j in ids[x + 1:]]
        rng.shuffle(class_pairs)
        if max_pairs_per_class > 0:
            class_pairs = class_pairs[:max_pairs_per_class]
        positives.extend((i, j, 1.0) for i, j in class_pairs)
    if not positives:
        support_labels_device = support_labels.to(device)
        prototypes = torch.stack([
            F.normalize(support[support_labels_device == cls].mean(0), dim=0)
            for cls in range(len(classes))
        ])
        with PhaseTimer(device) as infer_timer:
            logits = query @ prototypes.T
        record("train_time_s", 0.0)
        record("infer_time_s", infer_timer.time_s)
        record("trainable_params", 0)
        record("optimizer_updates", 0)
        return logits.cpu(), query_labels
    for _ in range(max(len(positives), 200)):
        first, second = rng.sample(range(len(classes)), 2)
        a = rng.choice([i for i, label in enumerate(labels) if label == first])
        b = rng.choice([i for i, label in enumerate(labels) if label == second])
        negatives.append((a, b, 0.0))
    head = torch.nn.Sequential(
        torch.nn.Linear(3 * support.shape[-1], hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1),
    ).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    pairs = positives + negatives
    updates = 0
    with PhaseTimer(device) as train_timer:
        for _ in range(epochs):
            rng.shuffle(pairs)
            for start in range(0, len(pairs), 128):
                batch = pairs[start:start + 128]
                first = torch.stack([support[i] for i, _, _ in batch])
                second = torch.stack([support[j] for _, j, _ in batch])
                relation = torch.cat([first, second, (first - second).abs()], dim=-1)
                target = torch.tensor([y for _, _, y in batch],
                                      dtype=torch.float32, device=device)
                loss = F.binary_cross_entropy_with_logits(
                    head(relation).squeeze(-1), target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
    class_logits = []
    support_offset = 0
    with PhaseTimer(device) as infer_timer, torch.no_grad():
        for cls in range(len(classes)):
            count = len(supports[classes[cls]])
            class_support = support[support_offset:support_offset + count]
            support_offset += count
            scores = []
            for start in range(0, len(query), 256):
                q = query[start:start + 256]
                expanded_q = q[:, None].expand(-1, count, -1).reshape(-1, q.shape[-1])
                expanded_s = class_support[None].expand(len(q), -1, -1).reshape(
                    -1, q.shape[-1])
                relation = torch.cat([expanded_q, expanded_s,
                                      (expanded_q - expanded_s).abs()], dim=-1)
                scores.append(head(relation).reshape(len(q), count).mean(1))
            class_logits.append(torch.cat(scores))
    record("train_time_s", train_timer.time_s)
    record("infer_time_s", infer_timer.time_s)
    record("trainable_params", sum(parameter.numel() for parameter in head.parameters()))
    record("optimizer_updates", updates)
    return torch.stack(class_logits, dim=1).detach().cpu(), query_labels


@torch.no_grad()
def _vpg_resnet18_logits(tower, supports, queries, device,
                         pi=0.7, epsilon=0.01, alpha=0.6, feature_cache=None,
                         feature_level="l3"):
    """VPG-style local and global evidence from one frozen ResNet stage."""
    def stage_maps(images):
        if feature_cache is not None:
            return feature_cache.get(images, feature_level)[1]
        maps = extract_layer3(tower, images, device)
        return tower.layer4(maps) if feature_level == "l4" else maps

    classes = sorted(supports)
    support_maps = {c: stage_maps(supports[c]) for c in classes}
    query_maps = {c: stage_maps(queries[c]) for c in classes}
    support_local, support_global = {}, {}
    logit_prior = torch.logit(torch.tensor(pi, device=device))
    for cls in classes:
        support_local[cls] = F.normalize(
            support_maps[cls].permute(0, 2, 3, 1).flatten(0, 2), dim=-1)
        support_global[cls] = F.normalize(
            support_maps[cls].mean((2, 3)).mean(0), dim=0)
    all_logits, labels = [], []
    for local, cls in enumerate(classes):
        qmap = query_maps[cls]
        query_local = F.normalize(
            qmap.permute(0, 2, 3, 1).flatten(1, 2), dim=-1)
        query_global = F.normalize(qmap.mean((2, 3)), dim=-1)
        class_scores = []
        for support_cls in classes:
            dictionary = support_local[support_cls]
            local_chunks = []
            log_count = torch.log(torch.tensor(
                dictionary.shape[0], device=device, dtype=query_local.dtype))
            for start in range(0, len(query_local), 8):
                chunk = query_local[start:start + 8]
                cosine = torch.einsum("qpd,sd->qps", chunk, dictionary)
                cost = 1.0 - cosine
                softmin = -epsilon * (torch.logsumexp(-cost / epsilon, dim=-1)
                                      - log_count)
                local_chunks.append(F.softplus(logit_prior - softmin).mean(-1))
            local_score = torch.cat(local_chunks)
            global_score = query_global @ support_global[support_cls]
            class_scores.append((1.0 - alpha) * local_score
                                + alpha * global_score)
        all_logits.append(torch.stack(class_scores, dim=1))
        labels.extend([local] * len(queries[cls]))
    return torch.cat(all_logits).cpu(), torch.tensor(labels)


def _pair_scores_to_class_logits(model, supports, queries, device, feature_cache=None):
    """Classify each query by its mean learned pair score to support examples."""
    if isinstance(model, cv.SiameseBaseline):
        classes, support_images, _, query_images, query_labels = \
            _flatten_queries(supports, queries)
        with torch.no_grad():
            if feature_cache is None:
                support_features = embed_images(model, support_images, device)
                query_features = embed_images(model, query_images, device)
            else:
                support_features = F.normalize(model.emb_head(feature_cache.get(support_images)), dim=-1)
                query_features = F.normalize(model.emb_head(feature_cache.get(query_images)), dim=-1)
            offsets, prototypes = 0, []
            for class_name in classes:
                count = len(supports[class_name])
                prototypes.append(support_features[offsets:offsets + count].mean(0))
                offsets += count
            logits = query_features @ torch.stack(prototypes).T
        return logits.cpu(), query_labels, None

    if isinstance(model, cv.HyperComparisonNet) and model.symmetric:
        return _hyper_pair_scores_to_class_logits(
            model, supports, queries, device, feature_cache=feature_cache)

    classes, support_images, _, query_images, query_labels = \
        _flatten_queries(supports, queries)
    support_counts = [len(supports[c]) for c in classes]
    q = torch.stack(query_images).to(device)
    columns, offset = [], 0
    model.eval()
    with torch.no_grad():
        for count in support_counts:
            refs = torch.stack(support_images[offset:offset + count]).to(device)
            offset += count
            scores = []
            for start in range(0, len(q), 32):
                qb = q[start:start + 32]
                expanded_q = qb[:, None].expand(
                    -1, count, *qb.shape[1:]).reshape(-1, *qb.shape[1:])
                expanded_ref = refs[None].expand(
                    len(qb), -1, *refs.shape[1:]).reshape(-1, *refs.shape[1:])
                scores.append(model(expanded_q, expanded_ref).reshape(len(qb), count).mean(1))
            columns.append(torch.cat(scores))
    return torch.stack(columns, dim=1).cpu(), query_labels, None


def _hyper_pair_scores_to_class_logits(model, supports, queries, device,
                                       query_chunk_size=8, feature_cache=None,
                                       pair_batch_size=0, kernel_bank_size=0):
    """Exact Hyper-Sym class scores with one frozen-tower pass per image.

    The pair function is still evaluated for every query/support pair; only
    the frozen shared backbone and generated reference kernels are memoized.
    """
    classes, support_images, _, query_images, query_labels = \
        _flatten_queries(supports, queries)
    all_images = support_images + query_images
    model.eval()
    with torch.no_grad():
        embeddings, features = cv._hyper_episode_features(
            model, all_images, device, feature_cache)
        kernels = model.generate_main_kernels(features, embeddings)
        feature_maps = features["main"] if isinstance(features, dict) else features
        cosine_embeddings = F.normalize(model.emb_head(embeddings), dim=-1)

        support_count = len(support_images)
        if kernel_bank_size and model.head.downsample == "none":
            cudnn = torch.backends.cudnn
            # Dense convolution can select TF32 where the grouped path used FP32.
            with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                             benchmark_limit=cudnn.benchmark_limit,
                             deterministic=cudnn.deterministic, allow_tf32=False):
                forward = model.head.score_grid(
                    feature_maps[support_count:], kernels[:support_count], kernel_bank_size)
                reverse = model.head.score_grid(
                    feature_maps[:support_count], kernels[support_count:], kernel_bank_size)
            cosine = cosine_embeddings[support_count:] @ cosine_embeddings[:support_count].T
            scores = cosine + model.combine_alpha * (0.5 * (forward + reverse.T))
            logits = torch.stack([group.mean(1) for group in scores.split(
                [len(supports[cls]) for cls in classes], dim=1)], dim=1)
            return logits.cpu(), query_labels, None
        if pair_batch_size:
            # Traverse the same query × support grid in larger contiguous batches.
            pair_scores = []
            total_pairs = len(query_images) * support_count
            for start in range(0, total_pairs, pair_batch_size):
                linear = torch.arange(start, min(start + pair_batch_size, total_pairs),
                                      device=embeddings.device)
                query = linear // support_count + support_count
                support = linear % support_count
                forward = model.head(feature_maps[query], kernels[support])
                reverse = model.head(feature_maps[support], kernels[query])
                cosine = (cosine_embeddings[query] * cosine_embeddings[support]).sum(-1)
                pair_scores.append(cosine + model.combine_alpha * (0.5 * (forward + reverse)))
            scores = torch.cat(pair_scores).reshape(len(query_images), support_count)
            logits = torch.stack([group.mean(1) for group in scores.split(
                [len(supports[cls]) for cls in classes], dim=1)], dim=1)
            return logits.cpu(), query_labels, None
        support_features = feature_maps[:support_count]
        query_features = feature_maps[support_count:]
        support_kernels = kernels[:support_count]
        query_kernels = kernels[support_count:]
        support_cosines = cosine_embeddings[:support_count]
        query_cosines = cosine_embeddings[support_count:]

        class_logits, support_offset = [], 0
        total_queries = len(query_features)
        for class_name in classes:
            count = len(supports[class_name])
            class_support_features = support_features[
                support_offset:support_offset + count]
            class_support_kernels = support_kernels[
                support_offset:support_offset + count]
            class_support_cosines = support_cosines[
                support_offset:support_offset + count]
            support_offset += count

            query_scores = []
            # Limit per-call pair tensors as the number of support images grows.
            batch_size = min(query_chunk_size, max(1, 64 // count))
            for start in range(0, total_queries, batch_size):
                q_features = query_features[start:start + batch_size]
                q_kernels = query_kernels[start:start + batch_size]
                q_cosines = query_cosines[start:start + batch_size]
                q_count = len(q_features)

                # reference=support, candidate=query
                forward_features = q_features[:, None].expand(
                    -1, count, *q_features.shape[1:]).reshape(
                        q_count * count, *q_features.shape[1:])
                forward_kernels = class_support_kernels[None].expand(
                    q_count, *class_support_kernels.shape).reshape(
                        q_count * count, *class_support_kernels.shape[1:])
                forward = model.head(
                    forward_features, forward_kernels).reshape(q_count, count)

                # Symmetric reverse: reference=query, candidate=support.
                reverse_features = class_support_features[None].expand(
                    q_count, *class_support_features.shape).reshape(
                        q_count * count, *class_support_features.shape[1:])
                reverse_kernels = q_kernels[:, None].expand(
                    -1, count, *q_kernels.shape[1:]).reshape(
                        q_count * count, *q_kernels.shape[1:])
                reverse = model.head(
                    reverse_features, reverse_kernels).reshape(q_count, count)

                cosine = q_cosines @ class_support_cosines.T
                head_score = 0.5 * (forward + reverse)
                scores = cosine + model.combine_alpha * head_score
                query_scores.append(scores.mean(dim=1))
            class_logits.append(torch.cat(query_scores))
        logits = torch.stack(class_logits, dim=1)
    return logits.cpu(), query_labels, None


def _classification_pair_accuracy(logits, labels, seed):
    """Pairwise ranking on query-query class score vectors (secondary metric)."""
    rng = random.Random(seed)
    vectors = F.normalize(logits.float(), dim=-1)
    labels = labels.tolist()
    class_indices = {}
    for index, label in enumerate(labels):
        class_indices.setdefault(label, []).append(index)
    classes = sorted(class_indices)
    positive, negative = [], []
    for cls in classes:
        ids = class_indices[cls]
        pairs = [(ids[a], ids[b]) for a in range(len(ids))
                 for b in range(a + 1, len(ids))]
        rng.shuffle(pairs)
        positive.extend(pairs[:5])
        other = [c for c in classes if c != cls]
        for _ in range(min(5, len(ids))):
            if other:
                other_ids = class_indices[rng.choice(other)]
                negative.append((rng.choice(ids), rng.choice(other_ids)))
    if not positive or not negative:
        return float("nan")

    def scores(pairs):
        indices = torch.tensor(pairs, device=vectors.device)
        return (vectors[indices[:, 0]] * vectors[indices[:, 1]]).sum(-1)

    pos, neg = scores(positive), scores(negative)
    return (pos[:, None] > neg[None, :]).float().mean().item()


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / (len(values) ** 0.5)


def _make_args(ns, seed):
    return SimpleNamespace(
        device=ns.device, baseline_seed=seed,
        baseline_epochs=ns.baseline_epochs, baseline_lr=ns.baseline_lr,
        batch_size=ns.batch_size, num_workers=ns.num_workers,
        neg_same_domain_ratio=ns.neg_same_domain_ratio,
        feature_level=ns.feature_level, n_kernels=ns.n_kernels,
        out_ch=ns.out_ch, lr_side=ns.lr_side, adapt_epochs=ns.adapt_epochs,
        max_adapt_pos_pairs_per_class=ns.max_adapt_pos_pairs_per_class,
        cache_frozen_pair_features=True,
        hyper_pair_batch_size=ns.hyper_pair_batch_size,
        hyper_kernel_bank_size=ns.hyper_kernel_bank_size,
        levels="l2,l3", residual_levels="l3", side_ch=32,
        multi_hidden=32, rn_epochs=ns.rn_epochs, rn_lr=ns.rn_lr,
        rn_hidden=ns.rn_hidden,
        rn_max_pairs_per_class=ns.rn_max_pairs_per_class,
        relationgcn_feature_level=ns.relationgcn_feature_level,
        relationgcn_epochs=ns.relationgcn_epochs,
        relationgcn_lr=ns.relationgcn_lr,
        relationgcn_kernels=ns.relationgcn_kernels,
        relationgcn_max_pairs_per_class=ns.relationgcn_max_pairs_per_class,
        tsa_epochs=ns.tsa_epochs, tsa_lr=ns.tsa_lr,
        tsa_beta_lr=ns.tsa_beta_lr,
        ft_lr=1e-5, ft_epochs=15, ft_patience=3,
        ft_lr_patience=2, ft_val_frac=0.2, K=ns.shots,
    )


def _evaluate_arch(arch, ckpt, supports, queries, args, seed,
                   base_model, feature_cache, baseline_init_rng, include_direct_pair=False,
                   profile_runtime=False):
    cv.set_seed(seed)
    evaluation_timer = PhaseTimer(args.device)
    evaluation_timer.__enter__()
    if arch == "baseline-rn18":
        logits, labels, _ = _pair_scores_to_class_logits(
            base_model, supports, queries, args.device, feature_cache=feature_cache)
    elif arch in {"protonet-rn18", "linear-rn18", "cosclf-rn18",
                  "relationnet-rn18"}:
        def embed_pooled(images):
            return F.normalize(feature_cache.get(images), dim=-1)

        model = SimpleNamespace(embed_images=embed_pooled)
        if arch == "protonet-rn18":
            logits, labels, _ = _prototype_logits(
                embed_pooled, supports, queries, args.device,
                embed_episode_images=embed_pooled)
        elif arch == "linear-rn18":
            torch.set_rng_state(baseline_init_rng)
            logits, labels = _linear_probe_logits(
                model, supports, queries, args.device, epochs=args.rn_epochs)
        elif arch == "cosclf-rn18":
            torch.set_rng_state(baseline_init_rng)
            logits, labels = _linear_probe_logits(
                model, supports, queries, args.device, cosine=True,
                epochs=args.rn_epochs)
        else:
            torch.set_rng_state(baseline_init_rng)
            logits, labels = _relationnet_logits(
                model, supports, queries, args.device,
                epochs=args.rn_epochs, lr=args.rn_lr,
                hidden=args.rn_hidden,
                max_pairs_per_class=args.rn_max_pairs_per_class, seed=seed)
    elif arch in {"relationgcn", "relationgcn-full"}:
        torch.set_rng_state(baseline_init_rng)
        logits, labels = relationgcn_classification_logits(
            base_model, supports, queries, args.device,
            dense=(arch == "relationgcn-full"),
            ft_epochs=args.relationgcn_epochs, lr=args.relationgcn_lr,
            n_kernels=args.relationgcn_kernels,
            max_pairs_per_class=args.relationgcn_max_pairs_per_class,
            seed=seed, feature_level=args.relationgcn_feature_level, feature_cache=feature_cache,
        )
    elif arch == "tsa-resnet18":
        model = cv.SiameseBaseline(embedding_dim=128, pretrained=False)
        model.tower.load_state_dict(ckpt["tower"])
        model.emb_head.load_state_dict(ckpt["head"])
        model = model.to(args.device).eval()
        logits, labels = tsa_resnet18_classification_logits(
            model.tower, supports, queries, args.device,
            max_iter=args.tsa_epochs, lr_adapter=args.tsa_lr,
            lr_beta=args.tsa_beta_lr,
        )
    elif arch in VPG_RESNET_LEVELS:
        logits, labels = _vpg_resnet18_logits(
            base_model.tower, supports, queries, args.device, feature_cache=feature_cache,
            feature_level=VPG_RESNET_LEVELS[arch])
    elif arch == "hyper-sym":
        model = cv.build_from_baseline("hyper-sym", ckpt, args)
        model = cv.adapt_model(model, supports, args, "hyper-sym", feature_cache=feature_cache)
        with (PhaseTimer(args.device) if profile_runtime else nullcontext()) as infer_timer:
            logits, labels, _ = _hyper_pair_scores_to_class_logits(
                model, supports, queries, args.device, feature_cache=feature_cache,
                pair_batch_size=getattr(args, "hyper_pair_batch_size", 0),
                kernel_bank_size=getattr(args, "hyper_kernel_bank_size", 0))
        if infer_timer is not None:
            record("infer_time_s", infer_timer.time_s)
    elif arch in BASELINE_ARCHS or arch == "baseline":
        model = cv._build_baseline_with_embed(ckpt, args).eval()
        if arch == "protonet":
            logits, labels, _ = _prototype_logits(
                model.embed, supports, queries, args.device)
        elif arch == "linear":
            logits, labels = _linear_probe_logits(
                model, supports, queries, args.device)
        elif arch == "cosclf":
            logits, labels = _linear_probe_logits(
                model, supports, queries, args.device, cosine=True)
        elif arch == "baseline":
            logits, labels, _ = _pair_scores_to_class_logits(
                model, supports, queries, args.device)
        else:
            logits, labels, _ = _pair_scores_to_class_logits(
                model, supports, queries, args.device)
    else:
        raise ValueError("Unsupported architecture: {}".format(arch))
    evaluation_timer.__exit__(None, None, None)
    timing = get_stats()
    train_time = timing.get("train_time_s", 0.0)
    if "train_time_s" not in timing:
        record("train_time_s", 0.0)
    if "infer_time_s" not in timing:
        record("infer_time_s", max(evaluation_timer.time_s - train_time, 0.0))
    top1 = (logits.argmax(-1) == labels).float().mean().item()
    result = (top1, _classification_pair_accuracy(logits, labels, seed))
    if include_direct_pair:
        direct = (cv.eval_pair_acc(model, queries, 5, seed, feature_cache=feature_cache)
                  if arch == "hyper-sym" else None)
        return (*result, direct)
    return result


def _parse_args(benchmark):
    cfg = BENCHMARKS[benchmark]
    parser = argparse.ArgumentParser(description=cfg["description"])
    parser.add_argument("--data-root", default=cfg["default_root"])
    parser.add_argument("--source", action="append", default=None,
                        metavar="NAME=RELATIVE_OR_ABSOLUTE_PATH",
                        help="override source folder mapping; repeatable")
    parser.add_argument("--target", action="append", default=None,
                        metavar="NAME=RELATIVE_OR_ABSOLUTE_PATH",
                        help="override target folder mapping; repeatable")
    parser.add_argument("--targets", default=",".join(cfg["targets"]),
                        help="comma-separated target names from this benchmark")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--shots", default=cfg["default_shots"])
    parser.add_argument("--nested-supports", action="store_true",
                        help="Reuse episode classes and queries across all fixed shot counts")
    parser.add_argument("--way", type=int, default=5)
    parser.add_argument("--queries-per-class", type=int,
                        default=cfg["default_queries"])
    parser.add_argument("--episodes-per-seed", type=int,
                        default=cfg["episodes_per_seed"],
                        help="episodes per target/shot and source-training seed")
    parser.add_argument("--progress-every", type=int, default=20,
                        help="persist partial episode scores after this many episodes")
    parser.add_argument("--arches", default=DEFAULT_ARCHES)
    parser.add_argument("--source-classes", type=int, default=0,
                        help="0 uses every source class")
    parser.add_argument(
        "--source-images-per-class", type=int, default=0,
        help="maximum source images per class; 0 uses every available image",
    )
    parser.add_argument("--baseline-epochs", type=int, default=12)
    parser.add_argument("--baseline-lr", type=float, default=1e-4)
    parser.add_argument("--neg-same-domain-ratio", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--adapt-epochs", type=int, default=5)
    parser.add_argument("--target-image-cache", type=int, default=0,
                        help="Maximum number of decoded target tensors cached on CPU per domain")
    parser.add_argument("--hyper-pair-batch-size", type=int, default=0,
                        help="Batch size across query/support classes; 0 uses the per-class path")
    parser.add_argument("--hyper-kernel-bank-size", type=int, default=0,
                        help="Reference kernels per batched inference call; 0 uses pair batching")
    parser.add_argument("--direct-hyper-pair", action="store_true",
                        help="Also report direct image-pair ranking for Hyper-Sym")
    parser.add_argument("--profile-runtime", action="store_true",
                        help="Isolate method caches and record phase times and peak CUDA memory")
    parser.add_argument(
        "--max-adapt-pos-pairs-per-class", type=int, default=250,
        help=("cap positive support pairs per class while adapting pairwise "
              "Hyper models; 0 uses every positive pair"),
    )
    parser.add_argument("--lr-side", type=float, default=3e-4)
    parser.add_argument("--feature-level", choices=ResNetTower.STAGE_CHANNELS,
                        default="l3", help="Hyper-Sym input stage")
    parser.add_argument("--relationgcn-feature-level", choices=ResNetTower.STAGE_CHANNELS,
                        default="l3", help="Input stage for both RelationGCN variants")
    parser.add_argument("--n-kernels", type=int, default=2)
    parser.add_argument("--out-ch", type=int, default=16)
    parser.add_argument("--rn-epochs", type=int, default=10)
    parser.add_argument("--rn-lr", type=float, default=5e-4)
    parser.add_argument("--rn-hidden", type=int, default=64)
    parser.add_argument("--rn-max-pairs-per-class", type=int, default=25)
    parser.add_argument("--relationgcn-epochs", type=int, default=5)
    parser.add_argument("--relationgcn-lr", type=float, default=1e-3)
    parser.add_argument("--relationgcn-kernels", type=int, default=4)
    parser.add_argument("--relationgcn-max-pairs-per-class", type=int,
                        default=25)
    parser.add_argument("--tsa-epochs", type=int, default=40)
    parser.add_argument("--tsa-lr", type=float, default=0.5)
    parser.add_argument("--tsa-beta-lr", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    parser.add_argument("--output", default=cfg["default_output"])
    parser.add_argument("--episode-manifest", default=None,
                        help="reuse a previously saved .episodes.json manifest")
    parser.add_argument("--force-output", action="store_true",
                        help="replace an existing CSV output")
    parser.add_argument("--resume", action="store_true",
                        help="continue a run from completed CSV blocks")
    parser.add_argument("--checkpoint-dir", default="checkpoints/benchmarks")
    parser.add_argument("--force-training", action="store_true",
                        help="retrain source encoder even if its checkpoint exists")
    parser.add_argument("--require-existing-checkpoints", action="store_true",
                        help="fail if a compatible source checkpoint cannot be reused")
    parser.add_argument("--dinov3-repo", default=None,
                        help="local clone of the official DINOv3 repository")
    parser.add_argument("--dinov3-weights", default=None,
                        help="local official DINOv3 ViT-S/16 checkpoint")
    return parser.parse_args()


def run(benchmark):
    cfg = BENCHMARKS[benchmark]
    ns = _parse_args(benchmark)
    root = Path(ns.data_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()

    source_map = {name: (root / rel).resolve()
                  for name, rel in cfg["sources"].items()}
    target_map = {name: (root / rel).resolve()
                  for name, rel in cfg["targets"].items()}
    if ns.source:
        source_map.update(dict(_resolve_spec(root, item) for item in ns.source))
    if ns.target:
        target_map.update(dict(_resolve_spec(root, item) for item in ns.target))
    selected_targets = [x.strip() for x in ns.targets.split(",") if x.strip()]
    unknown_targets = sorted(set(selected_targets) - set(target_map))
    if unknown_targets:
        raise ValueError("Unknown target(s): {}. Available: {}".format(
            unknown_targets, sorted(target_map)))
    missing = [str(p) for p in list(source_map.values())
               + [target_map[n] for n in selected_targets] if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Benchmark folders are missing:\n  - " + "\n  - ".join(missing)
            + "\nExpected each folder to contain one subdirectory per class, "
              "with images beneath it. See scripts/README.md."
        )

    seeds = [int(x) for x in ns.seeds.split(",") if x.strip()]
    shots_list = [x.strip() for x in ns.shots.split(",") if x.strip()]
    nested_max = None
    if cfg.get("nested_supports") or ns.nested_supports:
        if not shots_list or any(not shot.isdigit() or int(shot) < 1 for shot in shots_list):
            raise ValueError("Nested supports require a list of positive fixed shots")
        nested_max = max(map(int, shots_list))
    arches = [x.strip() for x in ns.arches.split(",") if x.strip()]
    valid_arches = {
        "baseline-rn18", "protonet-rn18", "linear-rn18", "cosclf-rn18",
        "relationnet-rn18", "relationgcn", "relationgcn-full",
        "hyper-sym", "tsa-resnet18", *VPG_RESNET_LEVELS,
    }
    bad_arches = sorted(set(arches) - valid_arches)
    if bad_arches:
        raise ValueError("Unknown architecture(s): {}".format(bad_arches))

    output = Path(ns.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    if ns.resume and (ns.force_output or not output.is_file()):
        raise ValueError("--resume requires an existing CSV and cannot be combined "
                         "with --force-output")
    if output.exists() and not (ns.force_output or ns.resume):
        raise FileExistsError("{} already exists; pass --force-output to replace it".format(output))

    checkpoint_dir = Path(ns.checkpoint_dir)
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = PROJECT_ROOT / checkpoint_dir
    checkpoint_dir = checkpoint_dir / cfg.get("checkpoint_namespace", benchmark.replace("-", "_"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("Benchmark:", benchmark, "—", cfg["description"])
    print("Data root:", root)
    print("Sources:", source_map)
    print("Targets:", {n: target_map[n] for n in selected_targets})
    print("Seeds:", seeds, "shots:", shots_list, "arches:", arches)
    print("Episodes per seed:", ns.episodes_per_seed)

    run_config = {
        "benchmark": benchmark,
        "source_roots": {name: str(path) for name, path in source_map.items()},
        "target_roots": {name: str(target_map[name]) for name in selected_targets},
        "seeds": seeds,
        "shots": shots_list,
        "architectures": arches,
        "episodes_per_seed": ns.episodes_per_seed,
        "progress_every": ns.progress_every,
        "way": ns.way,
        "queries_per_class": ns.queries_per_class,
        "source_classes": ns.source_classes,
        "source_images_per_class": ns.source_images_per_class,
        "baseline_epochs": ns.baseline_epochs,
        "baseline_lr": ns.baseline_lr,
        "neg_same_domain_ratio": ns.neg_same_domain_ratio,
        "batch_size": ns.batch_size,
        "adapt_epochs": ns.adapt_epochs,
        "max_adapt_pos_pairs_per_class": ns.max_adapt_pos_pairs_per_class,
        "lr_side": ns.lr_side,
        "feature_level": ns.feature_level,
        "n_kernels": ns.n_kernels,
        "out_ch": ns.out_ch,
        "rn_epochs": ns.rn_epochs,
        "rn_lr": ns.rn_lr,
        "rn_hidden": ns.rn_hidden,
        "rn_max_pairs_per_class": ns.rn_max_pairs_per_class,
        "relationgcn": [ns.relationgcn_epochs, ns.relationgcn_lr,
                        ns.relationgcn_kernels,
                        ns.relationgcn_max_pairs_per_class],
        "tsa": [ns.tsa_epochs, ns.tsa_lr, ns.tsa_beta_lr],
        "device": ns.device,
    }
    # Older manifests implicitly used l3 for RelationGCN.
    if ns.relationgcn_feature_level != "l3":
        run_config["relationgcn_feature_level"] = ns.relationgcn_feature_level
    if min(ns.hyper_pair_batch_size, ns.hyper_kernel_bank_size, ns.target_image_cache) < 0:
        raise ValueError("Cache, pair batch and kernel bank sizes must be nonnegative")
    if ns.hyper_pair_batch_size:
        run_config["hyper_pair_batch_size"] = ns.hyper_pair_batch_size
    if ns.hyper_kernel_bank_size:
        run_config["hyper_kernel_bank_size"] = ns.hyper_kernel_bank_size
    if ns.target_image_cache:
        run_config["target_image_cache"] = ns.target_image_cache
    if ns.direct_hyper_pair:
        run_config["direct_hyper_pair"] = True
    if ns.profile_runtime:
        if torch.device(ns.device).type != "cuda":
            raise ValueError("Runtime and CUDA memory profiling requires a CUDA device")
        run_config["profile_runtime"] = True
    if nested_max is not None:
        run_config["nested_support_max"] = nested_max
    field = CSV_FIELDS + (["direct_pair_accuracy_mean", "direct_pair_accuracy_ci95"]
                          if ns.direct_hyper_pair else [])
    if ns.profile_runtime:
        field += ["adapt_time_s_mean", "inference_time_s_mean",
                  "peak_allocated_mib", "peak_reserved_mib"]
    config_path = output.with_suffix(output.suffix + ".config.json")
    completed_blocks = set()
    if ns.resume:
        existing_by_block = {}
        seen_rows = set()
        existing_rows = []
        with output.open(newline="", encoding="utf-8-sig") as csv_stream:
            for row in csv.DictReader(csv_stream):
                if (row.get("benchmark") != benchmark or
                        int(row.get("way", -1)) != ns.way or
                        int(row.get("queries_per_class", -1)) !=
                        ns.queries_per_class or
                        int(row.get("episodes", -1)) != ns.episodes_per_seed):
                    raise ValueError("Existing CSV rows do not match this run's "
                                     "benchmark/episode configuration")
                block = (row["target"], str(row["shots"]), int(row["seed"]))
                if (block[0] not in selected_targets or block[2] not in seeds or
                        row["arch"] not in arches or
                        block[1] not in shots_list):
                    raise ValueError("Existing CSV contains an unexpected run block: "
                                     "{}".format(block))
                row_key = block + (row["arch"],)
                if row_key in seen_rows:
                    raise ValueError("Duplicate result row in existing CSV: {}".format(
                        row_key))
                seen_rows.add(row_key)
                existing_by_block.setdefault(block, set()).add(row["arch"])
                existing_rows.append(row)
        incomplete_blocks = set()
        for block, block_arches in existing_by_block.items():
            if not block_arches.issubset(set(arches)):
                raise ValueError("Cannot resume partial architecture block {}: "
                                 "found {}, expected {}".format(
                                     block, sorted(block_arches), sorted(arches)))
            if block_arches == set(arches):
                completed_blocks.add(block)
            else:
                # A stop during the final CSV append can leave only some
                # architecture rows for a completed episode block. Drop those
                # rows and regenerate the block from its saved episode progress.
                incomplete_blocks.add(block)
        if incomplete_blocks:
            repaired_rows = [
                row for row in existing_rows
                if (row["target"], str(row["shots"]), int(row["seed"]))
                not in incomplete_blocks
            ]
            temporary_output = output.with_suffix(output.suffix + ".repair.tmp")
            with temporary_output.open("w", newline="", encoding="utf-8") as repair_stream:
                writer = csv.DictWriter(repair_stream, fieldnames=field)
                writer.writeheader()
                writer.writerows(repaired_rows)
            temporary_output.replace(output)
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as config_stream:
                saved_config = json.load(config_stream)
            # The resumable Meta Omnium run was started before the RelationNet
            # pair cap was added. At its 1–5-shot settings that cap does not
            # change any sampled pair set, so migrate only this missing default.
            if ("rn_max_pairs_per_class" not in saved_config and
                    run_config.get("rn_max_pairs_per_class") == 25):
                upgraded = dict(saved_config)
                upgraded["rn_max_pairs_per_class"] = 25
                if upgraded == run_config:
                    saved_config = upgraded
                    with config_path.open("w", encoding="utf-8") as config_stream:
                        json.dump(saved_config, config_stream, ensure_ascii=False,
                                  indent=2)
            if saved_config != run_config:
                raise ValueError("Resume configuration differs from saved run config")
        else:
            # For a run created before sidecar configs were added, row-level
            # checks above verify all recorded protocol fields; preserve the
            # reconstructed CLI configuration for future resumes.
            with config_path.open("w", encoding="utf-8") as config_stream:
                json.dump(run_config, config_stream, ensure_ascii=False, indent=2)
    else:
        with config_path.open("w", encoding="utf-8") as config_stream:
            json.dump(run_config, config_stream, ensure_ascii=False, indent=2)

    progress_path = output.with_suffix(output.suffix + ".progress.json")
    partial_progress = {"config": run_config, "blocks": {}}
    if ns.resume and progress_path.is_file():
        with progress_path.open(encoding="utf-8") as progress_stream:
            saved_progress = json.load(progress_stream)
        if ("rn_max_pairs_per_class" not in saved_progress.get("config", {}) and
                run_config.get("rn_max_pairs_per_class") == 25):
            upgraded = dict(saved_progress["config"])
            upgraded["rn_max_pairs_per_class"] = 25
            if upgraded == run_config:
                saved_progress["config"] = upgraded
                with progress_path.open("w", encoding="utf-8") as progress_stream:
                    json.dump(saved_progress, progress_stream, ensure_ascii=False)
        if saved_progress.get("config") != run_config:
            raise ValueError("Partial episode progress does not match this run config")
        partial_progress = saved_progress
    elif not ns.resume and progress_path.exists():
        raise FileExistsError(
            "Partial progress already exists at {}; resume the matching run or "
            "choose another output path".format(progress_path))

    def persist_partial_progress():
        temporary_path = progress_path.with_suffix(progress_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as progress_stream:
            json.dump(partial_progress, progress_stream, ensure_ascii=False)
        temporary_path.replace(progress_path)
    stale_progress = [
        "{}|{}|{}".format(target, shot, seed)
        for target, shot, seed in completed_blocks
        if "{}|{}|{}".format(target, shot, seed)
        in partial_progress["blocks"]
    ]
    for progress_key in stale_progress:
        partial_progress["blocks"].pop(progress_key, None)
    if stale_progress:
        persist_partial_progress()

    episode_manifest = {
        "benchmark": benchmark,
        "target_roots": {name: str(target_map[name]) for name in selected_targets},
        "sampler_seed_base": 8_104_729,
        "shared_across_source_seeds": seeds,
        "episodes_per_setting": ns.episodes_per_seed,
        "progress_every": ns.progress_every,
        "run_config": {
            "sources": {name: str(path) for name, path in source_map.items()},
            "targets": selected_targets,
            "architectures": arches,
            "shots": shots_list,
            "way": ns.way,
            "queries_per_class": ns.queries_per_class,
            "baseline_epochs": ns.baseline_epochs,
            "baseline_lr": ns.baseline_lr,
            "adapt_epochs": ns.adapt_epochs,
            "max_adapt_pos_pairs_per_class":
                ns.max_adapt_pos_pairs_per_class,
            "feature_level": ns.feature_level,
            "relationgcn_feature_level": ns.relationgcn_feature_level,
            "n_kernels": ns.n_kernels,
            "out_ch": ns.out_ch,
            "lr_side": ns.lr_side,
            "rn_max_pairs_per_class": ns.rn_max_pairs_per_class,
            "relationgcn": [ns.relationgcn_epochs, ns.relationgcn_lr,
                            ns.relationgcn_kernels,
                            ns.relationgcn_max_pairs_per_class],
            "tsa": [ns.tsa_epochs, ns.tsa_lr, ns.tsa_beta_lr],
        },
        "targets": {},
    }
    manifest_path = output.with_suffix(output.suffix + ".episodes.json")
    loaded_episode_manifest = None
    supplied_manifest = ns.episode_manifest
    if ns.resume and not supplied_manifest and manifest_path.is_file():
        supplied_manifest = str(manifest_path)
    if supplied_manifest:
        input_manifest_path = Path(supplied_manifest)
        if not input_manifest_path.is_absolute():
            input_manifest_path = PROJECT_ROOT / input_manifest_path
        with input_manifest_path.open(encoding="utf-8") as stream:
            loaded_episode_manifest = json.load(stream)
        if loaded_episode_manifest.get("benchmark") != benchmark:
            raise ValueError("Episode manifest benchmark mismatch: {}".format(
                loaded_episode_manifest.get("benchmark")))
        expected_roots = episode_manifest["target_roots"]
        loaded_roots = loaded_episode_manifest.get("target_roots", {})
        if any(loaded_roots.get(name) != path
               for name, path in expected_roots.items()):
            raise ValueError("Episode manifest target paths do not match this run")
        if ns.episode_manifest:
            for target in selected_targets:
                for setting in shots_list:
                    episodes = loaded_episode_manifest["targets"].get(target, {}).get(setting, [])
                    if len(episodes) < ns.episodes_per_seed:
                        raise ValueError(f"Episode manifest is incomplete for {target}, K={setting}")
                if nested_max is not None:
                    target_episodes = loaded_episode_manifest["targets"][target]
                    largest = target_episodes[str(nested_max)]
                    for setting in shots_list:
                        k = int(setting)
                        for full, subset in zip(largest[:ns.episodes_per_seed],
                                                target_episodes[setting][:ns.episodes_per_seed]):
                            expected = [{**cls, "support": cls["support"][:k]}
                                        for cls in full["classes"]]
                            if subset != {**full, "shots": k, "classes": expected}:
                                raise ValueError(f"Episode manifest has non-nested supports for {target}, K={k}")
    elif ns.resume:
        print("Rebuilding deterministic episode manifest for previous run", flush=True)
        for target_name in selected_targets:
            target = FolderEpisodeDataset(target_map[target_name])
            episode_manifest["targets"][target_name] = {}
            for shot_setting in shots_list:
                saved_episodes = []
                for episode_id in range(ns.episodes_per_seed):
                    episode_seed = 8_104_729 + episode_id
                    shots = (random.Random(episode_seed + 31).randint(1, 5)
                             if shot_setting == "variable" else int(shot_setting))
                    entry = _sample_episode_manifest(
                        target, ns.way, shots, ns.queries_per_class,
                        episode_seed, nested_max)
                    entry["episode_id"] = episode_id
                    saved_episodes.append(entry)
                episode_manifest["targets"][target_name][shot_setting] = \
                    saved_episodes
        with manifest_path.open("w", encoding="utf-8") as manifest_stream:
            json.dump(episode_manifest, manifest_stream, ensure_ascii=False,
                      indent=2)
        loaded_episode_manifest = episode_manifest
    if ns.episode_manifest:
        episode_manifest["targets"] = {
            target: {shot: loaded_episode_manifest["targets"][target][shot][:ns.episodes_per_seed]
                     for shot in shots_list}
            for target in selected_targets
        }
    elif ns.resume and loaded_episode_manifest is not None:
        for target_name in selected_targets:
            target = FolderEpisodeDataset(target_map[target_name])
            loaded_episode_manifest.setdefault("targets", {}).setdefault(
                target_name, {})
            for shot_setting in shots_list:
                setting_episodes = loaded_episode_manifest["targets"][target_name].get(
                    shot_setting)
                if setting_episodes is not None and len(setting_episodes) == \
                        ns.episodes_per_seed:
                    continue
                print("Completing episode manifest: {} shots={}".format(
                    target_name, shot_setting), flush=True)
                saved_episodes = []
                for episode_id in range(ns.episodes_per_seed):
                    episode_seed = 8_104_729 + episode_id
                    shots = (random.Random(episode_seed + 31).randint(1, 5)
                             if shot_setting == "variable" else int(shot_setting))
                    entry = _sample_episode_manifest(
                        target, ns.way, shots, ns.queries_per_class,
                        episode_seed, nested_max)
                    entry["episode_id"] = episode_id
                    saved_episodes.append(entry)
                loaded_episode_manifest["targets"][target_name][shot_setting] = \
                    saved_episodes
        episode_manifest = loaded_episode_manifest
        with manifest_path.open("w", encoding="utf-8") as manifest_stream:
            json.dump(episode_manifest, manifest_stream, ensure_ascii=False,
                      indent=2)

    def persist_episode_manifest():
        temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as manifest_stream:
            json.dump(episode_manifest, manifest_stream, ensure_ascii=False,
                      indent=2)
        temporary_path.replace(manifest_path)

    cache_levels = []
    cache_levels.extend(level for arch, level in VPG_RESNET_LEVELS.items() if arch in arches)
    if {"relationgcn", "relationgcn-full"}.intersection(arches):
        cache_levels.append(ns.relationgcn_feature_level)
    if "hyper-sym" in arches:
        cache_levels.append(ns.feature_level)
    restores_baseline_rng = bool({
        "linear-rn18", "cosclf-rn18", "relationnet-rn18",
        "relationgcn", "relationgcn-full",
    }.intersection(arches))
    baseline_init_states = {}
    output_mode = "a" if ns.resume else "w"
    with output.open(output_mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=field)
        if not ns.resume:
            writer.writeheader()
        stream.flush()
        for seed in seeds:
            args = _make_args(ns, seed)
            args._dino_encoders = {}
            sources = [FolderSourceDataset(
                path, max_classes=ns.source_classes,
                max_images_per_class=ns.source_images_per_class, seed=seed)
                for path in source_map.values()]
            empty = [str(ds.path) for ds in sources if not ds.samples]
            if empty:
                raise ValueError("No source class images found: " + ", ".join(empty))
            ckpt_path = checkpoint_dir / "source_seed_{}.pt".format(seed)
            source_meta = {
                "source_paths": [str(ds.path) for ds in sources],
                "source_counts": [len(ds.samples) for ds in sources],
                "baseline_epochs": ns.baseline_epochs,
                "baseline_lr": ns.baseline_lr,
                "batch_size": ns.batch_size,
                "neg_same_domain_ratio": ns.neg_same_domain_ratio,
            "source_images_per_class": ns.source_images_per_class,
                "source_classes": ns.source_classes,
                "seed": seed,
            }
            saved = None
            if ckpt_path.exists() and not ns.force_training:
                saved = torch.load(ckpt_path, map_location="cpu",
                                   weights_only=False)
            if saved and saved.get("metadata") == source_meta:
                source_train_s = float(saved.pop("source_train_time_s", 0.0))
                saved.pop("metadata", None)
                ckpt = saved
                print("Loaded source checkpoint:", ckpt_path)
            else:
                if ns.require_existing_checkpoints:
                    raise ValueError(f"Missing or incompatible source checkpoint: {ckpt_path}")
                if saved:
                    print("Checkpoint settings/data changed; retraining:", ckpt_path)
                with Timer(ns.device) as train_timer:
                    ckpt = cv.train_baseline_multi(sources, args)
                source_train_s = train_timer.time_s
                torch.save({**ckpt, "source_train_time_s": source_train_s,
                            "metadata": source_meta}, ckpt_path)
                print("Trained source seed {} in {:.1f}s -> {}".format(
                    seed, source_train_s, ckpt_path))

            base_model = cv._build_baseline_with_embed(ckpt, args).eval()
            for target_name in selected_targets:
                target = FolderEpisodeDataset(target_map[target_name], ns.target_image_cache)
                episode_manifest["targets"].setdefault(target_name, {})
                for shot_setting in shots_list:
                    block_key = (target_name, shot_setting, seed)
                    if block_key in completed_blocks:
                        print("  skipping completed {} shots={} seed={}".format(
                            target_name, shot_setting, seed), flush=True)
                        continue
                    progress_key = "{}|{}|{}".format(
                        target_name, shot_setting, seed)
                    block_progress = partial_progress["blocks"].get(
                        progress_key, {})
                    if block_progress:
                        if block_progress.get("architectures") != arches:
                            raise ValueError("Partial architecture list mismatch for {}".format(
                                progress_key))
                        start_episode = int(block_progress["next_episode"])
                        scores_by_arch = {
                            arch: [tuple(value) for value in
                                   block_progress["scores_by_arch"][arch]]
                            for arch in arches
                        }
                        times_by_arch = {
                            arch: list(block_progress["times_by_arch"][arch])
                            for arch in arches
                        }
                        saved_episodes = list(block_progress.get(
                            "saved_episodes", []))
                        print("  resuming {} at episode {}/{}".format(
                            progress_key, start_episode,
                            ns.episodes_per_seed), flush=True)
                    else:
                        start_episode = 0
                        scores_by_arch = {arch: [] for arch in arches}
                        times_by_arch = {arch: [] for arch in arches}
                        saved_episodes = []
                    for episode_id in range(start_episode,
                                            ns.episodes_per_seed):
                        # The exact same episode manifest is reused across the
                        # five source-training seeds and every architecture.
                        episode_seed = 8_104_729 + episode_id
                        manifest_entry = None
                        if loaded_episode_manifest is not None:
                            try:
                                manifest_entry = loaded_episode_manifest["targets"][
                                    target_name][shot_setting][episode_id]
                            except (KeyError, IndexError) as exc:
                                raise ValueError(
                                    "Episode manifest is missing {} / {} / {}".format(
                                        target_name, shot_setting, episode_id)
                                ) from exc
                        if manifest_entry is not None:
                            if (manifest_entry.get("way") != ns.way or
                                    manifest_entry.get("queries_per_class") !=
                                    ns.queries_per_class):
                                raise ValueError(
                                    "Episode manifest shape does not match CLI "
                                    "way/query settings")
                            shots = int(manifest_entry["shots"])
                        elif shot_setting == "variable":
                            shots = random.Random(episode_seed + 31).randint(1, 5)
                        else:
                            shots = int(shot_setting)
                        args.K = shots
                        if manifest_entry is None:
                            supports, queries, manifest_episode = _discover_episode(
                                target, ns.way, shots, ns.queries_per_class,
                                episode_seed, nested_max)
                        else:
                            supports, queries = _restore_episode(target, manifest_entry)
                            manifest_episode = manifest_entry
                        manifest_episode["episode_id"] = episode_id
                        if seed == seeds[0]:
                            saved_episodes.append(manifest_episode)
                        images = [image for group in (supports, queries)
                                  for class_images in group.values() for image in class_images]
                        feature_cache = FrozenEpisodeFeatures(
                            base_model.tower, args.device, images, levels=cache_levels)
                        if restores_baseline_rng and episode_seed not in baseline_init_states:
                            # Restore the head/enhancer initialization used by old runs,
                            # without rebuilding/uploading ResNet for each architecture.
                            with torch.random.fork_rng(devices=[]):
                                torch.random.default_generator.manual_seed(episode_seed)
                                cv.SiameseBaseline(embedding_dim=128, pretrained=False)
                                baseline_init_states[episode_seed] = torch.get_rng_state()
                        for arch in arches:
                            method_cache = feature_cache
                            if ns.profile_runtime:
                                reset_stats()
                                torch.cuda.synchronize(args.device)
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats(args.device)
                                method_level = VPG_RESNET_LEVELS.get(arch)
                                if arch == "hyper-sym":
                                    method_level = ns.feature_level
                                elif arch in {"relationgcn", "relationgcn-full"}:
                                    method_level = ns.relationgcn_feature_level
                                method_cache = FrozenEpisodeFeatures(
                                    base_model.tower, args.device, images,
                                    levels=(method_level,) if method_level else ())
                            started = time.perf_counter()
                            values = _evaluate_arch(
                                arch, ckpt, supports, queries, args, episode_seed,
                                base_model, method_cache, baseline_init_states.get(episode_seed),
                                include_direct_pair=ns.direct_hyper_pair,
                                profile_runtime=ns.profile_runtime)
                            if ns.profile_runtime:
                                torch.cuda.synchronize(args.device)
                                stats = get_stats()
                                values += (stats["train_time_s"], stats["infer_time_s"],
                                           torch.cuda.max_memory_allocated(args.device) / 2**20,
                                           torch.cuda.max_memory_reserved(args.device) / 2**20)
                            scores_by_arch[arch].append(tuple(
                                float(value) if value is not None else None for value in values))
                            times_by_arch[arch].append(time.perf_counter() - started)
                            del method_cache
                        if (episode_id + 1) % 20 == 0:
                            print("  {} shots={} seed={} episode={}/{}".format(
                                target_name, shot_setting, seed, episode_id + 1,
                                ns.episodes_per_seed), flush=True)
                        if ((episode_id + 1) % ns.progress_every == 0 or
                                episode_id + 1 == ns.episodes_per_seed):
                            partial_progress["blocks"][progress_key] = {
                                "architectures": arches,
                                "next_episode": episode_id + 1,
                                "scores_by_arch": scores_by_arch,
                                "times_by_arch": times_by_arch,
                                "saved_episodes": saved_episodes,
                            }
                            persist_partial_progress()

                    if seed == seeds[0]:
                        episode_manifest["targets"][target_name][shot_setting] = \
                            saved_episodes
                        persist_episode_manifest()

                    for arch in arches:
                        vals = scores_by_arch[arch]
                        top1_values = [v[0] for v in vals]
                        pair_values = [v[1] for v in vals]
                        row = {
                            "benchmark": benchmark,
                            "target": target_name,
                            "arch": arch,
                            "seed": seed,
                            "way": ns.way,
                            "shots": shot_setting if shot_setting == "variable"
                                     else int(shot_setting),
                            "queries_per_class": ns.queries_per_class,
                            "episodes": len(vals),
                            "top1_accuracy_mean": statistics.mean(top1_values),
                            "top1_accuracy_ci95": _ci95(top1_values),
                            "pair_accuracy_mean": statistics.mean(pair_values),
                            "pair_accuracy_ci95": _ci95(pair_values),
                            "source_train_time_s": source_train_s,
                            "episode_time_s_mean": statistics.mean(
                                times_by_arch[arch]),
                        }
                        if ns.direct_hyper_pair and arch == "hyper-sym":
                            direct = [v[2] for v in vals]
                            row["direct_pair_accuracy_mean"] = statistics.mean(direct)
                            row["direct_pair_accuracy_ci95"] = _ci95(direct)
                        if ns.profile_runtime:
                            row["adapt_time_s_mean"] = statistics.mean(v[-4] for v in vals)
                            row["inference_time_s_mean"] = statistics.mean(v[-3] for v in vals)
                            row["peak_allocated_mib"] = max(v[-2] for v in vals)
                            row["peak_reserved_mib"] = max(v[-1] for v in vals)
                        writer.writerow(row)
                    stream.flush()
                    partial_progress["blocks"].pop(progress_key, None)
                    persist_partial_progress()
                    print("  saved {} shots={} seed={} rows to {}".format(
                        target_name, shot_setting, seed, output))
    persist_episode_manifest()
    print("Finished:", output)
    print("Episode manifest:", manifest_path)
