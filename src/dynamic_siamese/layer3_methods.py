"""Frozen ResNet-18 layer3 methods for controlled LOOCV comparisons.

All functions consume the same fold checkpoint's ResNet tower. The encoder is
kept in eval mode and features are extracted under ``no_grad``. TSA-L3 is an
explicit layer3-only residual matrix adaptation, not an exact reproduction of
the paper's multi-layer TSA setup. VPG-ResNet18-L3 ports VPG's local/global
evidence fusion from ViT tokens to layer3 spatial cells.
"""
from itertools import combinations
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .profiler import PhaseTimer, Timer, record


def _pair_rank(vectors_by_class, seed=0, pairs_per_class=5):
    """Pairwise ranking accuracy over class-indexed query representations."""
    rng = random.Random(seed)
    classes = sorted(vectors_by_class)
    positive, negative = [], []
    for cls in classes:
        values = vectors_by_class[cls]
        if len(values) < 2:
            continue
        pairs = list(combinations(range(len(values)), 2))
        rng.shuffle(pairs)
        positive.extend((values[i], values[j])
                        for i, j in pairs[:pairs_per_class])
        other_classes = [other for other in classes if other != cls]
        for _ in range(pairs_per_class):
            if other_classes:
                other = rng.choice(other_classes)
                negative.append((values[rng.randrange(len(values))],
                                 vectors_by_class[other][rng.randrange(
                                     len(vectors_by_class[other]))]))
    if not positive or not negative:
        return float("nan")
    positive_scores = torch.stack([
        F.cosine_similarity(a, b, dim=0) for a, b in positive
    ])
    negative_scores = torch.stack([
        F.cosine_similarity(a, b, dim=0) for a, b in negative
    ])
    return (positive_scores[:, None] > negative_scores[None, :]).float().mean().item()


def extract_layer3(tower, images, device, batch_size=32):
    """Return a detached ``N x 256 x H x W`` layer3 tensor."""
    tower.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            part = images[start:start + batch_size]
            x = (part.to(device) if torch.is_tensor(part)
                 else torch.stack(part).to(device))
            h = tower.stem(x)
            h = tower.layer1(h)
            h = tower.layer2(h)
            chunks.append(tower.layer3(h).detach())
    if not chunks:
        return torch.empty(0, 256, 0, 0, device=device)
    return torch.cat(chunks)


def extract_resnet18(tower, images, device, batch_size=32):
    """Extract frozen ResNet-18 final pooled features (post-layer4 GAP)."""
    tower.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            part = images[start:start + batch_size]
            x = (part.to(device) if torch.is_tensor(part)
                 else torch.stack(part).to(device))
            chunks.append(tower(x).detach())
    if not chunks:
        return torch.empty(0, 512, device=device)
    return torch.cat(chunks)


class _TSAConv(nn.Module):
    """Frozen convolution plus a trainable parallel 1x1 matrix adapter."""
    def __init__(self, conv, init_scale=1e-4):
        super().__init__()
        self.base = conv
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        adapter = nn.Conv2d(
            conv.in_channels, conv.out_channels, kernel_size=1,
            stride=conv.stride, padding=0, bias=False,
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        nn.init.zeros_(adapter.weight)
        # TSA's identity-style initialization, generalized to channel-changing
        # convolutions by initializing the overlapping channel subspace.
        with torch.no_grad():
            overlap = min(conv.in_channels, conv.out_channels)
            idx = torch.arange(overlap, device=adapter.weight.device)
            adapter.weight[idx, idx, 0, 0] = init_scale
        self.adapter = adapter

    def forward(self, x):
        return self.base(x) + self.adapter(x)


def attach_tsa_adapters(tower, init_scale=1e-4):
    """Attach TSA parallel matrix adapters throughout ResNet residual stages.

    The original TSA design adapts convolutional layers in blocks 1–4. The
    stem remains task-agnostic; each Conv2d inside layer1..layer4 receives a
    parallel pointwise matrix adapter, including projection convolutions.
    """
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(tower, stage_name)
        for module in list(stage.modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, nn.Conv2d) and not isinstance(child, _TSAConv):
                    setattr(module, child_name, _TSAConv(child, init_scale))
    return tower


def tsa_resnet18_pair_accuracy(tower, supports, queries, device,
                               max_iter=40, lr_adapter=0.5, lr_beta=1.0,
                               pairs_per_class=5, seed=0):
    """Full-stage TSA adaptation with pre-classifier alignment and NCC.

    Uses ResNet-18 residual adapters across all four residual stages, followed
    by a learnable feature alignment and nearest-centroid classification. This
    follows TSA's architecture much more closely than a pooled layer3 matrix.
    The research metric remains query pair ranking over class-score vectors.
    """
    logits, _, classes = _tsa_resnet18_logits(
        tower, supports, queries, device, max_iter, lr_adapter, lr_beta)
    vectors = F.normalize(logits, dim=-1).cpu()
    query_vectors = dict(zip(classes, vectors.split([len(queries[c]) for c in classes])))
    return _pair_rank(query_vectors, seed, pairs_per_class)


def tsa_resnet18_classification_logits(tower, supports, queries, device,
                                      max_iter=40, lr_adapter=0.5,
                                      lr_beta=1.0):
    """Fit full-stage TSA on support labels and return query logits."""
    steps = max_iter if min(map(len, supports.values())) >= 2 else 0
    logits, labels, _ = _tsa_resnet18_logits(
        tower, supports, queries, device, steps, lr_adapter, lr_beta)
    return logits.cpu(), labels


def _tsa_resnet18_logits(tower, supports, queries, device, steps,
                        lr_adapter, lr_beta):
    classes = sorted(supports)
    attach_tsa_adapters(tower)
    for parameter in tower.parameters():
        parameter.requires_grad_(False)
    for name, parameter in tower.named_parameters():
        if ".adapter." in name:
            parameter.requires_grad_(True)
    tower.eval()
    adapter_params = [p for name, p in tower.named_parameters()
                      if ".adapter." in name and p.requires_grad]
    beta = nn.Linear(512, 512, bias=False).to(device)
    nn.init.eye_(beta.weight)
    optimizer = torch.optim.Adadelta([
        {"params": adapter_params, "lr": lr_adapter},
        {"params": list(beta.parameters()), "lr": lr_beta},
    ])
    support_counts = [len(supports[c]) for c in classes]
    support_labels = torch.arange(len(classes), device=device).repeat_interleave(
        torch.tensor(support_counts, device=device))
    counts = torch.tensor(support_counts, device=device).unsqueeze(1)
    query_images = [image for c in classes for image in queries[c]]

    def stem_batches(images):
        with torch.no_grad():
            return [tower.stem(torch.stack(images[i:i + 32]).to(device))
                    for i in range(0, len(images), 32)]

    def transform(stem_outputs):
        features = []
        for x in stem_outputs:
            for stage in tower.stages().values():
                x = stage(x)
            features.append(tower.pool(x).flatten(1))
        return F.normalize(beta(torch.cat(features)), dim=-1)

    with PhaseTimer(device) as train_timer:
        support_stem = stem_batches([image for c in classes for image in supports[c]])
        for _ in range(steps):
            features = transform(support_stem)
            sums = torch.stack([group.sum(0) for group in features.split(support_counts)])
            prototypes = F.normalize(sums / counts, dim=-1)
            logits = 20.0 * features @ prototypes.T
            loo = (sums[support_labels] - features) / (counts[support_labels] - 1).clamp_min(1)
            own_logits = 20.0 * (features * F.normalize(loo, dim=-1)).sum(-1)
            logits = logits.scatter(1, support_labels[:, None], own_logits[:, None])
            loss = F.cross_entropy(logits, support_labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    with PhaseTimer(device) as infer_timer, torch.no_grad():
        features = transform(support_stem)
        prototypes = torch.stack([
            F.normalize(group.mean(0), dim=0) for group in features.split(support_counts)
        ])
        logits = 20.0 * transform(stem_batches(query_images)) @ prototypes.T
    labels = torch.arange(len(classes)).repeat_interleave(
        torch.tensor([len(queries[c]) for c in classes]))
    record("train_time_s", train_timer.time_s)
    record("infer_time_s", infer_timer.time_s)
    record("trainable_params", sum(p.numel() for p in adapter_params) + beta.weight.numel())
    record("optimizer_updates", steps)
    return logits, labels, classes


def layer3_cosine_pair_accuracy(tower, supports, queries, device,
                                pairs_per_class=5, seed=0):
    """Direct cosine baseline on globally pooled, normalized layer3 maps."""
    with Timer(device) as timer:
        vectors = {}
        for cls, images in queries.items():
            maps = extract_layer3(tower, images, device)
            vectors[cls] = F.normalize(maps.mean(dim=(2, 3)), dim=-1).cpu()
        score = _pair_rank(vectors, seed, pairs_per_class)
    record("infer_time_s", timer.time_s)
    record("trainable_params", 0)
    record("optimizer_updates", 0)
    return score


def _episode_maps(tower, supports, queries, device):
    classes = sorted(supports)
    support_maps = {cls: extract_layer3(tower, supports[cls], device)
                    for cls in classes}
    query_maps = {cls: extract_layer3(tower, queries[cls], device)
                  for cls in classes}
    support_x = torch.cat([support_maps[cls].mean(dim=(2, 3))
                           for cls in classes])
    support_y = torch.cat([
        torch.full((len(support_maps[cls]),), i, dtype=torch.long,
                   device=device)
        for i, cls in enumerate(classes)
    ])
    query_x = {cls: F.normalize(query_maps[cls].mean(dim=(2, 3)), dim=-1)
               for cls in classes}
    return classes, F.normalize(support_x, dim=-1), support_y, query_x


def protonet_layer3_pair_accuracy(tower, supports, queries, device,
                                  pairs_per_class=5, seed=0):
    """ProtoNet over the shared frozen ResNet-18 layer3 representation."""
    with Timer(device) as timer:
        classes, support_x, support_y, query_x = _episode_maps(
            tower, supports, queries, device)
        prototypes = torch.stack([
            F.normalize(support_x[support_y == i].mean(0), dim=0)
            for i in range(len(classes))
        ])
        vectors = {}
        for i, cls in enumerate(classes):
            posterior = (20.0 * (query_x[cls] @ prototypes.T)).softmax(-1)
            vectors[cls] = F.normalize(posterior, dim=-1).cpu()
        score = _pair_rank(vectors, seed, pairs_per_class)
    record("infer_time_s", timer.time_s)
    record("trainable_params", 0)
    record("optimizer_updates", 0)
    return score


def vpg_resnet18_l3_pair_accuracy(tower, supports, queries, device,
                                  pairs_per_class=5, seed=0, pi=0.7,
                                  epsilon=0.01, alpha=0.6,
                                  feature_cache=None):
    """VPG-style local patch evidence on ResNet18 layer3 spatial cells.

    Each layer3 location is treated as a local descriptor; global evidence is
    cosine similarity between pooled layer3 vectors in place of ViT CLS.
    """
    def stage_maps(images):
        if feature_cache is not None:
            return feature_cache.get(images, "l3")[1]
        return extract_layer3(tower, images, device)

    classes = sorted(supports)
    with Timer(device) as timer:
        support_maps = {c: stage_maps(supports[c])
                        for c in classes}
        query_maps = {c: stage_maps(queries[c])
                      for c in classes}
        support_local, support_global = {}, {}
        logit_prior = torch.logit(torch.tensor(pi, device=device))
        for cls in classes:
            # N,C,H,W -> N*H*W,C patch dictionary; all descriptors L2 normed.
            support_local[cls] = F.normalize(
                support_maps[cls].permute(0, 2, 3, 1).reshape(-1, 256), dim=-1)
            support_global[cls] = F.normalize(
                support_maps[cls].mean((2, 3)).mean(0), dim=0)

        vectors = {}
        for query_cls in classes:
            query_local = F.normalize(
                query_maps[query_cls].permute(0, 2, 3, 1).reshape(
                    len(query_maps[query_cls]), -1, 256), dim=-1)
            query_global = F.normalize(query_maps[query_cls].mean((2, 3)), dim=-1)
            class_scores = []
            for support_cls in classes:
                local_chunks = []
                dictionary = support_local[support_cls]
                for start in range(0, len(query_local), 8):
                    q = query_local[start:start + 8]
                    cosine = torch.einsum("qpd,sd->qps", q, dictionary)
                    log_mean_exp = torch.logsumexp(
                        -(1.0 - cosine) / epsilon, dim=-1
                    ) - torch.log(torch.tensor(
                        dictionary.shape[0], device=device,
                        dtype=cosine.dtype))
                    softmin_cost = -epsilon * log_mean_exp
                    local_chunks.append(
                        F.softplus(logit_prior - softmin_cost).mean(-1))
                local_evidence = torch.cat(local_chunks)
                global_evidence = query_global @ support_global[support_cls]
                class_scores.append((1.0 - alpha) * local_evidence
                                    + alpha * global_evidence)
            vectors[query_cls] = F.normalize(
                torch.stack(class_scores, dim=1), dim=-1).cpu()
        score = _pair_rank(vectors, seed, pairs_per_class)
    record("infer_time_s", timer.time_s)
    record("trainable_params", 0)
    record("optimizer_updates", 0)
    return score


def tsa_l3_pair_accuracy(tower, supports, queries, device, epochs=20,
                         lr=1e-2, pairs_per_class=5, seed=0):
    """Layer3-only TSA-style residual matrix + nearest-centroid adaptation.

    The learned map is ``x + x @ delta`` (parallel residual matrix), and the
    support loss is episodic nearest-centroid cross entropy. This is a clearly
    scoped layer3 adaptation, not the paper's complete multi-layer setup.
    """
    with Timer(device) as timer:
        classes, support_x, support_y, query_x = _episode_maps(
            tower, supports, queries, device)
        delta = torch.nn.Parameter(torch.zeros(256, 256, device=device))
        optimizer = torch.optim.Adam([delta], lr=lr)
        for _ in range(epochs):
            transformed = F.normalize(support_x + support_x @ delta, dim=-1)
            class_means = torch.stack([
                transformed[support_y == i].sum(0)
                / (support_y == i).sum().clamp_min(1)
                for i in range(len(classes))
            ])
            prototypes = F.normalize(class_means, dim=-1)
            logits = 20.0 * transformed @ prototypes.T
            # Leave each training image out of its own target centroid to
            # avoid the support-query self-match shortcut during adaptation.
            logits_rows = []
            for row, label in enumerate(support_y.tolist()):
                same_class = support_y == label
                count = same_class.sum()
                loo_mean = (transformed[same_class].sum(0)
                            - transformed[row]) / (count - 1).clamp_min(1)
                self_logit = 20.0 * (
                    transformed[row] * F.normalize(loo_mean, dim=0)).sum()
                class_ids = torch.arange(len(classes), device=device)
                logits_rows.append(torch.where(
                    class_ids == label, self_logit, logits[row]))
            logits = torch.stack(logits_rows)
            loss = F.cross_entropy(logits, support_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            transformed = F.normalize(support_x + support_x @ delta, dim=-1)
            prototypes = torch.stack([
                F.normalize(transformed[support_y == i].mean(0), dim=0)
                for i in range(len(classes))
            ])
            vectors = {}
            for cls in classes:
                query = F.normalize(query_x[cls] + query_x[cls] @ delta, dim=-1)
                logits = 20.0 * query @ prototypes.T
                vectors[cls] = F.normalize(logits, dim=-1).cpu()
            score = _pair_rank(vectors, seed, pairs_per_class)
    record("train_time_s", timer.time_s)
    record("trainable_params", sum(p.numel() for p in [delta]))
    record("optimizer_updates", epochs)
    return score
