"""Classification and pair ranking with prototype-routed support kernels."""
from itertools import combinations
import random

import torch
import torch.nn.functional as F

from benchmark_episode_runner import (
    _classification_pair_accuracy, _flatten_queries, _hyper_pair_scores_to_class_logits,
)
from dynamic_siamese.utils import pair_accuracy
from dynamic_siamese.profiler import PhaseTimer, record


def routed_scores(model, maps, embeddings, pooled, support_labels, all_classes=False):
    """Only labelled supports and unlabelled image features enter routing."""
    count = len(support_labels)
    groups = [torch.where(support_labels == c)[0] for c in support_labels.unique(sorted=True)]
    prototypes = F.normalize(torch.stack([embeddings[g].mean(0) for g in groups]))
    logits = embeddings @ prototypes.T
    routes = logits.argmax(1)
    donors = torch.stack([g[0] for g in groups])
    kernels = model.kernel_gen(maps[donors], pooled[donors])
    # response[i, c] is the directional head score on image i with donor c.
    response = torch.empty(len(maps), len(groups), device=maps.device)
    for c, kernel in enumerate(kernels):
        for start in range(0, len(maps), 32):
            batch = maps[start:start + 32]
            response[start:start + len(batch), c] = model.head(
                batch, kernel.expand(len(batch), *kernel.shape))
    forward = response[:, routes]
    scores = embeddings @ embeddings.T + model.combine_alpha * (forward + forward.T) / 2
    class_scores = torch.stack([scores[count:, g].mean(1) for g in groups], dim=1)
    if all_classes:
        cosine = embeddings[count:] @ embeddings[:count].T
        class_scores = torch.stack([cosine[:, g].mean(1) for g in groups], dim=1)
        class_scores = class_scores + model.combine_alpha * response[count:]
    return class_scores, scores[count:, count:], logits[count:]


def rank_query_pairs(scores, labels, seed):
    rng = random.Random(seed)
    groups = [torch.where(labels == c)[0].tolist() for c in labels.unique(sorted=True)]
    pos, neg = [], []
    for cls, ids in enumerate(groups):
        pairs = list(combinations(ids, 2))
        rng.shuffle(pairs)
        pos.extend(pairs[:5])
        others = [j for j in range(len(groups)) if j != cls]
        for _ in range(5):
            other = groups[rng.choice(others)]
            neg.append((rng.choice(ids), rng.choice(other)))
    def values(pairs):
        left, right = zip(*pairs)
        return scores[list(left), list(right)]
    return pair_accuracy(values(pos), values(neg))


@torch.inference_mode()
def evaluate(method, model, supports, queries, cache, seed, device):
    import cross_validate as cv
    model.eval()
    infer_timer = PhaseTimer(device)
    infer_timer.__enter__()
    routing_stats = {}
    classes, support, labels, query, truth = _flatten_queries(supports, queries)
    if method == "hyper-sym-classification":
        logits, truth, _ = _hyper_pair_scores_to_class_logits(
            model, supports, queries, device, feature_cache=cache)
        # Keep the benchmark's secondary pair metric aligned across methods:
        # cosine similarity between each query's class-score vectors. Preserve
        # direct pair-ranking accuracy separately for the project's original
        # pair-scoring protocol.
        pair = _classification_pair_accuracy(logits, truth, seed)
        direct_pair = cv.eval_pair_acc(
            model, queries, 5, seed, feature_cache=cache)
    elif method == "prototype-router":
        pooled = cache.get(support + query)
        e = F.normalize(model.emb_head(pooled))
        prototypes = F.normalize(torch.stack([
            e[:len(support)][labels.to(device) == c].mean(0) for c in range(len(classes))]))
        logits = e[len(support):] @ prototypes.T
        pair = _classification_pair_accuracy(logits, truth, seed)
    else:
        pooled, maps = cache.get(support + query, model.feature_level)
        logits, matrix, routing_logits = routed_scores(model, maps, F.normalize(model.emb_head(pooled)),
                                       pooled, labels.to(device),
                                       all_classes=method == "class-kernel-hyper")
        ranking = routing_logits.topk(min(3, len(classes)), dim=1).indices.cpu()
        routing_stats = {
            "route_top1": (ranking[:, 0] == truth).float().mean().item(),
            "route_top3": (ranking == truth[:, None]).any(1).float().mean().item(),
        }
        pair = rank_query_pairs(matrix, truth, seed)
    result = {**routing_stats, "own": pair,
              "top1": (logits.argmax(1).cpu() == truth).float().mean().item()}
    if method == "hyper-sym-classification":
        result["direct_pair"] = direct_pair
    infer_timer.__exit__(None, None, None)
    record("infer_time_s", infer_timer.time_s)
    return result
