"""Baseline methods for few-shot adaptation comparison.

All baselines:
- Use baseline encoder (frozen unless stated)
- Return pair_accuracy (float) comparable to eval_pair_acc
- Record train_time_s and infer_time_s via profiler
"""
import random as _r
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .profiler import Timer, record


def _embedding_dim(model):
    """Allow frozen feature adapters to expose a non-head embedding width."""
    return int(getattr(model, "feature_dim", model.emb_head.out_features))


def embed_images(model, images, device):
    if hasattr(model, "embed_images"):
        return model.embed_images(images)
    return model.embed(torch.stack(images).to(device))


def _collect_embeddings(model, supports, queries, device):
    """Extract embeddings for all supports/queries (recorded as infer)."""
    with Timer(device) as t:
        with torch.no_grad():
            sup = {c: embed_images(model, supports[c], device)
                   for c in supports}
            qry = {c: embed_images(model, queries[c], device)
                   for c in queries}
    record("embed_time_s", t.time_s)
    return sup, qry


def _pair_accuracy_from_emb(emb_by_class, seed=0, pairs_per_class=5):
    rng = _r.Random(seed)
    classes = sorted(emb_by_class.keys())
    pos, neg = [], []
    for c in classes:
        q = emb_by_class[c]
        if len(q) < 2:
            continue
        ps = list(combinations(range(len(q)), 2))
        rng.shuffle(ps)
        for i, j in ps[:pairs_per_class]:
            pos.append((q[i], q[j]))
        others = [x for x in classes if x != c]
        for _ in range(pairs_per_class):
            if not others:
                break
            c2 = rng.choice(others)
            i = rng.randrange(len(q))
            j = rng.randrange(len(emb_by_class[c2]))
            neg.append((q[i], emb_by_class[c2][j]))
    if not pos or not neg:
        return float("nan")
    sp = torch.stack([F.cosine_similarity(a, b, dim=0) for a, b in pos])
    sn = torch.stack([F.cosine_similarity(a, b, dim=0) for a, b in neg])
    return (sp.unsqueeze(1) > sn.unsqueeze(0)).float().mean().item()


def _rdc_distance_matrix(features, support_labels, k=10, k2=8, lam=0.5):
    """Ranking Distance Calibration (Li et al., CVPR 2022), inference stage.

    The input rows are support samples followed by query samples. Support labels
    are used only to add known same-class support neighbours, as in the paper;
    query labels are never used.
    """
    x = F.normalize(features.float(), dim=-1)
    n = x.shape[0]
    if n < 2:
        return torch.zeros((n, n), device=x.device)
    k = min(max(1, int(k)), n - 1)
    k2 = min(max(1, int(k2)), n - 1)

    # The paper uses normalized Euclidean distances.
    original = torch.cdist(x, x, p=2)

    def calibrate(distances):
        count = distances.shape[0]
        k_local = min(k, count - 1)
        k2_local = min(k2, count - 1)
        # The paper's ranked list includes the sample itself (zero distance).
        order = distances.argsort(dim=1)
        ranked = [row for row in order]
        expanded = []
        # k in the paper counts the self-match in the ranked list.
        k_rank = min(k_local + 1, count)
        k2_rank = min(k2_local + 1, count)
        half = max(1, int(round(k_rank / 2)))
        for i in range(count):
            forward = ranked[i][:k_rank]
            reciprocal = set()
            forward_set = set(forward.tolist())
            for j in forward.tolist():
                reverse = set(ranked[j][:k_rank].tolist())
                if i in reverse:
                    reciprocal.add(j)
            result = set(reciprocal)
            # k-reciprocal expansion used by standard re-ranking.
            for j in tuple(reciprocal):
                half_neighbors = set(ranked[j][:half].tolist())
                overlap = result.intersection(half_neighbors)
                if len(overlap) >= (2.0 / 3.0) * len(half_neighbors):
                    result.update(half_neighbors)
            expanded.append(result if result else forward_set)

        if support_labels is not None:
            # Keep all support examples with the same known label together.
            for i, label in enumerate(support_labels):
                if label is not None:
                    expanded[i].update(
                        j for j, other in enumerate(support_labels)
                        if other == label and j != i
                    )

        # k-reciprocal encoding V, followed by query expansion.
        v = torch.zeros_like(distances)
        for i, neighbors in enumerate(expanded):
            if neighbors:
                idx = torch.tensor(sorted(neighbors), device=x.device)
                v[i, idx] = torch.exp(-distances[i, idx])
        v_expanded = torch.zeros_like(v)
        for i in range(count):
            top = ranked[i][:k2_rank]
            if top.numel() == 0:
                top = torch.tensor([i], device=x.device)
            v_expanded[i] = v[top].mean(dim=0)

        intersection = torch.minimum(v_expanded[:, None, :],
                                     v_expanded[None, :, :]).sum(dim=-1)
        union = torch.maximum(v_expanded[:, None, :],
                              v_expanded[None, :, :]).sum(dim=-1)
        jaccard = 1.0 - intersection / union.clamp_min(1e-12)
        return lam * distances + (1.0 - lam) * jaccard

    calibrated_original = calibrate(original)

    # RDC's task-adaptive nonlinear subspace: tanh-kernel PCA, then the same
    # ranking calibration. For small/degenerate tasks, fall back to original.
    dim = min(64, x.shape[1], n - 1)
    if dim > 0:
        kernel = torch.tanh(x.T @ x)
        try:
            u, _, _ = torch.linalg.svd(kernel, full_matrices=False)
            subspace = F.normalize(x @ u[:, :dim], dim=-1)
            calibrated_subspace = calibrate(torch.cdist(subspace, subspace, p=2))
            return 0.5 * (calibrated_original + calibrated_subspace)
        except RuntimeError:
            pass
    return calibrated_original


def rdc_pair_accuracy(model, supports, queries, device,
                      pairs_per_class=5, seed=0, k=10, k2=8,
                      lam=0.5, **kw):
    """Transductive RDC pair ranking over a few-shot support/query task."""
    model.eval()
    classes = sorted(supports)
    with Timer(device) as t_inf:
        sup, qry = _collect_embeddings(model, supports, queries, device)
        features, support_labels, query_indices = [], [], {}
        for c in classes:
            for embedding in sup[c]:
                features.append(embedding)
                support_labels.append(c)
        for c in classes:
            query_indices[c] = []
            for embedding in qry[c]:
                query_indices[c].append(len(features))
                features.append(embedding)
                support_labels.append(None)
        features = torch.stack(features)
        distances = _rdc_distance_matrix(features, support_labels,
                                         k=k, k2=k2, lam=lam)
        rng = _r.Random(seed)
        positives, negatives = [], []
        for c in classes:
            q_idx = query_indices[c]
            if len(q_idx) < 2:
                continue
            pairs = list(combinations(range(len(q_idx)), 2))
            rng.shuffle(pairs)
            positives.extend((q_idx[i], q_idx[j])
                             for i, j in pairs[:pairs_per_class])
            other_classes = [other for other in classes if other != c]
            for _ in range(pairs_per_class):
                if not other_classes:
                    break
                other = rng.choice(other_classes)
                negatives.append((q_idx[rng.randrange(len(q_idx))],
                                  rng.choice(query_indices[other])))
        if not positives or not negatives:
            acc = float("nan")
        else:
            pos_d = torch.stack([distances[i, j] for i, j in positives])
            neg_d = torch.stack([distances[i, j] for i, j in negatives])
            acc = (pos_d.unsqueeze(1) < neg_d.unsqueeze(0)).float().mean().item()
    record("infer_time_s", t_inf.time_s)
    return acc


def rdc_ft_head_pair_accuracy(model, supports, queries, device,
                              pairs_per_class=5, seed=0, epochs=20,
                              lr=1e-3, temperature=3.0, **kw):
    """RDC-FT-style adaptation, optimizing the embedding head only.

    This is transductive target-task fine-tuning: query images are used without
    labels to compute the task-level calibration target. Query labels are only
    used afterwards to form the project's pair-ranking metric. The convolution
    tower is frozen to keep the 50-way task within memory; this is therefore a
    resource-bounded RDC-FT variant, not an exact reproduction of full RDC-FT.
    """
    classes = sorted(supports)
    all_images = []
    support_labels = []
    for c in classes:
        for image in supports[c]:
            all_images.append(image)
            support_labels.append(c)
    for c in classes:
        all_images.extend(queries[c])
        support_labels.extend([None] * len(queries[c]))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.emb_head.parameters():
        parameter.requires_grad_(True)
    params = list(model.emb_head.parameters())
    if not params:
        raise ValueError("RDC-FT head adaptation requires an embedding head")
    optimizer = torch.optim.Adam(params, lr=lr)

    with Timer(device) as t_train:
        # Extract the frozen tower features in small batches. Only the compact
        # head activations remain in the task-wide graph used by the KL loss.
        base_features = []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(all_images), 32):
                batch = torch.stack(all_images[start:start + 32]).to(device)
                base_features.append(model.tower(batch))
        base_features = torch.cat(base_features, dim=0)
        for _ in range(epochs):
            embeddings = F.normalize(model.emb_head(base_features), dim=-1)
            with torch.no_grad():
                target_distances = _rdc_distance_matrix(
                    embeddings.detach(), support_labels)
                # Distances become probabilities over likely neighbours.
                target_probs = F.softmax(-target_distances / temperature,
                                         dim=-1)
            original_distances = torch.cdist(embeddings, embeddings, p=2)
            predicted_log_probs = F.log_softmax(
                -original_distances / temperature, dim=-1)
            loss = F.kl_div(predicted_log_probs, target_probs,
                            reduction="batchmean") * (temperature ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    record("train_time_s", t_train.time_s)

    model.eval()
    with Timer(device) as t_inf:
        _, qry = _collect_embeddings(model, supports, queries, device)
        acc = _pair_accuracy_from_emb(qry, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t_inf.time_s)
    return acc


# ---------- Frozen encoder baselines ----------

def protonet_pair_accuracy(model, supports, queries, device,
                            pairs_per_class=5, seed=0, **kw):
    model.eval()
    sup, qry = _collect_embeddings(model, supports, queries, device)
    with Timer(device) as t:
        classes = sorted(supports)
        prototypes = torch.stack([
            F.normalize(sup[c].mean(dim=0), dim=0) for c in classes
        ])
        # A query's ProtoNet representation is its posterior over support
        # prototypes. Pair similarity is cosine similarity between those
        # posterior vectors, so the support set affects the score.
        projected = {}
        for c in classes:
            q = F.normalize(qry[c], dim=-1)
            probs = (20.0 * (q @ prototypes.T)).softmax(dim=-1)
            projected[c] = F.normalize(probs, dim=-1)
        acc = _pair_accuracy_from_emb(projected, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t.time_s)
    record("trainable_params", 0)
    record("optimizer_updates", 0)
    return acc


def linear_probe_pair_accuracy(model, supports, queries, device,
                                 epochs=30, lr=1e-2,
                                 pairs_per_class=5, seed=0, **kw):
    model.eval()
    classes = sorted(supports.keys())
    K, D = len(classes), _embedding_dim(model)
    sup, qry = _collect_embeddings(model, supports, queries, device)
    E_sup = torch.cat([sup[c] for c in classes], dim=0)
    y_sup = torch.cat([torch.full((len(sup[c]),), ci, dtype=torch.long,
                                    device=device)
                        for ci, c in enumerate(classes)])
    W = nn.Linear(D, K, bias=False).to(device)
    opt = torch.optim.Adam(W.parameters(), lr=lr)
    record("trainable_params", sum(p.numel() for p in W.parameters()))
    optimizer_updates = 0
    with Timer(device) as t_train:
        for _ in range(epochs):
            loss = F.cross_entropy(W(E_sup), y_sup)
            opt.zero_grad(); loss.backward(); opt.step()
            optimizer_updates += 1
    record("train_time_s", t_train.time_s)
    record("optimizer_updates", optimizer_updates)
    with Timer(device) as t_inf:
        with torch.no_grad():
            proj = {c: F.normalize(W(qry[c]), dim=-1) for c in classes}
        acc = _pair_accuracy_from_emb(proj, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t_inf.time_s)
    return acc


def cosine_classifier_pair_accuracy(model, supports, queries, device,
                                      epochs=30, lr=1e-2, scale=10.0,
                                      pairs_per_class=5, seed=0, **kw):
    model.eval()
    classes = sorted(supports.keys())
    K, D = len(classes), _embedding_dim(model)
    sup, qry = _collect_embeddings(model, supports, queries, device)
    E_sup = torch.cat([sup[c] for c in classes], dim=0)
    y_sup = torch.cat([torch.full((len(sup[c]),), ci, dtype=torch.long,
                                    device=device)
                        for ci, c in enumerate(classes)])
    W = nn.Linear(D, K, bias=False).to(device)
    opt = torch.optim.Adam(W.parameters(), lr=lr)
    record("trainable_params", sum(p.numel() for p in W.parameters()))
    optimizer_updates = 0
    with Timer(device) as t_train:
        for _ in range(epochs):
            Wn = F.normalize(W.weight, dim=-1)
            En = F.normalize(E_sup, dim=-1)
            logits = scale * En @ Wn.T
            loss = F.cross_entropy(logits, y_sup)
            opt.zero_grad(); loss.backward(); opt.step()
            optimizer_updates += 1
    record("train_time_s", t_train.time_s)
    record("optimizer_updates", optimizer_updates)
    with Timer(device) as t_inf:
        with torch.no_grad():
            Wn = F.normalize(W.weight, dim=-1)
            proj = {c: F.normalize(F.normalize(qry[c], dim=-1) @ Wn.T, dim=-1)
                    for c in classes}
        acc = _pair_accuracy_from_emb(proj, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t_inf.time_s)
    return acc


def relationnet_pair_accuracy(model, supports, queries, device,
                                epochs=30, lr=1e-3, hidden=64,
                                pairs_per_class=5, seed=0, **kw):
    model.eval()
    classes = sorted(supports.keys())
    D = _embedding_dim(model)
    sup, qry = _collect_embeddings(model, supports, queries, device)

    rng = _r.Random(0)
    pos, neg = [], []
    for c in classes:
        for i, j in combinations(range(len(sup[c])), 2):
            pos.append((sup[c][i], sup[c][j]))
    n_pos = len(pos)
    for _ in range(n_pos):
        c1, c2 = rng.sample(classes, 2)
        i = rng.randrange(len(sup[c1])); j = rng.randrange(len(sup[c2]))
        neg.append((sup[c1][i], sup[c2][j]))

    def inp(a, b):
        return torch.cat([a, b, (a - b).abs()])

    X = torch.stack([inp(a, b) for a, b in pos + neg])
    y = torch.tensor([1.0] * len(pos) + [0.0] * len(neg), device=device)
    head = nn.Sequential(nn.Linear(3 * D, hidden), nn.ReLU(),
                          nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    record("trainable_params", sum(p.numel() for p in head.parameters()))
    optimizer_updates = 0
    with Timer(device) as t_train:
        for _ in range(epochs):
            logits = head(X).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            optimizer_updates += 1
    record("train_time_s", t_train.time_s)
    record("optimizer_updates", optimizer_updates)

    rng2 = _r.Random(seed)
    qpos, qneg = [], []
    for c in classes:
        q = qry[c]
        if len(q) < 2:
            continue
        ps = list(combinations(range(len(q)), 2))
        rng2.shuffle(ps)
        for i, j in ps[:pairs_per_class]:
            qpos.append((q[i], q[j]))
        others = [x for x in classes if x != c]
        for _ in range(pairs_per_class):
            if not others:
                break
            c2 = rng2.choice(others)
            i = rng2.randrange(len(q))
            j = rng2.randrange(len(qry[c2]))
            qneg.append((q[i], qry[c2][j]))
    if not qpos or not qneg:
        return float("nan")
    with Timer(device) as t_inf:
        with torch.no_grad():
            Xp = torch.stack([inp(a, b) for a, b in qpos])
            Xn = torch.stack([inp(a, b) for a, b in qneg])
            sp = head(Xp).squeeze(-1)
            sn = head(Xn).squeeze(-1)
        acc = (sp.unsqueeze(1) > sn.unsqueeze(0)).float().mean().item()
    record("infer_time_s", t_inf.time_s)
    return acc


# ---------- Encoder-modifying baselines ----------

def bn_adapt_pair_accuracy(model, supports, queries, device,
                             pairs_per_class=5, seed=0, **kw):
    all_sup = [img for imgs in supports.values() for img in imgs]
    with Timer(device) as t_train:
        model.train()
        with torch.no_grad():
            for i in range(0, len(all_sup), 16):
                b = torch.stack(all_sup[i:i+16]).to(device)
                _ = model.tower(b)
    record("train_time_s", t_train.time_s)
    model.eval()
    _, qry = _collect_embeddings(model, supports, queries, device)
    with Timer(device) as t_inf:
        acc = _pair_accuracy_from_emb(qry, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t_inf.time_s)
    return acc


def finetune_pair_accuracy(model, supports, queries, device,
                             epochs=5, lr=1e-5,
                             pairs_per_class=5, seed=0, **kw):
    for p in model.tower.parameters():
        p.requires_grad = False
    for p in model.tower.layer4.parameters():
        p.requires_grad = True
    for p in model.emb_head.parameters():
        p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)

    classes = sorted(supports.keys())
    rng = _r.Random(0)
    model.train()
    with Timer(device) as t_train:
        for _ in range(epochs):
            pos, neg = [], []
            for c in classes:
                for i, j in combinations(range(len(supports[c])), 2):
                    pos.append((supports[c][i], supports[c][j]))
            n_pos = len(pos)
            for _ in range(n_pos):
                c1, c2 = rng.sample(classes, 2)
                i = rng.randrange(len(supports[c1]))
                j = rng.randrange(len(supports[c2]))
                neg.append((supports[c1][i], supports[c2][j]))
            all_pairs = ([(a, b, 1.0) for a, b in pos]
                         + [(a, b, 0.0) for a, b in neg])
            rng.shuffle(all_pairs)
            for i in range(0, len(all_pairs), 32):
                batch = all_pairs[i:i+32]
                x1 = torch.stack([b[0] for b in batch]).to(device)
                x2 = torch.stack([b[1] for b in batch]).to(device)
                t = torch.tensor([b[2] for b in batch],
                                 dtype=torch.float32, device=device)
                sim = model(x1, x2) * 5.0
                loss = F.binary_cross_entropy_with_logits(sim, t)
                opt.zero_grad(); loss.backward(); opt.step()
    record("train_time_s", t_train.time_s)

    for p in model.parameters():
        p.requires_grad = True
    model.eval()
    _, qry = _collect_embeddings(model, supports, queries, device)
    with Timer(device) as t_inf:
        acc = _pair_accuracy_from_emb(qry, seed=seed,
                                       pairs_per_class=pairs_per_class)
    record("infer_time_s", t_inf.time_s)
    return acc


# RelationGCN impl lives in relationgcn_baseline.py
from .relationgcn_baseline import (relationgcn_pair_accuracy,
                                   relationgcn_full_pair_accuracy)


BASELINE_ARCHS = ["protonet", "linear", "cosclf", "relationnet",
                  "bnadapt", "finetune", "relationgcn",
                  "relationgcn-full", "rdc", "rdc-ft-head"]

DISPATCH = {
    "protonet": protonet_pair_accuracy,
    "linear": linear_probe_pair_accuracy,
    "cosclf": cosine_classifier_pair_accuracy,
    "relationnet": relationnet_pair_accuracy,
    "bnadapt": bn_adapt_pair_accuracy,
    "finetune": finetune_pair_accuracy,
    "relationgcn": relationgcn_pair_accuracy,
    "relationgcn-full": relationgcn_full_pair_accuracy,
    "rdc": rdc_pair_accuracy,
    "rdc-ft-head": rdc_ft_head_pair_accuracy,
}
