
"""Support-guided spatial feature enhancement (frozen-backbone).

For each pair, the reference feature map generates per-position depthwise
kernels that enhance the candidate feature map. Pair scoring and support
adaptation are symmetric. This is a task-adapted RelationGCN-style baseline,
not a reproduction of the original RelationGCN training protocol.
"""
import itertools
import random as _r

import torch
import torch.nn as nn
import torch.nn.functional as F
from .profiler import PhaseTimer, Timer, record


class SupportGuidedEnhancer(nn.Module):
    """Generate per-position depthwise kernels from a reference feature map."""

    def __init__(self, in_channels=256, hidden=64, kernel_size=3,
                 n_kernels=4):
        super().__init__()
        self.C = in_channels
        self.k = kernel_size
        self.n_kernels = n_kernels
        kk = kernel_size * kernel_size

        # channel attention on reference
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels // 8, 8), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // 8, 8), in_channels, 1),
            nn.Sigmoid(),
        )
        # Preserve spatial positions in the generated kernels. A global
        # pooled generator of full CxC kernels would require >150M weights.
        self.kernel_gen = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, n_kernels * in_channels * kk, 1),
        )
        # mixture weights (softmax)
        self.mix = nn.Parameter(torch.zeros(n_kernels))
        # output gate: zero-init → identity at start
        self.out_scale = nn.Parameter(torch.zeros(1))

    def forward(self, ref_feat, tgt_feat):
        # ref_feat, tgt_feat: (B, C, H, W)
        B, C, H, W = tgt_feat.shape
        if ref_feat.shape != tgt_feat.shape:
            raise ValueError("reference and target feature maps must match")
        r = ref_feat * self.attn(ref_feat)
        kernels = self.kernel_gen(r).view(
            B, self.n_kernels, C, self.k * self.k, H * W,
        )
        patches = F.unfold(tgt_feat, kernel_size=self.k,
                           padding=self.k // 2)
        patches = patches.view(B, C, self.k * self.k, H * W)

        w = torch.softmax(self.mix, dim=0)
        responses = (patches.unsqueeze(1) * kernels).sum(dim=3)
        out = torch.einsum("n,bncl->bcl", w, responses)
        return tgt_feat + self.out_scale * out.view(B, C, H, W)


def _stage_maps(tower, images, device, level, cache):
    if cache is not None:
        return cache.get(images, level)[1]
    return torch.cat([
        tower.features_at(torch.stack(images[i:i + 32]).to(device), level)
        for i in range(0, len(images), 32)
    ])


def _embed_from_stage(tower, features, emb_head, level):
    return F.normalize(emb_head(tower.from_stage(features, level)), dim=-1)


class FullChannelSupportGuidedEnhancer(nn.Module):
    """Reference-conditioned dense CxC kernels from the older design."""

    def __init__(self, in_channels=256, hidden=64, kernel_size=3,
                 n_kernels=4):
        super().__init__()
        self.C = in_channels
        self.k = kernel_size
        self.n_kernels = n_kernels
        reduced = max(in_channels // 8, 8)
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, reduced, 1), nn.ReLU(inplace=True),
            nn.Conv2d(reduced, in_channels, 1), nn.Sigmoid(),
        )
        kernel_values = n_kernels * in_channels**2 * kernel_size**2
        self.kernel_gen = nn.Sequential(
            nn.Linear(in_channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, kernel_values),
        )
        self.mix = nn.Parameter(torch.zeros(n_kernels))
        self.out_scale = nn.Parameter(torch.zeros(1))

    def reference_kernel(self, ref_feat):
        ref = ref_feat * self.attn(ref_feat)
        pooled = F.adaptive_avg_pool2d(ref, 1).flatten(1)
        kernels = self.kernel_gen(pooled).view(
            len(ref), self.n_kernels, self.C, self.C, self.k, self.k)
        mix = torch.softmax(self.mix, dim=0)
        # The same linear combination can be applied before the convolution.
        return torch.einsum("n,bnoihw->boihw", mix, kernels)

    def apply_kernel(self, tgt_feat, kernel):
        batch, channels, height, width = tgt_feat.shape
        response = F.conv2d(
            tgt_feat.reshape(1, batch * channels, height, width),
            kernel.reshape(batch * channels, channels, self.k, self.k),
            padding=self.k // 2, groups=batch)
        return tgt_feat + self.out_scale * response.reshape_as(tgt_feat)

    def forward(self, ref_feat, tgt_feat):
        return self.apply_kernel(tgt_feat, self.reference_kernel(ref_feat))


def _dense_eval_kernels(enhancer, features):
    # An l4 dense kernel is larger than an l3 kernel. Bound persistent
    # storage so high-shot episodes can still use the uncached scorer.
    bytes_per_image = enhancer.C ** 2 * enhancer.k ** 2 * features[0].element_size()
    if sum(len(group) for group in features) * bytes_per_image > 256 * 1024**2:
        return None
    return [torch.cat([enhancer.reference_kernel(batch) for batch in group.split(8)])
            for group in features]


def relationgcn_full_pair_accuracy(model, supports, queries, device,
                                   ft_epochs=15, lr=1e-3, hidden=64,
                                   n_kernels=4, kernel_size=3,
                                   pairs_per_class=5, seed=0,
                                   feature_level="l3", feature_cache=None, **kw):
    """Evaluate the older dense-channel RelationGCN-style adaptation."""
    model.eval()
    tower, head = model.tower, model.emb_head
    classes = sorted(supports.keys())
    enh = FullChannelSupportGuidedEnhancer(
        in_channels=tower.STAGE_CHANNELS[feature_level], hidden=hidden, kernel_size=kernel_size,
        n_kernels=n_kernels,
    ).to(device)
    opt = torch.optim.Adam(enh.parameters(), lr=lr)
    record("trainable_params", sum(p.numel() for p in enh.parameters()))
    optimizer_updates = 0
    for p in model.parameters():
        p.requires_grad = False

    rng = _r.Random(0)
    pair_indices = []
    for c in classes:
        pair_indices.extend((c, i, c, j, 1.0)
                            for i, j in itertools.combinations(
                                range(len(supports[c])), 2))
    for _ in range(max(len(pair_indices), 200)):
        c1, c2 = rng.sample(classes, 2)
        i, j = rng.randrange(len(supports[c1])), rng.randrange(len(supports[c2]))
        pair_indices.append((c1, i, c2, j, 0.0))

    with Timer(device) as train_timer:
        with torch.no_grad():
            features = {c: _stage_maps(tower, supports[c], device, feature_level, feature_cache)
                        for c in classes}
        pairs = [(features[c1][i], features[c2][j], y)
                 for c1, i, c2, j, y in pair_indices]

        def symmetric_score(fa, fb):
            ea = _embed_from_stage(tower, enh(fb, fa), head, feature_level)
            eb = _embed_from_stage(tower, enh(fa, fb), head, feature_level)
            return (ea * eb).sum(-1)

        for _ in range(ft_epochs):
            rng.shuffle(pairs)
            for start in range(0, len(pairs), 16):
                batch = pairs[start:start + 16]
                f1 = torch.stack([p[0] for p in batch])
                f2 = torch.stack([p[1] for p in batch])
                target = torch.tensor([p[2] for p in batch],
                                      dtype=torch.float32, device=device)
                logits = symmetric_score(f1, f2) * 5.0
                loss = F.binary_cross_entropy_with_logits(logits, target)
                opt.zero_grad(); loss.backward(); opt.step()
                optimizer_updates += 1
    record("train_time_s", train_timer.time_s)
    record("optimizer_updates", optimizer_updates)

    enh.eval()
    with Timer(device) as infer_timer, torch.no_grad():
        query_features = {c: _stage_maps(tower, queries[c], device, feature_level, feature_cache)
                          for c in classes}
        query_kernels = _dense_eval_kernels(enh, list(query_features.values()))
        kernels_by_feature = {}
        if query_kernels is not None:
            # Hold the row views that are also used by the pair sampler.
            query_features = {c: tuple(query_features[c].unbind()) for c in classes}
            kernels_by_feature = {
                id(row): kernel for c, group in zip(classes, query_kernels)
                for row, kernel in zip(query_features[c], group)}
        rng_eval = _r.Random(seed)
        positives, negatives = [], []
        for c in classes:
            q = query_features[c]
            if len(q) < 2:
                continue
            pairs = list(itertools.combinations(range(len(q)), 2))
            rng_eval.shuffle(pairs)
            positives.extend((q[i], q[j]) for i, j in pairs[:pairs_per_class])
            others = [other for other in classes if other != c]
            for _ in range(pairs_per_class):
                c2 = rng_eval.choice(others)
                negatives.append((q[rng_eval.randrange(len(q))],
                                  query_features[c2][rng_eval.randrange(
                                      len(query_features[c2]))]))

        def score_pairs(pairs):
            scores = []
            for start in range(0, len(pairs), 16):
                batch = pairs[start:start + 16]
                f1 = torch.stack([p[0] for p in batch])
                f2 = torch.stack([p[1] for p in batch])
                if query_kernels is None:
                    a, b = enh(f2, f1), enh(f1, f2)
                else:
                    a = enh.apply_kernel(f1, torch.stack([kernels_by_feature[id(p[1])] for p in batch]))
                    b = enh.apply_kernel(f2, torch.stack([kernels_by_feature[id(p[0])] for p in batch]))
                ea = _embed_from_stage(tower, a, head, feature_level)
                eb = _embed_from_stage(tower, b, head, feature_level)
                scores.append((ea * eb).sum(-1))
            return torch.cat(scores)

        if not positives or not negatives:
            return float("nan")
        sp, sn = score_pairs(positives), score_pairs(negatives)
    record("infer_time_s", infer_timer.time_s)
    return (sp.unsqueeze(1) > sn.unsqueeze(0)).float().mean().item()


def relationgcn_pair_accuracy(model, supports, queries, device,
                                ft_epochs=15, lr=1e-3, hidden=64,
                                n_kernels=4, kernel_size=3,
                                pairs_per_class=5, seed=0,
                                feature_level="l3", feature_cache=None, **kw):
    """Train SupportGuidedEnhancer on support, eval on query (symmetric)."""
    model.eval()
    tower = model.tower
    head = model.emb_head
    classes = sorted(supports.keys())

    enh = SupportGuidedEnhancer(
        in_channels=tower.STAGE_CHANNELS[feature_level], hidden=hidden, kernel_size=kernel_size,
        n_kernels=n_kernels,
    ).to(device)
    opt = torch.optim.Adam(enh.parameters(), lr=lr)
    record("trainable_params", sum(p.numel() for p in enh.parameters()))
    optimizer_updates = 0

    # freeze backbone (just in case)
    for p in model.parameters():
        p.requires_grad = False

    # ---- cache frozen layer3 features and build support pairs ----
    rng = _r.Random(0)
    support_pairs_idx = []
    for c in classes:
        support_pairs_idx.extend(
            (c, i, c, j, 1.0)
            for i, j in itertools.combinations(range(len(supports[c])), 2)
        )
    for _ in range(max(len(support_pairs_idx), 200)):
        c1, c2 = rng.sample(classes, 2)
        i = rng.randrange(len(supports[c1]))
        j = rng.randrange(len(supports[c2]))
        support_pairs_idx.append((c1, i, c2, j, 0.0))

    # ---- training: symmetric enhancement ----
    def embed_feature_pair_sym(fa, fb):
        """Score symmetric pairs from cached stage maps."""
        ea = _embed_from_stage(tower, enh(fb, fa), head, feature_level)
        eb = _embed_from_stage(tower, enh(fa, fb), head, feature_level)
        return (ea * eb).sum(-1)

    with Timer(device) as train_timer:
        with torch.no_grad():
            support_features = {
                c: _stage_maps(tower, supports[c], device, feature_level, feature_cache)
                for c in classes}

        train_pairs = [
            (support_features[c1][i], support_features[c2][j], label)
            for c1, i, c2, j, label in support_pairs_idx
        ]
        for epoch in range(1, ft_epochs + 1):
            rng.shuffle(train_pairs)
            for i in range(0, len(train_pairs), 16):
                b = train_pairs[i:i + 16]
                f1 = torch.stack([p[0] for p in b])
                f2 = torch.stack([p[1] for p in b])
                t = torch.tensor([p[2] for p in b], dtype=torch.float32,
                                 device=device)
                sim = embed_feature_pair_sym(f1, f2) * 5.0
                loss = F.binary_cross_entropy_with_logits(sim, t)
                opt.zero_grad(); loss.backward(); opt.step()
                optimizer_updates += 1
    record("train_time_s", train_timer.time_s)
    record("optimizer_updates", optimizer_updates)

    # ---- eval: symmetric on query ----
    enh.eval()
    with Timer(device) as infer_timer, torch.no_grad():
        query_features = {c: _stage_maps(tower, queries[c], device, feature_level, feature_cache)
                          for c in classes}

        rng2 = _r.Random(seed)
        qpos, qneg = [], []
        for c in classes:
            q = query_features[c]
            if len(q) < 2:
                continue
            ps = list(itertools.combinations(range(len(q)), 2))
            rng2.shuffle(ps)
            for i, j in ps[:pairs_per_class]:
                qpos.append((q[i], q[j]))
            others = [x for x in classes if x != c]
            for _ in range(pairs_per_class):
                c2 = rng2.choice(others)
                i = rng2.randrange(len(q))
                j = rng2.randrange(len(query_features[c2]))
                qneg.append((q[i], query_features[c2][j]))

        def batch_sim(pairs):
            out = []
            for i in range(0, len(pairs), 16):
                b = pairs[i:i + 16]
                f1 = torch.stack([p[0] for p in b])
                f2 = torch.stack([p[1] for p in b])
                out.append(embed_feature_pair_sym(f1, f2))
            return torch.cat(out)

        sp = batch_sim(qpos)
        sn = batch_sim(qneg)
    record("infer_time_s", infer_timer.time_s)
    return (sp.unsqueeze(1) > sn.unsqueeze(0)).float().mean().item()


def relationgcn_classification_logits(model, supports, queries, device,
                                     dense=False, ft_epochs=5, lr=1e-3,
                                     hidden=64, n_kernels=4, kernel_size=3,
                                     max_pairs_per_class=25, seed=0,
                                     feature_level="l3", feature_cache=None):
    """Few-shot classification using the task-adapted RelationGCN scorer.

    The support labels train the same symmetric support-guided enhancer as the
    pair-ranking implementation. Query class logits are the mean symmetric
    pair scores against each class's support images; query labels are returned
    only for metric computation by the caller.
    """
    model.eval()
    tower, head = model.tower, model.emb_head
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    classes = sorted(supports)
    enhancer_cls = (FullChannelSupportGuidedEnhancer if dense
                    else SupportGuidedEnhancer)
    enhancer = enhancer_cls(
        in_channels=tower.STAGE_CHANNELS[feature_level], hidden=hidden, kernel_size=kernel_size,
        n_kernels=n_kernels,
    ).to(device)
    optimizer = torch.optim.Adam(enhancer.parameters(), lr=lr)

    with torch.no_grad():
        support_features = {
            c: _stage_maps(tower, supports[c], device, feature_level, feature_cache)
            for c in classes}

    def symmetric_score(first, second, first_kernel=None, second_kernel=None):
        if first_kernel is None:
            a, b = enhancer(second, first), enhancer(first, second)
        else:
            a = enhancer.apply_kernel(first, second_kernel)
            b = enhancer.apply_kernel(second, first_kernel)
        first_embedding = _embed_from_stage(tower, a, head, feature_level)
        second_embedding = _embed_from_stage(tower, b, head, feature_level)
        return (first_embedding * second_embedding).sum(-1)

    rng = _r.Random(seed)
    updates = 0
    with PhaseTimer(device) as train_timer:
        positive = []
        for cls in classes:
            pairs = list(itertools.combinations(range(len(support_features[cls])), 2))
            rng.shuffle(pairs)
            if max_pairs_per_class > 0:
                pairs = pairs[:max_pairs_per_class]
            positive.extend((cls, i, cls, j, 1.0) for i, j in pairs)
        negative = []
        negative_count = max(len(positive), 200) if len(classes) > 1 else 0
        for _ in range(negative_count):
            first, second = rng.sample(classes, 2)
            negative.append((first, rng.randrange(len(support_features[first])),
                             second, rng.randrange(len(support_features[second])),
                             0.0))
        pair_indices = positive + negative
        if positive:
            for _ in range(ft_epochs):
                rng.shuffle(pair_indices)
                for start in range(0, len(pair_indices), 16):
                    batch = pair_indices[start:start + 16]
                    first = torch.stack([support_features[a][i]
                                         for a, i, _, _, _ in batch])
                    second = torch.stack([support_features[b][j]
                                          for _, _, b, j, _ in batch])
                    labels = torch.tensor([label for *_, label in batch],
                                          dtype=torch.float32, device=device)
                    logits = symmetric_score(first, second) * 5.0
                    loss = F.binary_cross_entropy_with_logits(logits, labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    updates += 1

    enhancer.eval()
    logits_by_class = []
    query_labels = []
    with PhaseTimer(device) as infer_timer, torch.no_grad():
        query_maps = [_stage_maps(tower, queries[c], device, feature_level, feature_cache)
                      for c in classes]
        kernels = (_dense_eval_kernels(
            enhancer, [support_features[c] for c in classes] + query_maps)
            if dense else None)
        for local_class, cls in enumerate(classes):
            query_images = queries[cls]
            query_features = query_maps[local_class]
            class_scores = []
            for support_idx, support_cls in enumerate(classes):
                refs = support_features[support_cls]
                per_query = []
                local_kernels = kernels
                if dense and local_kernels is None:
                    # High-shot episodes can cache one query/support class
                    # block even when the full episode exceeds the budget.
                    local_kernels = _dense_eval_kernels(enhancer, [refs, query_features])
                    if local_kernels is not None:
                        support_kernel, query_kernel = local_kernels
                elif local_kernels is not None:
                    support_kernel = kernels[support_idx]
                    query_kernel = kernels[len(classes) + local_class]

                # Bound per-call memory independently of the shot count.
                # Flat indices keep the same query-major ordering.
                pair_batch_size = 16 if dense else 40
                for start in range(0, len(query_features) * len(refs), pair_batch_size):
                    stop = min(start + pair_batch_size, len(query_features) * len(refs))
                    flat = torch.arange(start, stop, device=device)
                    q_index, s_index = flat // len(refs), flat % len(refs)
                    first, second = query_features[q_index], refs[s_index]
                    if local_kernels is None:
                        scores = symmetric_score(first, second)
                    else:
                        scores = symmetric_score(
                            first, second, query_kernel[q_index], support_kernel[s_index])
                    per_query.append(scores)
                class_scores.append(torch.cat(per_query).view(-1, len(refs)).mean(1))
            logits_by_class.append(torch.stack(class_scores, dim=1))
            query_labels.extend([local_class] * len(query_images))

    record("train_time_s", train_timer.time_s)
    record("infer_time_s", infer_timer.time_s)
    record("trainable_params", sum(p.numel() for p in enhancer.parameters()))
    record("optimizer_updates", updates)
    return torch.cat(logits_by_class).cpu(), torch.tensor(query_labels)
