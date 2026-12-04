"""HyperComparisonNet: learned comparator via reference-conditioned kernels.

Architecture (as originally intended):
    Reference R  -> tower_a -> z_ref (B, 512), feats_ref (B, C, H, W)
                                │
                                └-> kernel_gen -> N kernels (B, N, out, in, k, k)
                                                    │
    Candidate C  -> tower_b -> feats_cand (B, C, H, W)
                                                    │
    ReferenceConditionedHead(feats_cand, kernels):
        N convs with reference-specific kernels -> N feature maps
        -> GAP -> concat -> MLP -> scalar
        -> optional cosine residual from a shared emb_head

    Similarity = sigmoid(head_out) or sigmoid(cos + alpha * head_out)

Two generator modes:
    conv : (B, C_ref, H_ref, W_ref) -> (B, N*out*in*k*k, 1, 1) -> reshape
    mlp  : z_ref (B, 512) -> FC -> (B, N*out*in*k*k) -> reshape

Residual initialization:
    combine_alpha = 0.1 -> small initial hyper-head contribution while allowing
                          gradients to reach the head from the first update
    head.out_scale = 1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import ResNetTower


class MultiKernelGenerator(nn.Module):
    """Produce N global conv kernels conditioned on reference features."""

    def __init__(self, context_dim, in_ch_ref, n_kernels, out_ch, in_ch,
                 kernel_size=3, mode="conv", hidden_dim=32):
        super().__init__()
        self.n_kernels = n_kernels
        self.out_ch = out_ch
        self.in_ch = in_ch
        self.kernel_size = kernel_size
        self.mode = mode

        total_out = n_kernels * out_ch * in_ch * kernel_size * kernel_size
        self.total_out = total_out

        if mode == "conv":
            # GAP BEFORE the final projection: prevents (B, total_out, H, W)
            # intermediate tensor which is 7.4 GB for B=32, l2 level.
            self.net = nn.Sequential(
                nn.Conv2d(in_ch_ref, 64, 3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, total_out),
            )
        elif mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(context_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, total_out),
            )
        else:
            raise ValueError("kernel_gen_mode must be 'conv' or 'mlp'")

    def forward(self, feats_ref, z_ref):
        """feats_ref: (B, C_ref, H, W); z_ref: (B, context_dim)."""
        if self.mode == "conv":
            out = self.net(feats_ref)                  # (B, total_out)
        else:
            out = self.net(z_ref)                      # (B, total_out)

        B = out.shape[0]
        return out.view(
            B, self.n_kernels, self.out_ch, self.in_ch,
            self.kernel_size, self.kernel_size,
        )


SPATIAL_HEAD_MODES = (
    "none", "stride2", "learned", "plain-block", "residual-block",
    "depthwise-residual", "dynamic-residual", "maxpool",
)


class SpatialRefinementBlock(nn.Module):
    """Refine the low-resolution responses with a ResNet-style residual path."""

    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = None
        if mode != "dynamic-residual":
            groups = channels if mode == "depthwise-residual" else 1
            self.conv2 = nn.Conv2d(
                channels, channels, 3, padding=1, groups=groups, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, features, weights=None):
        refined = F.gelu(self.norm1(self.conv1(features)))
        if self.conv2 is None:
            batch, channels, height, width = refined.shape
            refined = F.conv2d(
                refined.reshape(1, batch * channels, height, width),
                weights.reshape(batch * channels, 1, 3, 3),
                padding=1, groups=batch * channels,
            ).reshape_as(features)
        else:
            refined = self.conv2(refined)
        refined = self.norm2(refined)
        return refined if self.mode == "plain-block" else features + refined


class ReferenceConditionedHead(nn.Module):
    """N convs with reference-specific kernels -> scalar similarity."""

    def __init__(self, in_ch, out_ch_per_kernel, n_kernels, kernel_size=3,
                 hidden_dim=128, pooling="gap", downsample="none"):
        super().__init__()
        if pooling not in {"gap", "gap_top5"}:
            raise ValueError("pooling must be 'gap' or 'gap_top5'")
        if downsample not in SPATIAL_HEAD_MODES:
            raise ValueError(f"Unknown spatial downsampling mode: {downsample}")
        self.n_kernels = n_kernels
        self.in_ch = in_ch
        self.out_ch_per_kernel = out_ch_per_kernel
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.bns = nn.ModuleList([
            nn.BatchNorm2d(out_ch_per_kernel) for _ in range(n_kernels)
        ])
        feat_dim = n_kernels * out_ch_per_kernel
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.out_scale = nn.Parameter(torch.ones(1))
        use_refinement = downsample in {
            "plain-block", "residual-block", "depthwise-residual", "dynamic-residual"}
        self.stride = 2 if downsample == "stride2" or use_refinement else 1
        self.downsample = downsample
        self.refinement = None
        if use_refinement:
            with torch.random.fork_rng(devices=[]):
                self.refinement = SpatialRefinementBlock(out_ch_per_kernel, downsample)
        self.spatial_reducer = None
        if downsample == "learned":
            # Keep existing parameters and support-training RNG aligned with control.
            with torch.random.fork_rng(devices=[]):
                self.spatial_reducer = nn.Conv2d(
                    out_ch_per_kernel, out_ch_per_kernel, 3,
                    stride=2, padding=1, bias=False)

    def forward(self, feats_cand, kernels):
        """In dynamic mode the last input slot carries the depthwise kernels."""
        outs = []
        B, _, H, W = feats_cand.shape
        for i in range(self.n_kernels):
            # Per-example kernels via grouped convolution. There are no
            # unused fallback Conv2d weights in the adaptation parameter set.
            x = feats_cand.reshape(1, B * self.in_ch, H, W)
            weight = kernels[:, i, :, :self.in_ch].reshape(
                B * self.out_ch_per_kernel, self.in_ch,
                self.kernel_size, self.kernel_size,
            )
            h = F.conv2d(
                x, weight, stride=self.stride,
                padding=self.kernel_size // 2, groups=B,
            ).unflatten(1, (B, self.out_ch_per_kernel)).squeeze(0)
            h = F.gelu(self.bns[i](h))
            if self.spatial_reducer is not None:
                h = F.gelu(self.spatial_reducer(h))
            if self.refinement is not None:
                depthwise = kernels[:, i, :, self.in_ch] if self.downsample == "dynamic-residual" else None
                h = self.refinement(h, depthwise)
            if self.downsample == "maxpool":
                h = F.max_pool2d(h, kernel_size=3, stride=2, padding=1)
            gap = h.mean(dim=(2, 3))
            if self.pooling == "gap_top5":
                spatial = h.flatten(2)
                top5 = spatial.topk(min(5, spatial.shape[-1]), dim=-1).values.mean(-1)
                h = 0.5 * (gap + top5)
            else:
                h = gap
            outs.append(h)
        h = torch.cat(outs, dim=1)                         # (B, N*out)
        return self.out_scale * self.mlp(h).squeeze(-1)    # (B,)

    def score_grid(self, candidates, reference_kernels, bank_size):
        """Score every candidate against every reference in evaluation mode."""
        if self.training or self.downsample != "none":
            raise ValueError("Kernel-bank scoring requires eval mode and no spatial reducer")
        blocks = []
        for bank in reference_kernels.split(bank_size):
            pooled = []
            for index, norm in enumerate(self.bns):
                weights = bank[:, index].reshape(
                    -1, self.in_ch, self.kernel_size, self.kernel_size)
                features = F.conv2d(candidates, weights, stride=self.stride,
                                    padding=self.kernel_size // 2)
                features = features.unflatten(
                    1, (len(bank), self.out_ch_per_kernel)).flatten(0, 1)
                features = F.gelu(norm(features))
                gap = features.mean(dim=(2, 3))
                if self.pooling == "gap_top5":
                    spatial = features.flatten(2)
                    top5 = spatial.topk(min(5, spatial.shape[-1]), dim=-1).values.mean(-1)
                    gap = 0.5 * (gap + top5)
                pooled.append(gap)
            scores = self.out_scale * self.mlp(torch.cat(pooled, dim=1))
            blocks.append(scores.reshape(len(candidates), len(bank)))
        return torch.cat(blocks, dim=1)


class HyperComparisonNet(nn.Module):
    """Two-tower network with a reference-conditioned learned comparator.

    Args:
        n_kernels:              number of kernels generated per reference
        feature_level:          'l1'|'l2'|'l3'|'l4' (which feature map the
                                head operates on; lower = higher resolution)
        kernel_gen_mode:        'conv' or 'mlp'
        out_ch_per_kernel:      channels per generated kernel
        use_cosine_residual:    if True, output = cos + alpha * head_out
                                with a small configurable alpha initialization.
                                If False, output = head_out only.
        share_backbone:         share ResNet weights between towers
    """

    # in_channels for each ResNet18 feature level
    LEVEL_CH = ResNetTower.STAGE_CHANNELS

    def __init__(self, n_kernels=4, feature_level="l2", kernel_gen_mode="conv",
                 out_ch_per_kernel=16, use_cosine_residual=True,
                 share_backbone=True, pretrained=False, embedding_dim=128,
                 embedding_only_ckpt=None, symmetric=False,
                 combine_alpha_init=0.1, head_pooling="gap",
                 compact_channels=0, compact_residual=False,
                 aux_feature_level=None, spatial_context_channels=0,
                 generator_level="l4", head_downsample="none"):
        super().__init__()
        self.feature_level = feature_level
        if generator_level not in self.LEVEL_CH:
            raise ValueError(f"Unknown generator stage: {generator_level}")
        if generator_level != "l4" and kernel_gen_mode != "mlp":
            raise ValueError("An independent generator stage requires an MLP generator")
        self.generator_level = generator_level
        self.n_kernels = n_kernels
        self.use_cosine_residual = use_cosine_residual
        self.symmetric = symmetric
        self.compact_channels = int(compact_channels or 0)
        self.compact_residual = bool(compact_residual)
        self.aux_feature_level = aux_feature_level
        self.spatial_context_channels = int(spatial_context_channels or 0)
        if self.aux_feature_level == self.feature_level:
            raise ValueError("aux_feature_level must differ from feature_level")

        self.tower_a = ResNetTower(pretrained=pretrained)
        self.tower_b = self.tower_a if share_backbone else ResNetTower(
            pretrained=pretrained,
        )

        in_ch = self.LEVEL_CH[feature_level]
        self.spatial_context_projection = (
            nn.Conv2d(in_ch, self.spatial_context_channels, 1, bias=False)
            if self.spatial_context_channels else None)
        dynamic_in_ch = self.compact_channels or in_ch
        if self.compact_channels and self.compact_channels != n_kernels * out_ch_per_kernel:
            raise ValueError("compact_channels must equal n_kernels * out_ch_per_kernel")
        self.feature_projection = (
            nn.Conv2d(in_ch, dynamic_in_ch, kernel_size=1, bias=False)
            if self.compact_channels else nn.Identity())
        self.kernel_gen = MultiKernelGenerator(
            context_dim=(self.LEVEL_CH[generator_level] +
                         4 * self.spatial_context_channels),
            in_ch_ref=dynamic_in_ch,
            n_kernels=n_kernels,
            out_ch=out_ch_per_kernel,
            in_ch=dynamic_in_ch,
            kernel_size=3,
            mode=kernel_gen_mode,
        )
        if self.compact_channels:
            if head_downsample != "none":
                raise ValueError("Spatial downsampling requires the standard dynamic head")
            self.compact_score = nn.Sequential(
                nn.Linear(dynamic_in_ch, 128), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(128, 1))
            self.compact_gamma = (nn.Parameter(torch.full((1,), 0.1))
                                  if self.compact_residual else None)
            self.head = None
        else:
            self.head = ReferenceConditionedHead(
                in_ch=in_ch,
                out_ch_per_kernel=out_ch_per_kernel,
                n_kernels=n_kernels,
                kernel_size=3,
                pooling=head_pooling,
                downsample=head_downsample,
            )

        if self.aux_feature_level:
            if self.compact_channels:
                raise ValueError("Multiscale and compact modes are separate ablations")
            aux_in_ch = self.LEVEL_CH[self.aux_feature_level]
            self.aux_channels = 32
            self.aux_projection = nn.Conv2d(
                aux_in_ch, self.aux_channels, kernel_size=1, bias=False)
            self.aux_kernel_gen = MultiKernelGenerator(
                context_dim=ResNetTower.LAYER4_CH,
                in_ch_ref=self.aux_channels,
                n_kernels=n_kernels,
                out_ch=out_ch_per_kernel,
                in_ch=self.aux_channels,
                kernel_size=3,
                mode=kernel_gen_mode,
            )
            self.aux_head = ReferenceConditionedHead(
                in_ch=self.aux_channels,
                out_ch_per_kernel=out_ch_per_kernel,
                n_kernels=n_kernels,
                kernel_size=3,
                pooling=head_pooling,
            )
            self.aux_scale = nn.Parameter(torch.full((1,), 0.1))

        if use_cosine_residual:
            self.emb_head = nn.Linear(ResNetTower.LAYER4_CH, embedding_dim)
            self.combine_alpha = nn.Parameter(
                torch.full((1,), float(combine_alpha_init)))
        self.refinement_generator = None
        if head_downsample == "dynamic-residual":
            if kernel_gen_mode != "mlp":
                raise ValueError("Dynamic refinement requires an MLP generator")
            with torch.random.fork_rng(devices=[]):
                self.refinement_generator = nn.Linear(
                    self.LEVEL_CH[generator_level] + 4 * self.spatial_context_channels,
                    n_kernels * out_ch_per_kernel * 9)

    def get_pair_features(self, images, tower=None, cache=None):
        """Return final GAP for cosine and the features used by the dynamic head."""
        def extract(level):
            if cache is not None:
                return cache.get(images, level)
            return tower.forward_features(images, level=level)

        pooled, main = extract(self.feature_level)
        extra = {}
        if self.aux_feature_level:
            _, extra["aux"] = extract(self.aux_feature_level)
        if self.generator_level != "l4":
            context_map = main if self.generator_level == self.feature_level else extract(
                self.generator_level)[1]
            extra["context"] = context_map.mean(dim=(2, 3))
        return pooled, {"main": main, **extra} if extra else main

    def generate_main_kernels(self, features, pooled):
        main = features["main"] if isinstance(features, dict) else features
        context = features.get("context", pooled) if isinstance(features, dict) else pooled
        main = self.feature_projection(main)
        if self.spatial_context_channels:
            spatial = F.adaptive_avg_pool2d(
                self.spatial_context_projection(main), (2, 2)).flatten(1)
            context = torch.cat([context, spatial], dim=1)
        kernels = self.kernel_gen(main, context)
        if self.refinement_generator is not None:
            depthwise = self.refinement_generator(context).reshape(
                kernels.shape[0], kernels.shape[1], kernels.shape[2], 1, 3, 3)
            kernels = torch.cat((kernels, depthwise), dim=3)
        return kernels

    def forward(self, x_ref, x_cand):
        z_ref, feats_ref = self.get_pair_features(x_ref, tower=self.tower_a)
        z_cand, feats_cand = self.get_pair_features(x_cand, tower=self.tower_b)
        return self.score_features(z_ref, feats_ref, z_cand, feats_cand)

    def score_features(self, z_ref, feats_ref, z_cand, feats_cand):
        """Score pairs from frozen tower outputs."""
        if self.aux_feature_level:
            main_ref, aux_ref = feats_ref["main"], feats_ref["aux"]
            main_cand, aux_cand = feats_cand["main"], feats_cand["aux"]
        elif isinstance(feats_ref, dict):
            main_ref, main_cand = feats_ref["main"], feats_cand["main"]
        else:
            main_ref, main_cand = feats_ref, feats_cand
        main_ref = self.feature_projection(main_ref)
        main_cand = self.feature_projection(main_cand)

        def apply_dynamic(kernels, candidate):
            if not self.compact_channels:
                return self.head(candidate, kernels)
            batch, _, height, width = candidate.shape
            outputs = []
            for index in range(self.n_kernels):
                x = candidate.reshape(1, batch * self.compact_channels, height, width)
                weight = kernels[:, index].reshape(
                    batch * kernels.shape[2], self.compact_channels,
                    3, 3)
                outputs.append(F.conv2d(
                    x, weight, padding=1, groups=batch).reshape(
                        batch, kernels.shape[2], height, width))
            dynamic = F.gelu(torch.cat(outputs, dim=1))
            fused = (candidate + self.compact_gamma * dynamic
                     if self.compact_residual else dynamic)
            return self.compact_score(fused.mean(dim=(2, 3))).squeeze(-1)

        head_out = apply_dynamic(self.generate_main_kernels(feats_ref, z_ref), main_cand)
        if self.symmetric:
            head_out_bwd = apply_dynamic(self.generate_main_kernels(feats_cand, z_cand), main_ref)
            head_out = 0.5 * (head_out + head_out_bwd)

        if self.aux_feature_level:
            aux_ref = self.aux_projection(aux_ref)
            aux_cand = self.aux_projection(aux_cand)
            aux_out = self.aux_head(
                aux_cand, self.aux_kernel_gen(aux_ref, z_ref))
            if self.symmetric:
                aux_reverse = self.aux_head(
                    aux_ref, self.aux_kernel_gen(aux_cand, z_cand))
                aux_out = 0.5 * (aux_out + aux_reverse)
            head_out = head_out + self.aux_scale * aux_out

        if self.use_cosine_residual:
            e_ref = F.normalize(self.emb_head(z_ref), dim=-1)
            e_cand = F.normalize(self.emb_head(z_cand), dim=-1)
            cos = (e_ref * e_cand).sum(-1)
            return cos + self.combine_alpha * head_out
        return head_out

    def predict_prob(self, x1, x2):
        """Probability of similarity in [0, 1]. Matches training loss."""
        import torch as _t
        return _t.sigmoid(self(x1, x2) * 5.0)

    def adapt_params(self):
        """Parameters to train during few-shot adaptation."""
        params = list(self.kernel_gen.parameters())
        if self.refinement_generator is not None:
            params += list(self.refinement_generator.parameters())
        if self.spatial_context_projection is not None:
            params += list(self.spatial_context_projection.parameters())
        if self.compact_channels:
            params += list(self.feature_projection.parameters())
            params += list(self.compact_score.parameters())
            if self.compact_residual:
                params.append(self.compact_gamma)
        else:
            params += list(self.head.parameters())
        if self.aux_feature_level:
            params += list(self.aux_projection.parameters())
            params += list(self.aux_kernel_gen.parameters())
            params += list(self.aux_head.parameters())
            params.append(self.aux_scale)
        if self.use_cosine_residual:
            params.append(self.combine_alpha)
        return params

    def freeze_backbone(self):
        for p in self.tower_a.parameters():
            p.requires_grad = False
        if self.tower_b is not self.tower_a:
            for p in self.tower_b.parameters():
                p.requires_grad = False
        if self.use_cosine_residual:
            for p in self.emb_head.parameters():
                p.requires_grad = False
