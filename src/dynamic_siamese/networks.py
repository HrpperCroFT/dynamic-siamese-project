"""Full network architecture.

Two side-block variants:
  SideBlock          - old: single kernel per sample (global)
  SpatialSideBlock   - new: per-position kernels (--spatial)

Both use dual zero-init (side_scale = 0, kernel_scale = 0) so at
initialization the model is numerically equal to SiameseBaseline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from .layers import ExternalKernelConv2d, SpatiallyVaryingConv2d
from .generator import KernelGenerator, SpatialKernelGenerator


class ResNetTower(nn.Module):
    """ResNet18 backbone with optional side-block between L3 and L4."""

    STAGE_CHANNELS = {"l1": 64, "l2": 128, "l3": 256, "l4": 512}
    LAYER3_CH = 256
    LAYER4_CH = 512

    def __init__(self, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        r = resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1 = r.layer1
        self.layer2 = r.layer2
        self.layer3 = r.layer3
        self.layer4 = r.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x, side_block=None, side_context=None,
                return_features=False):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        feats = self.layer3(x)
        if side_block is not None:
            feats = side_block(feats, side_context)
        x = self.layer4(feats)
        out = self.pool(x).flatten(1)
        if return_features:
            return out, feats
        return out

    def stages(self):
        return {"l1": self.layer1, "l2": self.layer2,
                "l3": self.layer3, "l4": self.layer4}

    def features_at(self, x, level):
        x = self.stem(x)
        for name, stage in self.stages().items():
            x = stage(x)
            if name == level:
                return x
        raise ValueError("Unknown ResNet stage: {}".format(level))

    def from_stage(self, x, level):
        stages = self.stages()
        names = list(stages)
        for name in names[names.index(level) + 1:]:
            x = stages[name](x)
        return self.pool(x).flatten(1)

    def forward_features(self, x, level="l3"):
        """Return the final pooled output and the selected stage map."""
        feats = self.features_at(x, level)
        return self.from_stage(feats, level), feats


class SideBlock(nn.Module):
    """Global-kernel side-branch (original design)."""

    def __init__(self, base_ch, side_ch, context_dim, generate_kernels=True,
                 gen_hidden_dim=32):
        super().__init__()
        self.generate_kernels = generate_kernels
        self.down = nn.Conv2d(base_ch, side_ch, 1, bias=False)
        self.bn_down = nn.BatchNorm2d(side_ch)
        self.conv = ExternalKernelConv2d(
            side_ch, side_ch, kernel_size=3, stride=1, padding=1,
            bias=False,
        )
        self.up = nn.Conv2d(side_ch, base_ch, 1, bias=False)
        self.bn_up = nn.BatchNorm2d(base_ch)

        self.side_scale = nn.Parameter(torch.zeros(1))
        self.base_kernel = nn.Parameter(torch.empty(side_ch, side_ch, 3, 3))
        nn.init.kaiming_uniform_(self.base_kernel, a=5 ** 0.5)

        if generate_kernels:
            self.kernel_gen = KernelGenerator(
                in_dim=context_dim,
                out_channels=side_ch,
                in_channels=side_ch,
                kernel_size=3,
                hidden_dim=gen_hidden_dim,
            )
            self.kernel_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x, context):
        if self.generate_kernels:
            delta = self.kernel_gen(context)
            kernel = self.base_kernel.unsqueeze(0) + self.kernel_scale * delta
        else:
            kernel = self.base_kernel
        h = F.gelu(self.bn_down(self.down(x)))
        h = self.conv(h, kernel)
        h = self.bn_up(self.up(h))
        return x + self.side_scale * h


class SpatialSideBlock(nn.Module):
    """Spatially-varying side-branch.

    Generates one depthwise kernel per spatial position, conditioned on
    the tower-A layer3 feature map. Same dual zero-init as SideBlock.
    """

    def __init__(self, base_ch, side_ch, context_ch, generate_kernels=True,
                 gen_hidden_dim=32, kernel_size=3):
        super().__init__()
        self.generate_kernels = generate_kernels
        self.side_ch = side_ch
        self.kernel_size = kernel_size

        self.down = nn.Conv2d(base_ch, side_ch, 1, bias=False)
        self.bn_down = nn.BatchNorm2d(side_ch)
        self.spatial_conv = SpatiallyVaryingConv2d(
            side_ch, kernel_size=kernel_size, padding=kernel_size // 2,
        )
        self.up = nn.Conv2d(side_ch, base_ch, 1, bias=False)
        self.bn_up = nn.BatchNorm2d(base_ch)

        self.side_scale = nn.Parameter(torch.zeros(1))

        # Learnable base kernel, broadcast across positions and batch.
        self.base_kernel_global = nn.Parameter(
            torch.empty(side_ch, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.base_kernel_global, a=5 ** 0.5)

        if generate_kernels:
            self.kernel_gen = SpatialKernelGenerator(
                context_ch=context_ch,
                side_ch=side_ch,
                kernel_size=kernel_size,
                hidden_dim=gen_hidden_dim,
            )
            self.kernel_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x, context):
        B, _, H, W = x.shape
        kk = self.kernel_size * self.kernel_size
        base = self.base_kernel_global.view(1, self.side_ch, kk, 1)

        if self.generate_kernels:
            delta = self.kernel_gen(context)  # (B, C, kk, H*W)
            kernel = base + self.kernel_scale * delta
        else:
            kernel = base.expand(B, -1, -1, H * W)

        h = F.gelu(self.bn_down(self.down(x)))
        h = self.spatial_conv(h, kernel)
        h = self.bn_up(self.up(h))
        return x + self.side_scale * h


class DynamicSiameseNet(nn.Module):
    def __init__(self, embedding_dim=128, generate_kernels=True,
                 pretrained=False, share_backbone=False, side_channels=64,
                 spatial=False):
        super().__init__()
        self.spatial = spatial
        self.tower_a = ResNetTower(pretrained=pretrained)
        if share_backbone:
            self.tower_b = self.tower_a
        else:
            self.tower_b = ResNetTower(pretrained=pretrained)

        if spatial:
            self.side_block = SpatialSideBlock(
                base_ch=ResNetTower.LAYER3_CH,
                side_ch=side_channels,
                context_ch=ResNetTower.LAYER3_CH,
                generate_kernels=generate_kernels,
            )
        else:
            self.side_block = SideBlock(
                base_ch=ResNetTower.LAYER3_CH,
                side_ch=side_channels,
                context_dim=ResNetTower.LAYER4_CH,
                generate_kernels=generate_kernels,
            )

        self.emb_head_a = nn.Linear(ResNetTower.LAYER4_CH, embedding_dim)
        if share_backbone:
            self.emb_head_b = self.emb_head_a
        else:
            self.emb_head_b = nn.Linear(ResNetTower.LAYER4_CH, embedding_dim)

    def forward(self, x1, x2):
        if self.spatial:
            z_a, feats_a = self.tower_a(x1, return_features=True)
            z_b = self.tower_b(
                x2, side_block=self.side_block, side_context=feats_a,
            )
        else:
            z_a = self.tower_a(x1)
            z_b = self.tower_b(
                x2, side_block=self.side_block, side_context=z_a,
            )
        e_a = F.normalize(self.emb_head_a(z_a), dim=-1)
        e_b = F.normalize(self.emb_head_b(z_b), dim=-1)
        return (e_a * e_b).sum(dim=-1)

    def predict_prob(self, x1, x2):
        """Probability of similarity in [0, 1]. Matches training loss."""
        return torch.sigmoid(self(x1, x2) * 5.0)


class SiameseBaseline(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=False):
        super().__init__()
        self.tower = ResNetTower(pretrained=pretrained)
        self.emb_head = nn.Linear(ResNetTower.LAYER4_CH, embedding_dim)

    def _encode(self, x):
        z = self.tower(x)
        return F.normalize(self.emb_head(z), dim=-1)

    def forward(self, x1, x2):
        e1 = self._encode(x1)
        e2 = self._encode(x2)
        return (e1 * e2).sum(dim=-1)

    def predict_prob(self, x1, x2):
        """Probability of similarity in [0, 1]. Matches training loss."""
        return torch.sigmoid(self(x1, x2) * 5.0)


class FrozenEpisodeFeatures:
    """Cache features by image identity and stage for one frozen encoder.

    Keep the original tensor references for the lifetime of the episode.
    Only tensors derived from the frozen tower belong in this cache.
    """
    def __init__(self, tower, device, images, levels=()):
        self.tower = tower
        self.device = device
        self.images = tuple(images)
        self.indices = {id(image): i for i, image in enumerate(self.images)}
        self.features = {}
        self.pooled = None
        self.levels = set(levels)
        if self.levels.difference(tower.STAGE_CHANNELS):
            raise ValueError("Unknown stage in episode feature cache")

    @torch.no_grad()
    def get(self, images, level=None):
        if self.tower.training:
            raise RuntimeError("Episode feature caching requires a tower in eval mode")
        if level is not None and level not in self.tower.STAGE_CHANNELS:
            raise ValueError("Unknown ResNet stage: {}".format(level))
        indices = [self.indices[id(image)] for image in images]
        if self.pooled is None or (level is not None and level not in self.features):
            missing = self.levels.difference(self.features)
            if level is not None and level not in self.features:
                missing.add(level)
            stage_batches = {name: [] for name in missing}
            pooled_batches = []
            stages = self.tower.stages()
            for start in range(0, len(self.images), 32):
                batch = torch.stack(self.images[start:start + 32]).to(self.device)
                features = self.tower.stem(batch)
                for name, stage in stages.items():
                    features = stage(features)
                    if name in missing:
                        stage_batches[name].append(features)
                if self.pooled is None:
                    pooled_batches.append(self.tower.pool(features).flatten(1))
            if self.pooled is None:
                self.pooled = torch.cat(pooled_batches)
            self.features.update({name: torch.cat(batches)
                                  for name, batches in stage_batches.items()})
        key = torch.as_tensor(indices, device=self.pooled.device, dtype=torch.long)
        pooled = self.pooled.index_select(0, key)
        if level is None:
            return pooled
        return pooled, self.features[level].index_select(0, key)
