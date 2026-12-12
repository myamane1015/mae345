"""
DeFM (https://de-fm.github.io/) as a frozen encoder for the slalom policy.

DeFM is a DEPTH foundation model -- it embeds depth images, not RGB. Our demos
only log RGB, so the pipeline is:

    RGB frame -> Depth Anything V2 Small (relative inverse depth)
              -> DeFM's own preprocess_depth_dav2 transform (the exponential
                 pseudo-metric mapping its MDE pretraining data used)
              -> frozen defm_vit_s14 -> CLS features

This is in-distribution by DeFM's own design: 25M of its 60M pretraining
images are MDE-derived, produced with exactly this DAV2 transform, and the
repo ships preprocess_depth_dav2 for it. The transform below is a faithful
batched/torch port of that function (verified against it numerically);
constants (10*exp(-5x), log1p caps at 100 m / 9 m, DEFM_MEAN/STD) are theirs.

Everything here is frozen; only the policy head is trained, so this slots in
as --frozen-encoder defm_vits14 in train_policy.py via policy.ENCODERS.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFM_MEAN = (0.248880, 0.495620, 0.492858)
DEFM_STD = (0.139357, 0.271314, 0.297177)


def dav2_to_defm_input(inv_depth: torch.Tensor) -> torch.Tensor:
    """Batched port of defm.utils.preprocess_depth_dav2 (minus the resize):
    DAV2 relative inverse depth [B,H,W] -> DeFM-normalized [B,3,H,W]."""
    b = inv_depth.shape[0]
    flat = inv_depth.reshape(b, -1)
    lo = flat.min(dim=1).values.view(b, 1, 1)
    hi = flat.max(dim=1).values.view(b, 1, 1)
    norm = (inv_depth - lo) / (hi - lo + 1e-8)
    depth = 10.0 * torch.exp(-5.0 * norm)              # pseudo-metric, meters

    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 100.0)
    log_depth = torch.log1p(depth)
    c1 = log_depth / torch.log1p(torch.tensor(100.0))
    c2 = (log_depth / torch.log1p(torch.tensor(9.0))).clamp(0.0, 1.0)
    lflat = log_depth.reshape(b, -1)
    lmin = lflat.min(dim=1).values.view(b, 1, 1)
    lmax = lflat.max(dim=1).values.view(b, 1, 1)
    c3 = torch.where(lmax > lmin, (log_depth - lmin) / (lmax - lmin + 1e-12),
                     torch.zeros_like(log_depth))
    x = torch.stack([c1, c2, c3], dim=1)               # [B, 3, H, W]
    mean = x.new_tensor(DEFM_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(DEFM_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class DeFMEncoder(nn.Module):
    """[B,3,H,W] ImageNet-normalized RGB -> [B, feat_dim] frozen DeFM features.
    Matches the interface feat_cache.encode_batch feeds every encoder, so the
    cache/training/flight plumbing is shared. H, W must be multiples of 14."""

    def __init__(self, defm_name: str = 'defm_vit_s14'):
        super().__init__()
        from transformers import AutoModelForDepthEstimation
        self.dav2 = AutoModelForDepthEstimation.from_pretrained(
            'depth-anything/Depth-Anything-V2-Small-hf')
        self.defm = torch.hub.load('leggedrobotics/defm:main', defm_name,
                                   pretrained=True, verbose=False)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is ImageNet-normalized RGB -- exactly what DAV2-HF expects.
        inv_depth = self.dav2(pixel_values=x).predicted_depth      # [B, h, w]
        if inv_depth.shape[-2:] != x.shape[-2:]:
            inv_depth = F.interpolate(inv_depth.unsqueeze(1), size=x.shape[-2:],
                                      mode='bilinear', align_corners=False).squeeze(1)
        return self.defm(dav2_to_defm_input(inv_depth))
