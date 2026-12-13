"""
Visuomotor policy for the Crazyflie pole slalom, and the pieces flight needs.

Architecture (see train_policy.py for the training loop):

    image [3,144,256] -> ImageNet-pretrained ResNet18 trunk -> pooled features
                      -> MLP head -> logits [chunk, num_actions]

Three deliberate choices, all of which matter more than the backbone:

  * Classification over the dataset's discrete action set, not regression on
    [vx,vy,vz,yaw_rate]. At a pole, going left and going right are both
    correct demonstrations; a regressor trained on both averages them and
    flies into the pole. A softmax represents that bimodal distribution
    exactly. (It also avoids spending 2 of 4 outputs on vz/yaw_rate, which
    are identically zero in every recorded action.)

  * Action chunking (ACT, Zhao et al. 2023): the head predicts the next
    `chunk` actions, not just the current one. Predicting a short future
    forces features that encode where the poles are going rather than the
    current frame's nearest edge, and it is a richer training signal per
    image. At flight time the overlapping predictions are averaged
    (TemporalEnsembler), which smooths the command stream -- a single-step
    classifier flipping between forward-left and forward-right on adjacent
    frames makes the drone wobble down the middle into the pole.

  * Vision only, by default. The logged state contains x, y and yaw, which
    are specific to the pole layout the demos were flown on; conditioning on
    them lets the policy memorize "at x=2.1 m, go left" instead of looking at
    the obstacle. `state_dim > 0` with il_data's 'vel' subset feeds body
    velocities only (no position, no yaw). Previous actions are deliberately
    not an input either: that invites the copycat/causal-confusion failure
    where the policy just repeats its last command.

Optional frame history (`history` > 1): the head sees the current frame plus
`history - 1` earlier ones, each run through the same trunk and concatenated.
The camera only looks forward, so a pole the drone has just passed is gone from
the current frame while it is still right beside the drone (flight 6 slid
sideways into one for 12 s); earlier frames are the only place it still shows.
The earlier frames are picked by time (`history_indices`), not by step count,
because demos were logged at ~18 Hz and the flight loop runs at ~15 Hz.
History carries the same copycat risk as a previous-action input - the motion
between frames gives the last command away - so train_policy.py blanks the
history at random and reports how much the result leans on it.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# name -> (constructor, ImageNet weights enum, trunk output channels)
BACKBONES = {
    'resnet18': (torchvision.models.resnet18, 'ResNet18_Weights', 512),
    'resnet34': (torchvision.models.resnet34, 'ResNet34_Weights', 512),
    'resnet50': (torchvision.models.resnet50, 'ResNet50_Weights', 2048),
}
# Fine-tunable ViTs: name -> (CLS embedding size, input (H, W), multiples of 14)
VIT_BACKBONES = {
    'dinov2_vits14': (384, (140, 252)),
}


class SpatialSoftmax(nn.Module):
    """
    Expected 2D position of `num_kp` learned keypoints over the feature map
    (Levine et al. 2016). Average pooling throws away *where* in the frame a
    feature fired, which is exactly the information needed to steer around a
    pole; this keeps it as explicit (x, y) coordinates in [-1, 1].
    """

    def __init__(self, in_channels: int, num_kp: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.num_kp = num_kp
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def out_dim(self) -> int:
        return 2 * self.num_kp

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b, _, h, w = f.shape
        logits = self.proj(f) / self.log_temperature.exp().clamp(min=1e-3)
        attn = logits.flatten(2).softmax(dim=-1).view(b, self.num_kp, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=f.device, dtype=f.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=f.device, dtype=f.dtype)
        exp_x = (attn.sum(dim=2) * xs).sum(dim=-1)   # [B, K]
        exp_y = (attn.sum(dim=3) * ys).sum(dim=-1)   # [B, K]
        return torch.cat([exp_x, exp_y], dim=1)


class ChunkedVisuomotorPolicy(nn.Module):
    """Image (+ optional state) -> logits over the action set, for `chunk` steps."""

    def __init__(
        self,
        num_actions: int,
        chunk: int = 5,
        backbone: str = 'resnet18',
        pretrained: bool = True,
        pool: str = 'avg',
        num_kp: int = 32,
        state_dim: int = 0,
        hidden: int = 512,
        dropout: float = 0.1,
        history: int = 1,
    ):
        super().__init__()
        if backbone not in BACKBONES and backbone not in VIT_BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}, pick from "
                             f"{sorted(BACKBONES) + sorted(VIT_BACKBONES)}")
        if pool not in ('avg', 'spatial_softmax'):
            raise ValueError(f"unknown pool {pool!r}")
        if history < 1:
            raise ValueError(f"history counts the current frame, so it must be >= 1, got {history}")
        self.config = dict(num_actions=num_actions, chunk=chunk, backbone=backbone,
                           pretrained=pretrained, pool=pool, num_kp=num_kp,
                           state_dim=state_dim, hidden=hidden, dropout=dropout,
                           history=history)
        self.num_actions = num_actions
        self.chunk = chunk
        self.state_dim = state_dim
        self.history = history

        self.vit_input = None
        if backbone in VIT_BACKBONES:
            # Fine-tuned DINOv2: the trunk returns the CLS embedding directly.
            # ViT/14 needs sides that are multiples of 14, so frames are resized
            # 144x256 -> 140x252 inside the model; preprocessing stays unchanged.
            channels, self.vit_input = VIT_BACKBONES[backbone]
            self.trunk = torch.hub.load('facebookresearch/dinov2', backbone,
                                        pretrained=pretrained, verbose=False)
            self.pool = nn.Identity()
            pooled_dim = channels
        else:
            ctor, weights_attr, channels = BACKBONES[backbone]
            weights = getattr(torchvision.models, weights_attr).IMAGENET1K_V1 if pretrained else None
            trunk = ctor(weights=weights)
            # Keep the convolutional trunk only; avgpool/fc are replaced below.
            self.trunk = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool,
                                       trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)

        if self.vit_input is not None:
            pass
        elif pool == 'avg':
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            pooled_dim = channels
        else:
            self.pool = SpatialSoftmax(channels, num_kp)
            pooled_dim = self.pool.out_dim

        # history == 1 keeps exactly the single-frame layer shapes, so older
        # checkpoints load unchanged.
        self.head = nn.Sequential(
            nn.Linear(history * pooled_dim + state_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, chunk * num_actions),
        )

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [N,3,H,W] -> one feature vector per frame [N,D]. Flight calls
        this once per new camera frame and keeps the results (FrameHistory), so
        history costs no extra trunk passes in the control loop."""
        if self.vit_input is not None:
            frames = F.interpolate(frames, size=self.vit_input, mode='bilinear',
                                   align_corners=False, antialias=True)
        return self.pool(self.trunk(frames))

    def decide(self, features: torch.Tensor,
               state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """features [B,history,D], newest first (+ state) -> logits [B,chunk,num_actions]."""
        if features.shape[1] != self.history:
            raise ValueError(f"this policy takes {self.history} frame(s) per step, "
                             f"got {features.shape[1]}")
        f = features.flatten(1)
        if self.state_dim:
            if state is None:
                raise ValueError("this policy was trained with a state input; pass state=")
            f = torch.cat([f, state.to(f.dtype)], dim=1)
        return self.head(f).view(-1, self.chunk, self.num_actions)

    def forward(self, observation: torch.Tensor,
                state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """observation [B,3,H,W], or [B,history,3,H,W] newest first (+ state
        [B,state_dim]) -> logits [B,chunk,num_actions]."""
        if observation.dim() == 4:
            observation = observation.unsqueeze(1)
        b, t = observation.shape[:2]
        features = self.encode(observation.flatten(0, 1)).view(b, t, -1)
        return self.decide(features, state)

    def param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        """Lower LR on the pretrained trunk than on the randomly-initialised head."""
        trunk_params = list(self.trunk.parameters())
        head_params = list(self.pool.parameters()) + list(self.head.parameters())
        return [
            {'params': trunk_params, 'lr': backbone_lr, 'weight_decay': weight_decay},
            {'params': head_params, 'lr': head_lr, 'weight_decay': weight_decay},
        ]


class ModelEMA:
    """
    Exponential moving average of the weights. The EMA copy is what gets
    evaluated and saved: with ~68 correlated demos the per-step weights are
    noisy, and the average is consistently a little better and a lot less
    seed-dependent.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)
            else:
                s.copy_(v.detach())

    def state_dict(self, reference: nn.Module) -> Dict[str, torch.Tensor]:
        """EMA weights cast back to the reference model's dtypes."""
        ref = reference.state_dict()
        return {k: self.shadow[k].to(ref[k].dtype) for k in ref}


class TemporalEnsembler:
    """
    ACT-style temporal ensembling. Every step the policy predicts `chunk`
    future actions; after `chunk` steps there are `chunk` separate predictions
    for *this* step, made from frames 0..chunk-1 steps ago. Averaging them
    (newest weighted highest) is what keeps the commands smooth instead of
    chattering between forward-left and forward-right on adjacent frames.

    Averaging is done over probabilities, not over the chosen (vx, vy): the
    mean of "go left" and "go right" is "go straight into the pole", but the
    mean of their *distributions* still has two peaks, and the argmax of that
    commits to one side.
    """

    def __init__(self, chunk: int, decay: float = 0.1):
        self.chunk = chunk
        self.decay = decay
        self.buffer: List[np.ndarray] = []

    def reset(self):
        self.buffer.clear()

    def step(self, chunk_probs: np.ndarray) -> np.ndarray:
        """chunk_probs [chunk, num_actions] from the current frame -> probs [num_actions]."""
        chunk_probs = np.asarray(chunk_probs, dtype=np.float64)
        self.buffer.insert(0, chunk_probs)
        del self.buffer[self.chunk:]
        num = np.zeros(chunk_probs.shape[1])
        den = 0.0
        for age, probs in enumerate(self.buffer):   # buffer[age] was predicted `age` steps ago
            w = math.exp(-self.decay * age)
            num += w * probs[age]
            den += w
        return num / den


def history_indices(times, i: int, frames: int, dt: float, first: int = 0) -> List[int]:
    """Which frames a policy with `frames` frames of history sees at step `i`:
    [i, the frame nearest in time to times[i] - dt, nearest to times[i] - 2*dt, ...].

    `times` are the frames' timestamps in seconds, ascending. Nothing before
    `first` is used: when the history reaches back past the start of the
    episode it repeats the first frame, which is also all a flight has in its
    first moments. Training (ChunkedILDataset) and flight (FrameHistory) both
    go through this function, so they cannot disagree."""
    window = np.asarray(times[first:i + 1], dtype=np.float64)
    picks = [i]
    for k in range(1, frames):
        target = window[-1] - k * dt
        j = int(np.searchsorted(window, target))           # first frame at or after target
        if j > 0 and (j == len(window) or target - window[j - 1] <= window[j] - target):
            j -= 1                                         # the one before it is nearer
        picks.append(first + j)
    return picks


class FrameHistory:
    """Flight-side frame memory: push the newest frame's features, get back the
    stack the policy was trained on (newest first, then ~dt ago, ~2*dt ago...)."""

    def __init__(self, frames: int, dt: float):
        self.frames, self.dt = frames, dt
        self.times: List[float] = []
        self.items: list = []

    def reset(self):
        self.times.clear()
        self.items.clear()

    def push(self, t: float, item) -> list:
        self.times.append(t)
        self.items.append(item)
        # Keep one frame beyond the oldest instant history can ask for, so the
        # "nearest frame" there can still be the one just before it.
        horizon = t - (self.frames - 1) * self.dt
        keep = max(int(np.searchsorted(self.times, horizon)) - 1, 0)
        del self.times[:keep], self.items[:keep]
        return [self.items[j] for j in
                history_indices(self.times, len(self.times) - 1, self.frames, self.dt)]


def grouped_decision(probs: np.ndarray, action_set) -> int:
    """Pick an action by direction groups instead of flat argmax.

    At a pole, demos go left OR right -- both are in the data, so the policy's
    probability mass splits between the two sides while "forward" keeps a
    plurality, and flat argmax flies straight into the pole it clearly saw
    (observed in flight logs: turn mass 0.5+ split ~25/25 left/right, FWD
    picked anyway). Grouping by lateral direction first (sum of each side's
    probabilities), then taking the best action within the winning group,
    commits to a side exactly when the model's total evidence says "turn".
    """
    probs = np.asarray(probs, dtype=np.float64)
    groups = {}
    for i, a in enumerate(action_set):
        groups.setdefault(int(np.sign(a[1])), []).append(i)
    # Two-stage: turn-vs-straight on the TOTAL turn mass (an even left/right
    # split must still turn), then the stronger side, then best action in it.
    turn_sides = [s for s in groups if s != 0]
    turn_mass = sum(probs[groups[s]].sum() for s in turn_sides)
    straight = groups.get(0, [])
    if turn_sides and turn_mass > probs[straight].sum():
        side = max(turn_sides, key=lambda s: probs[groups[s]].sum())
        idx = groups[side]
    else:
        idx = straight or list(range(len(probs)))
    return int(idx[int(np.argmax(probs[idx]))])


def build_policy(stats: Dict, chunk: int = 5, backbone: str = 'resnet18',
                 pretrained: bool = True, pool: str = 'avg', num_kp: int = 32,
                 state_dim: int = 0, hidden: int = 512,
                 dropout: float = 0.1, history: int = 1) -> ChunkedVisuomotorPolicy:
    return ChunkedVisuomotorPolicy(num_actions=len(stats['action_set']), chunk=chunk,
                                   backbone=backbone, pretrained=pretrained, pool=pool,
                                   num_kp=num_kp, state_dim=state_dim, hidden=hidden,
                                   dropout=dropout, history=history)


def load_policy(path: str, device: str = 'cpu') -> Tuple[ChunkedVisuomotorPolicy, Dict]:
    """
    Rebuild a trained policy from a checkpoint written by train_policy.py.
    Returns (model in eval mode on `device`, checkpoint dict). The checkpoint
    carries `stats` -- crop, image size, action set, normalization -- so flight
    preprocesses exactly as training did.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt['model_config'])
    if ckpt.get('policy_type') == 'frozen':
        model = FrozenFeaturePolicy(**cfg)
    else:
        cfg['pretrained'] = False           # weights come from the checkpoint
        model = ChunkedVisuomotorPolicy(**cfg)
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    return model, ckpt


# --------------------------------------------------------------------------
# Frozen-encoder path: precomputed features (feat_cache.py) -> head only.
# With DINOv2 this is a first-class alternative to fine-tuning, not just a
# shortcut: its self-supervised features were built to be used frozen, and
# carry a good deal of lighting/color invariance from their training recipe.
ENCODERS = {
    # name: (feat_dim, input (H, W) -- ViT/14 needs multiples of 14)
    'dinov2_vits14': (384, (140, 252)),
    'dinov2_vitb14': (768, (140, 252)),
    'resnet18': (512, None),       # None = whatever image size the cache holds
    # DeFM depth foundation model, fed by Depth Anything V2 (defm_encoder.py):
    # RGB -> DAV2 relative depth -> DeFM's own dav2 transform -> frozen ViT-S/14
    'defm_vits14': (384, (140, 252)),
    # Feature fusion: geometry (DeFM) + semantics (DINOv2), concatenated.
    'defm_vits14+dinov2_vits14': (768, (140, 252)),
}


def load_frozen_encoder(name: str, device: str = 'cpu'):
    """Returns (module mapping [B,3,H,W] normalized images -> [B,feat_dim],
    feat_dim, required input size or None)."""
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}, pick from {sorted(ENCODERS)}")
    feat_dim, in_size = ENCODERS[name]
    if '+' in name:
        parts = [load_frozen_encoder(p, device)[0] for p in name.split('+')]

        class _Concat(nn.Module):
            def __init__(self, mods):
                super().__init__()
                self.mods = nn.ModuleList(mods)

            def forward(self, x):
                return torch.cat([m(x) for m in self.mods], dim=1)

        return _Concat(parts).to(device).eval(), feat_dim, in_size
    if name == 'defm_vits14':
        from defm_encoder import DeFMEncoder
        enc = DeFMEncoder('defm_vit_s14')
    elif name.startswith('dinov2'):
        enc = torch.hub.load('facebookresearch/dinov2', name, verbose=False)
    else:
        ctor, weights_attr, _ = BACKBONES[name]
        m = ctor(weights=getattr(torchvision.models, weights_attr).IMAGENET1K_V1)
        enc = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2,
                            m.layer3, m.layer4, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, feat_dim, in_size


class FrozenFeaturePolicy(nn.Module):
    """Head over precomputed frozen-encoder features -> chunked action logits.
    The encoder is NOT part of this module (or its checkpoint); flight loads
    it separately via load_frozen_encoder(config['encoder'])."""

    def __init__(self, num_actions: int, chunk: int, encoder: str,
                 feat_dim: int, state_dim: int = 0, hidden: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(num_actions=num_actions, chunk=chunk, encoder=encoder,
                           feat_dim=feat_dim, state_dim=state_dim, hidden=hidden,
                           dropout=dropout)
        self.num_actions, self.chunk, self.state_dim = num_actions, chunk, state_dim
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim + state_dim),
            nn.Linear(feat_dim + state_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, chunk * num_actions),
        )

    def forward(self, features: torch.Tensor,
                state: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.state_dim:
            if state is None:
                raise ValueError("this policy was trained with a state input; pass state=")
            features = torch.cat([features, state.to(features.dtype)], dim=1)
        return self.head(features).view(-1, self.chunk, self.num_actions)
