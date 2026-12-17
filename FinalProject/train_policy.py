"""
Train the slalom policy: ResNet18 -> chunked action classification.

    conda activate mae345-il
    python train_policy.py                     # full training run -> my_policy.pt
    python train_policy.py --epochs 1 --limit-batches 5   # smoke test

The recipe (each choice is explained where it is implemented):
  * classification over the demos' discrete action set   (policy.py)
  * action chunking: predict the next --chunk actions    (ChunkedILDataset)
  * class-balanced loss: "forward" is 62% of the data    (class_weights)
  * ImageNet-pretrained trunk at a lower LR than the head
  * EMA weights evaluated and saved                      (policy.ModelEMA)
  * model selection on macro recall (mean per-class recall), not accuracy:
    with this imbalance, accuracy is mostly "how often did it say forward"

The checkpoint my_policy.pt carries everything flight needs:
    {'model', 'model_config', 'stats', 'chunk', 'metrics', ...}
and fly_policy.py / policy.load_policy() consume it directly.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import (CrazyflieILDataset, DEFAULT_DATA_DIR, IMAGE_SIZE,
                        MIRROR_ACTION, MIRROR_STATE, _action_key, build_action_set,
                        recorded_crops, split_trials)
import obs_cache
import feat_cache
from policy import ENCODERS, FrozenFeaturePolicy, ModelEMA, build_policy, history_indices

STATE_SUBSETS = {          # --state-input: which state entries the policy may see
    'none': [],
    'vel': ['vx', 'vy', 'vz'],   # body velocities: layout-independent, unlike x/y/yaw
}
STATE_KEYS = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'roll', 'pitch', 'yaw']


class ChunkedILDataset(CrazyflieILDataset):
    """
    CrazyflieILDataset, with two changes:
      * the label is the next `chunk` action classes (ACT-style action
        chunking), clamped at the end of the trial -- the demo's last action
        is simply held, which matches how the ensembler flies it;
      * images come from the mmap'd obs_cache instead of per-sample JPEG
        decode (identical pixels: the cache stores the post-resize image and
        the transform's Resize is then a no-op; augmentation still randomizes).
    Mirror augmentation flips the image, the state AND every class in the
    chunk, so a flipped sample stays a valid demonstration.

    With `history` > 1 the observation is [history, 3, H, W], newest first:
    the current frame and the frames nearest `history_dt`, 2 * `history_dt`...
    seconds earlier (policy.history_indices, the same rule flight uses). All
    frames of a sample share one mirror decision and one draw of the affine /
    color augmentation - the camera did not move or change color between them.
    `history_dropout` is the fraction of training samples whose history is
    replaced by copies of the current frame: the motion between frames gives
    the pilot's last command away, and a policy that can always read it learns
    to repeat itself instead of looking (the copycat problem, see policy.py).
    """

    def __init__(self, *args, chunk: int = 5, cache=None, state_subset=None,
                 history: int = 1, history_dt: float = 0.0, history_dropout: float = 0.0,
                 pole_masks=None, pole_recolor: float = 0.0, recolor_all: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk = chunk
        self.cache = cache
        self.history = history
        self.history_dt = history_dt
        self.history_dropout = history_dropout
        # Pole recoloring (training only): with probability `pole_recolor` the
        # poles of a sample, and only the poles, get a random new color, so
        # the policy has to find them by shape and place, not by blue/red.
        self.pole_masks = pole_masks
        self.pole_recolor = pole_recolor if (pole_masks is not None and self.augment) else 0.0
        # Validation on unseen pole colors: `recolor_all` recolors the poles of
        # EVERY sample, with a draw fixed by the sample index so every model
        # and every epoch is scored on the identical recolored frames.
        self.recolor_all = recolor_all and pole_masks is not None
        self._rng = None
        self.times = [np.array([e['timestamp'] for e in trial['data_log']], dtype=np.float64)
                      for trial in self.trials]
        self.state_subset_idx = ([STATE_KEYS.index(k) for k in state_subset]
                                 if state_subset else [])
        # class index -> class index of the mirrored action
        self.mirror_class = torch.tensor(
            [self._action_index[_action_key(np.array(a) * MIRROR_ACTION)]
             for a in self.action_set], dtype=torch.long)

    def _image(self, trial, i):
        image = self.cache.get(trial['trial_number'], i) if self.cache is not None else None
        if image is None:
            import cv2
            path = trial['trial_dir'] / trial['data_log'][i]['image_path']
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError(f"failed to read {path}")
            image = cv2.cvtColor(bgr[trial['extra_crop']:], cv2.COLOR_BGR2RGB)
        return image

    def _frames(self, t, i):
        """Frame indices of this sample's observation, newest first."""
        if self.history == 1:
            return [i]
        if self.augment and torch.rand(()).item() < self.history_dropout:
            return [i] * self.history
        return history_indices(self.times[t], i, self.history, self.history_dt,
                               first=self.trials[t]['start'])

    def _transform_together(self, images):
        """self.transform on every image with the SAME random draw. torchvision's
        random transforms read torch's global RNG, so rewinding it before each
        image replays the identical affine and color jitter."""
        if len(images) == 1:
            return self.transform(images[0])
        rng = torch.get_rng_state()
        out = []
        for image in images:
            torch.set_rng_state(rng)
            out.append(self.transform(image))
        return torch.stack(out)

    def __getitem__(self, idx):
        t, i = self.samples[idx]
        trial = self.trials[t]
        entry = trial['data_log'][i]

        frames = self._frames(t, i)
        images = [self._image(trial, j) for j in frames]
        rng = None
        if self.recolor_all:
            rng = np.random.default_rng(idx)
        elif self.pole_recolor and torch.rand(()).item() < self.pole_recolor:
            if self._rng is None:      # per worker, seeded from torch's per-worker seed
                self._rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
            rng = self._rng
        if rng is not None:
            params = None
            for k, j in enumerate(frames):
                mask = self.pole_masks.get(trial['trial_number'], j)
                if mask is not None:
                    images[k], params = obs_cache.recolor_poles(images[k], mask, rng, params)

        state = np.array([entry['state'][k] for k in STATE_KEYS], dtype=np.float32)
        last = trial['end'] - 1
        classes = torch.tensor(
            [self._action_index[_action_key(trial['data_log'][min(i + k, last)]['action'])]
             for k in range(self.chunk)], dtype=torch.long)

        if self.augment and np.random.random() < 0.5:
            images = [np.ascontiguousarray(image[:, ::-1]) for image in images]
            state = state * MIRROR_STATE
            classes = self.mirror_class[classes]

        state = torch.from_numpy(state)
        if self.normalize_states:
            state = (state - self.state_stats['mean']) / self.state_stats['std']
        if self.state_subset_idx:
            state = state[self.state_subset_idx]

        return {'observation': self._transform_together(images), 'state': state,
                'action_classes': classes}


class FrozenChunkedDataset(ChunkedILDataset):
    """ChunkedILDataset, but the observation is a precomputed frozen-encoder
    feature vector. Mirror augmentation picks the cached flipped-image
    features and flips the labels; jitter/affine augmentation does not exist
    in this mode (see feat_cache.py)."""

    def __init__(self, *args, features: feat_cache.FeatCache, **kwargs):
        super().__init__(*args, cache=None, **kwargs)
        self.features = features

    def __getitem__(self, idx):
        t, i = self.samples[idx]
        trial = self.trials[t]

        mirrored = self.augment and np.random.random() < 0.5
        feats = torch.from_numpy(self.features.get(trial['trial_number'], i, mirrored))

        state = np.array([trial['data_log'][i]['state'][k] for k in STATE_KEYS],
                         dtype=np.float32)
        last = trial['end'] - 1
        classes = torch.tensor(
            [self._action_index[_action_key(trial['data_log'][min(i + k, last)]['action'])]
             for k in range(self.chunk)], dtype=torch.long)
        if mirrored:
            state = state * MIRROR_STATE
            classes = self.mirror_class[classes]

        state = torch.from_numpy(state)
        if self.normalize_states:
            state = (state - self.state_stats['mean']) / self.state_stats['std']
        if self.state_subset_idx:
            state = state[self.state_subset_idx]
        return {'observation': feats, 'state': state, 'action_classes': classes}


def make_datasets(args):
    crop_top = max(recorded_crops(args.data_dir).values())
    frozen = args.frozen_encoder != 'none'
    if frozen:
        device = ('cuda' if torch.cuda.is_available()
                  else 'mps' if torch.backends.mps.is_available() else 'cpu')
        features = feat_cache.build_or_load(args.data_dir, crop_top, IMAGE_SIZE,
                                            args.frozen_encoder, device=device)
        cache = None
    else:
        cache = (None if args.no_cache
                 else obs_cache.build_or_load(args.data_dir, crop_top, IMAGE_SIZE,
                                              workers=args.cache_workers))
    train_trials, val_trials = split_trials(args.data_dir, args.val_fraction, args.split_seed)
    if args.val_trials:
        # A fixed validation set, so models trained on more demos are scored on
        # the same flights as older ones; every other trial goes to training.
        val_trials = sorted(int(t) for t in args.val_trials.split(','))
        everything = sorted(set(train_trials) | set(split_trials(args.data_dir, args.val_fraction,
                                                                 args.split_seed)[1]))
        missing = set(val_trials) - set(everything)
        if missing:
            raise SystemExit(f"--val-trials {sorted(missing)} are not in {args.data_dir}")
        train_trials = [t for t in everything if t not in val_trials]
    print(f"Split (seed {args.split_seed}): {len(train_trials)} train / {len(val_trials)} val trials; "
          f"val = {val_trials}")

    subset = STATE_SUBSETS[args.state_input]
    common = dict(data_dir=args.data_dir, image_size=IMAGE_SIZE, crop_top=crop_top,
                  chunk=args.chunk, state_subset=subset, aug=args.aug)
    if frozen:
        common['features'] = features
    else:
        common.update(cache=cache, history=args.history, history_dt=args.history_dt,
                      history_dropout=args.history_dropout, pole_recolor=args.pole_recolor)
        # Masks are loaded whenever they exist, not only when training recolors:
        # a plain run is still scored on recolored poles, which is the baseline
        # the recoloring runs have to beat.
        try:
            common['pole_masks'] = obs_cache.load_pole_masks(args.data_dir, crop_top, IMAGE_SIZE)
        except FileNotFoundError:
            if args.pole_recolor > 0:
                raise
    cls = FrozenChunkedDataset if frozen else ChunkedILDataset
    # Action set over ALL trials so no split lacks a class (mirrors create_dataloaders).
    all_actions = np.concatenate([
        CrazyflieILDataset(data_dir=args.data_dir, trial_numbers=tr, crop_top=crop_top,
                           verbose=False).all_actions()
        for tr in (train_trials, val_trials)])
    action_set = build_action_set(all_actions)

    train_ds = cls(trial_numbers=train_trials, augment=True,
                   action_set=action_set, **common)
    val_ds = cls(trial_numbers=val_trials, augment=False,
                 stats=train_ds.get_stats(), **common)
    recolored_ds = None
    if common.get('pole_masks') is not None:
        recolored_ds = cls(trial_numbers=val_trials, augment=False, recolor_all=True,
                           stats=train_ds.get_stats(), **common)
    return train_ds, val_ds, recolored_ds


def class_weights(dataset) -> torch.Tensor:
    """Inverse-sqrt-frequency weights, mean-normalized. 'forward' is 62% of
    frames and 'stop' is 0.7%; unweighted CE converges to 'always forward',
    which flies straight into the first pole. sqrt rather than full inverse:
    full inverse makes 159 'stop' frames carry as much gradient as 14k
    'forward' frames and training fixates on them."""
    counts = torch.tensor([dataset.action_counts()[a] for a in dataset.action_set],
                          dtype=torch.float32).clamp(min=1)
    w = counts.rsqrt()
    return w / w.mean()


def _recall_summary(confusion):
    recalls = confusion.diag().float() / confusion.sum(dim=1).clamp(min=1).float()
    present = confusion.sum(dim=1) > 0
    accuracy = (confusion.diag().sum() / confusion.sum().clamp(min=1)).item()
    return accuracy, recalls[present].mean().item(), recalls.tolist()


@torch.no_grad()
def evaluate(model, loader, device, num_actions, use_state):
    model.eval()
    confusion = torch.zeros(num_actions, num_actions, dtype=torch.long)
    # History policies are scored a second time with every history frame
    # replaced by the current one. That removes the motion between frames -
    # the cue that leaks the pilot's previous command - and leaves what the
    # policy can tell from the scene alone. A large drop means the headline
    # number is mostly "repeat what the pilot was already doing".
    still = torch.zeros_like(confusion)
    has_history = False
    loss_sum, n = 0.0, 0
    for batch in loader:
        obs = batch['observation'].to(device)
        state = batch['state'].to(device) if use_state else None
        target = batch['action_classes'].to(device)            # [B, K]
        logits = model(obs, state)                             # [B, K, A]
        loss_sum += F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                    reduction='sum').item()
        n += target.numel()
        pred0 = logits[:, 0].argmax(dim=1)                     # judge on the executed step
        for tgt, prd in zip(target[:, 0].cpu(), pred0.cpu()):
            confusion[tgt, prd] += 1
        if obs.dim() == 5 and obs.shape[1] > 1:
            has_history = True
            frozen_obs = obs[:, :1].expand(-1, obs.shape[1], -1, -1, -1)
            pred_still = model(frozen_obs, state)[:, 0].argmax(dim=1)
            for tgt, prd in zip(target[:, 0].cpu(), pred_still.cpu()):
                still[tgt, prd] += 1
    accuracy, macro_recall, recalls = _recall_summary(confusion)
    metrics = {
        'val_loss': loss_sum / max(n, 1),
        'accuracy': accuracy,
        'macro_recall': macro_recall,
        'per_class_recall': recalls,
        'confusion': confusion.tolist(),
    }
    if has_history:
        accuracy, macro_recall, _ = _recall_summary(still)
        metrics.update(accuracy_still_history=accuracy, macro_recall_still_history=macro_recall)
    return metrics


def benchmark_latency(model, device, image_size, use_state, state_dim, iters=50):
    """Milliseconds per forward pass -- must fit in the 50 ms control period
    with room to spare. With history this encodes every frame of the stack, an
    upper bound: flight encodes only the new frame and reuses the rest."""
    model.eval()
    x = torch.zeros(1, model.history, 3, *image_size, device=device)
    s = torch.zeros(1, state_dim, device=device) if use_state else None
    with torch.no_grad():
        for _ in range(5):
            model(x, s)
        if device == 'mps':
            torch.mps.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(x, s)
        if device == 'mps':
            torch.mps.synchronize()
    return (time.time() - t0) / iters * 1000


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--out', default='my_policy.pt')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--chunk', type=int, default=5)
    p.add_argument('--backbone', default='resnet18', choices=['resnet18', 'resnet34', 'resnet50', 'dinov2_vits14'])
    p.add_argument('--pool', default='avg', choices=['avg', 'spatial_softmax'])
    p.add_argument('--state-input', default='none', choices=sorted(STATE_SUBSETS),
                   help="what the policy sees besides the image ('vel' = body velocities)")
    p.add_argument('--head-lr', type=float, default=3e-4)
    p.add_argument('--backbone-lr', type=float, default=3e-5)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--warmup-epochs', type=float, default=1.0)
    p.add_argument('--label-smoothing', type=float, default=0.05)
    p.add_argument('--hidden', type=int, default=512, help="policy head width")
    p.add_argument('--dropout', type=float, default=0.1, help="policy head dropout")
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=0, help="model init / shuffling seed")
    p.add_argument('--split-seed', type=int, default=0,
                   help="train/val split seed, kept separate so seed sweeps share a val set")
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--cache-workers', type=int, default=8)
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--frozen-encoder', default='none', choices=['none'] + sorted(ENCODERS),
                   help="train only a head on precomputed frozen-encoder features "
                        "(seconds/epoch; mirror aug survives, jitter/affine don't)")
    p.add_argument('--history', type=int, default=1,
                   help="frames the policy sees per step, counting the current one")
    p.add_argument('--history-dt', type=float, default=0.3,
                   help="seconds between the frames of the history")
    p.add_argument('--history-dropout', type=float, default=0.25,
                   help="fraction of training samples whose history is blanked to copies "
                        "of the current frame (against copying the previous command)")
    p.add_argument('--aug', default='standard', choices=['standard', 'strong'],
                   help="training augmentation; 'strong' adds hue/lighting/blur/occlusion")
    p.add_argument('--pole-recolor', type=float, default=0.0,
                   help="fraction of training samples whose poles (polemask/ masks) are recolored")
    p.add_argument('--val-trials', default='',
                   help="comma-separated fixed validation trials (overrides the seeded split)")
    p.add_argument('--limit-batches', type=int, default=0, help="debug: cap batches per epoch")
    args = p.parse_args()
    if args.history < 1:
        p.error("--history counts the current frame, so it must be >= 1")
    if args.history > 1 and args.frozen_encoder != 'none':
        p.error("--history is only implemented for the fine-tuned path (no --frozen-encoder)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ('cuda' if torch.cuda.is_available()
              else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")

    train_ds, val_ds, recolored_ds = make_datasets(args)
    use_state = args.state_input != 'none'
    state_dim = len(STATE_SUBSETS[args.state_input])

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     persistent_workers=args.num_workers > 0,
                     pin_memory=device == 'cuda')
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    recolored_loader = (DataLoader(recolored_ds, shuffle=False, **loader_kw)
                        if recolored_ds is not None else None)

    frozen = args.frozen_encoder != 'none'
    if frozen:
        feat_dim = ENCODERS[args.frozen_encoder][0]
        def new_model():
            return FrozenFeaturePolicy(num_actions=len(train_ds.action_set),
                                       chunk=args.chunk, encoder=args.frozen_encoder,
                                       feat_dim=feat_dim, state_dim=state_dim,
                                       hidden=args.hidden, dropout=args.dropout)
        model = new_model().to(device)
        optimizer_groups = [{'params': model.parameters(), 'lr': args.head_lr,
                             'weight_decay': args.weight_decay}]
    else:
        def new_model(pretrained=False):
            return build_policy(train_ds.get_stats(), chunk=args.chunk,
                                backbone=args.backbone, pool=args.pool,
                                state_dim=state_dim, pretrained=pretrained,
                                hidden=args.hidden, dropout=args.dropout,
                                history=args.history)
        model = new_model(pretrained=True).to(device)
        optimizer_groups = model.param_groups(args.backbone_lr, args.head_lr,
                                              args.weight_decay)
    ema = ModelEMA(model, decay=args.ema_decay)
    weights = class_weights(train_ds).to(device)
    print("Class weights:", {a: round(w, 2) for a, w in
                             zip(map(tuple, train_ds.action_set), weights.tolist())})
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(optimizer_groups)
    steps_per_epoch = (min(args.limit_batches, len(train_loader))
                       if args.limit_batches else len(train_loader))
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * t))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    stats = train_ds.get_stats()
    history, best = [], {'macro_recall': -1.0}
    out_path = Path(args.out)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for b, batch in enumerate(train_loader):
            if args.limit_batches and b >= args.limit_batches:
                break
            obs = batch['observation'].to(device)
            state = batch['state'].to(device) if use_state else None
            target = batch['action_classes'].to(device)
            logits = model(obs, state)
            loss = criterion(logits.flatten(0, 1), target.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            loss_sum += loss.item() * target.shape[0]
            seen += target.shape[0]

        # Evaluate the EMA weights -- those are what would be saved.
        eval_model = new_model().to(device)
        eval_model.load_state_dict(ema.state_dict(model))
        metrics = evaluate(eval_model, val_loader, device, len(stats['action_set']), use_state)
        if recolored_loader is not None:
            # The same validation flights with every pole given a color the
            # pilots never flew: how much of the score survives is how little
            # the policy leans on the poles being blue and red.
            rc = evaluate(eval_model, recolored_loader, device, len(stats['action_set']), use_state)
            metrics.update(macro_recall_recolored=rc['macro_recall'],
                           accuracy_recolored=rc['accuracy'],
                           per_class_recall_recolored=rc['per_class_recall'])
        metrics.update(epoch=epoch, train_loss=loss_sum / max(seen, 1),
                       seconds=round(time.time() - t0, 1))
        history.append(metrics)
        if 'macro_recall_recolored' in metrics:
            print(f"    recolored poles: macroR {metrics['macro_recall_recolored']:.3f}  "
                  f"acc {metrics['accuracy_recolored']:.3f}")
        still = (f"  still-history macroR {metrics['macro_recall_still_history']:.3f}"
                 if 'macro_recall_still_history' in metrics else "")
        print(f"epoch {epoch:3d}/{args.epochs}  train {metrics['train_loss']:.4f}  "
              f"val {metrics['val_loss']:.4f}  acc {metrics['accuracy']:.3f}  "
              f"macroR {metrics['macro_recall']:.3f}{still}  ({metrics['seconds']}s)")

        if metrics['macro_recall'] > best['macro_recall']:
            best = metrics
            torch.save({
                'model': {k: v.cpu() for k, v in ema.state_dict(model).items()},
                'model_config': model.config,
                'stats': stats,
                'chunk': args.chunk,
                'state_input': args.state_input,
                # how flight must assemble the observation (policy.FrameHistory)
                'history': {'frames': args.history, 'dt': args.history_dt},
                'policy_type': 'frozen' if frozen else 'finetuned',
                'metrics': metrics,
                'args': vars(args),
            }, out_path)
            print(f"  -> saved {out_path} (best macro recall {best['macro_recall']:.3f})")

    if not frozen:
        ms = benchmark_latency(model, device, IMAGE_SIZE, use_state, state_dim)
        print(f"\nInference latency on {device}: {ms:.1f} ms/frame "
              f"(control period is 50 ms at 20 Hz)")
    else:
        print(f"\n(frozen encoder: flight-time latency = {args.frozen_encoder} forward "
              f"+ head; measure with fly_policy.py --dry-run)")
    actions = [tuple(a) for a in stats['action_set']]
    print(f"Best epoch {best.get('epoch')}: macro recall {best['macro_recall']:.3f}, "
          f"accuracy {best.get('accuracy', float('nan')):.3f}")
    if 'macro_recall_recolored' in best:
        print(f"  on recolored poles: macro recall {best['macro_recall_recolored']:.3f}, "
              f"accuracy {best['accuracy_recolored']:.3f}")
    if 'macro_recall_still_history' in best:
        print(f"  with the history frozen to the current frame: macro recall "
              f"{best['macro_recall_still_history']:.3f}, accuracy "
              f"{best['accuracy_still_history']:.3f} (the part that does not come from "
              f"reading the pilot's previous command off the motion)")
    if 'per_class_recall' in best:
        print("Per-class recall:")
        for a, r in zip(actions, best['per_class_recall']):
            print(f"  {a}: {r:.3f}")
    json.dump(history, open(out_path.with_suffix('.history.json'), 'w'), indent=1)
    print(f"History -> {out_path.with_suffix('.history.json')}")


if __name__ == '__main__':
    main()
