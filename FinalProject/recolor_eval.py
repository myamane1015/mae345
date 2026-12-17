"""
Score finished checkpoints on the validation flights twice: as recorded, and
with every pole recolored (the same fixed recoloring train_policy.py reports
as "recolored poles"). For checkpoints trained before that score existed.

    python recolor_eval.py checkpoints/r18_aug_s2.pt results/recolor/*.pt

The drop from the first number to the second is how much the policy relies on
the poles being the colors the pilots flew past.
"""
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

import obs_cache
from dataloader import DEFAULT_DATA_DIR, IMAGE_SIZE
from policy import load_policy
from train_policy import ChunkedILDataset, evaluate

VAL_TRIALS = '4,27,29,30,32,37,41,43,44,48,52,56,60,66'


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('models', nargs='+')
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--val-trials', default=VAL_TRIALS)
    p.add_argument('--num-workers', type=int, default=6)
    args = p.parse_args()
    device = ('cuda' if torch.cuda.is_available()
              else 'mps' if torch.backends.mps.is_available() else 'cpu')
    val_trials = sorted(int(t) for t in args.val_trials.split(','))

    print(f"{'checkpoint':44s} {'as recorded':>11s} {'recolored':>9s} {'drop':>6s}")
    for path in args.models:
        model, ckpt = load_policy(path, device=device)
        if ckpt.get('policy_type') == 'frozen' or ckpt.get('state_input', 'none') != 'none':
            print(f"{path[-44:]:44s} skipped (not a camera-only fine-tuned policy)")
            continue
        stats = ckpt['stats']
        crop_top = stats['crop_top']
        history = ckpt.get('history') or {'frames': 1, 'dt': 0.0}
        common = dict(
            data_dir=args.data_dir, trial_numbers=val_trials, image_size=IMAGE_SIZE,
            crop_top=crop_top, chunk=ckpt['chunk'], augment=False, stats=stats,
            history=history['frames'], history_dt=history['dt'],
            cache=obs_cache.build_or_load(args.data_dir, crop_top, IMAGE_SIZE, verbose=False),
            pole_masks=obs_cache.load_pole_masks(args.data_dir, crop_top, IMAGE_SIZE))
        scores = []
        for recolor_all in (False, True):
            loader = DataLoader(ChunkedILDataset(recolor_all=recolor_all, **common),
                                batch_size=128, shuffle=False, num_workers=args.num_workers)
            scores.append(evaluate(model, loader, device, len(stats['action_set']), False)['macro_recall'])
        print(f"{path[-44:]:44s} {scores[0]:>11.3f} {scores[1]:>9.3f} {scores[0] - scores[1]:>+6.3f}",
              flush=True)


if __name__ == '__main__':
    main()
