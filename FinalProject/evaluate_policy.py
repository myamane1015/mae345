"""
Offline evaluation of a trained checkpoint, the way it will actually be flown:
frames of each validation trial in order, through the SAME TemporalEnsembler
as fly_policy.py, comparing the ensembled action to the pilot's.

    python evaluate_policy.py                      # metrics over the val split
    python evaluate_policy.py --video trial_04     # + overlay video of one trial

Open-loop frame accuracy understates a policy (several actions are often
acceptable), so this also reports direction agreement: whether the predicted
lateral sign (left / straight / right) matches the pilot's. Disagreeing on
left-vs-straight near a pole is what actually hits poles.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dataloader import (CrazyflieILDataset, DEFAULT_DATA_DIR, IMAGE_SIZE,
                        STATE_KEYS, _image_transform, split_trials)
import feat_cache
from policy import TemporalEnsembler, load_frozen_encoder, load_policy


def device_pick():
    return ('cuda' if torch.cuda.is_available()
            else 'mps' if torch.backends.mps.is_available() else 'cpu')


@torch.no_grad()
def run_trial(model, trial, ctx, action_index, ensembler, device, batch=64):
    """Returns (pilot classes, raw argmax classes, ensembled classes) over the
    trial's non-idle frames, in temporal order. ctx carries the checkpoint's
    preprocessing: image transform or frozen encoder, and optional vel state."""
    log = trial['data_log']
    frames = range(trial['start'], trial['end'])
    images = []
    for i in frames:
        bgr = cv2.imread(str(trial['trial_dir'] / log[i]['image_path']))
        images.append(cv2.cvtColor(bgr[trial['extra_crop']:], cv2.COLOR_BGR2RGB))
    if ctx['frozen']:
        units = torch.stack([feat_cache.preprocess_unit(im, ctx['image_size'])
                             for im in images])
        obs = torch.cat([feat_cache.encode_batch(ctx['encoder'],
                                                 units[s:s + batch].to(device),
                                                 ctx['enc_in_size']).cpu()
                         for s in range(0, len(units), batch)])
    else:
        obs = torch.stack([ctx['transform'](im) for im in images])

    states = None
    if ctx['state_input'] == 'vel':
        full = torch.tensor([[log[i]['state'][k] for k in STATE_KEYS] for i in frames],
                            dtype=torch.float32)
        full = (full - ctx['state_mean']) / ctx['state_std']
        states = full[:, 3:6]                           # vx, vy, vz

    probs = []
    for s in range(0, len(obs), batch):
        st = states[s:s + batch].to(device) if states is not None else None
        p = model(obs[s:s + batch].to(device), st).softmax(dim=-1)
        probs.append(p.cpu().numpy())
    probs = np.concatenate(probs)                       # [T, chunk, A]

    ensembler.reset()
    raw, ens, pilot = [], [], []
    for i, t in enumerate(frames):
        merged = ensembler.step(probs[i])
        raw.append(int(probs[i, 0].argmax()))
        ens.append(int(merged.argmax()))
        key = tuple(round(float(a), 3) for a in log[t]['action'])
        pilot.append(action_index[key])
    return np.array(pilot), np.array(raw), np.array(ens), probs


def lateral_sign(action):                 # -1 right, 0 straight, +1 left
    return int(np.sign(action[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default='my_policy.pt')
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--seed', type=int, default=0, help="must match training's --seed")
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--ensemble-decay', type=float, default=0.1)
    p.add_argument('--video', default=None, help="trial name (e.g. trial_04) to render an overlay video for")
    args = p.parse_args()

    device = device_pick()
    model, ckpt = load_policy(args.model, device=device)
    if (ckpt.get('history') or {}).get('frames', 1) > 1:
        raise SystemExit("this replay feeds one frame per step, so it cannot score a "
                         "frame-history checkpoint yet; use the still-history numbers "
                         "train_policy.py prints")
    stats = ckpt['stats']
    action_set = [tuple(a) for a in stats['action_set']]
    action_index = {a: i for i, a in enumerate(action_set)}
    _, val_trials = split_trials(args.data_dir, args.val_fraction, args.seed)
    print(f"Checkpoint: epoch {ckpt['metrics']['epoch']}, "
          f"macro recall {ckpt['metrics']['macro_recall']:.3f} | val trials {val_trials}")

    ds = CrazyflieILDataset(data_dir=args.data_dir, trial_numbers=val_trials,
                            crop_top=stats['crop_top'], stats=stats, verbose=False)
    ctx = {
        'frozen': ckpt.get('policy_type') == 'frozen',
        'state_input': ckpt.get('state_input', 'none'),
        'image_size': tuple(stats['image_size']),
        'state_mean': stats['state_stats']['mean'].cpu(),
        'state_std': stats['state_stats']['std'].cpu(),
    }
    if ctx['frozen']:
        name = ckpt['model_config']['encoder']
        print(f"Loading frozen encoder {name} ...")
        ctx['encoder'], _, ctx['enc_in_size'] = load_frozen_encoder(name, device)
    else:
        ctx['transform'] = _image_transform(ctx['image_size'], augment=False)

    agree_raw = agree_ens = dir_agree = total = 0
    confusion = np.zeros((len(action_set), len(action_set)), dtype=int)
    per_trial = []
    for trial in ds.trials:
        ens_er = TemporalEnsembler(chunk=ckpt['chunk'], decay=args.ensemble_decay)
        pilot, raw, ens, probs = run_trial(model, trial, ctx, action_index, ens_er, device)
        n = len(pilot)
        a_raw, a_ens = (raw == pilot).mean(), (ens == pilot).mean()
        d = np.mean([lateral_sign(action_set[e]) == lateral_sign(action_set[p])
                     for e, p in zip(ens, pilot)])
        agree_raw += (raw == pilot).sum(); agree_ens += (ens == pilot).sum()
        dir_agree += int(d * n); total += n
        np.add.at(confusion, (pilot, ens), 1)
        per_trial.append((trial['trial_number'], n, a_raw, a_ens, d))
        if args.video and trial['trial_dir'].name == args.video:
            render_video(trial, ens, pilot, action_set, args)

    print(f"\n{'trial':>6} {'frames':>7} {'raw acc':>8} {'ens acc':>8} {'dir agree':>9}")
    for tn, n, ar, ae, d in per_trial:
        print(f"{tn:>6} {n:>7} {ar:>8.3f} {ae:>8.3f} {d:>9.3f}")
    print(f"{'ALL':>6} {total:>7} {agree_raw/total:>8.3f} {agree_ens/total:>8.3f} "
          f"{dir_agree/total:>9.3f}")
    recalls = confusion.diagonal() / np.maximum(confusion.sum(axis=1), 1)
    print(f"\nEnsembled macro recall: {recalls[confusion.sum(axis=1) > 0].mean():.3f}")
    print("Confusion (rows pilot, cols policy):")
    header = '          ' + ' '.join(f"{i:>6}" for i in range(len(action_set)))
    print(header)
    for i, row in enumerate(confusion):
        print(f"  {i} {action_set[i][:2]!s:>7}" + ' '.join(f"{v:>6}" for v in row))


def render_video(trial, ens, pilot, action_set, args):
    out = Path(args.model).with_suffix('') .name + f"_{trial['trial_dir'].name}.mp4"
    log, start = trial['data_log'], trial['start']
    first = cv2.imread(str(trial['trial_dir'] / log[start]['image_path']))
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 18, (w, h + 60))
    arrow = {1: '<- LEFT', 0: 'STRAIGHT', -1: 'RIGHT ->'}
    for k, i in enumerate(range(start, trial['end'])):
        frame = cv2.imread(str(trial['trial_dir'] / log[i]['image_path']))
        canvas = np.zeros((h + 60, w, 3), dtype=np.uint8)
        canvas[:h] = frame
        pa, ea = action_set[pilot[k]], action_set[ens[k]]
        ok = pilot[k] == ens[k]
        cv2.putText(canvas, f"pilot:  {arrow[int(np.sign(pa[1]))]:>9}  {pa[:2]}",
                    (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(canvas, f"policy: {arrow[int(np.sign(ea[1]))]:>9}  {ea[:2]}",
                    (10, h + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 220, 0) if ok else (0, 0, 255), 2)
        vw.write(canvas)
    vw.release()
    print(f"Overlay video -> {out}")


if __name__ == '__main__':
    main()
