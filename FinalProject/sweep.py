"""
Train many policy variants at once on the cluster, then rank them.

    python sweep.py submit sweeps/default.txt --tag dec20   # one GPU per variant
    python sweep.py status --tag dec20
    python sweep.py collect --tag dec20                     # leaderboard

A sweep file lists one run per line, `<name> <train_policy.py flags>`. Each
line becomes one task of a Slurm array job (sweep.slurm), at most --max-gpus
running at once. Checkpoints land in results/<tag>/<name>.pt next to their
.history.json, and Slurm logs in slurm_outputs/<tag>/.

Ranking. Every run shares the same validation flights (split seed 0), so the
scores are comparable. But they are one 20% split of a few dozen flights, so:
  * runs are compared against the spread of the plain-recipe seeds (r18_s*),
    and a variant only counts as better if it beats the best seed by more than
    that spread;
  * velocity/state-input runs are listed but never recommended: their offline
    scores come largely from echoing the previous command (see policy.py);
  * frame-history runs also show their score with the history frozen to the
    current frame, the part that cannot come from reading motion.
The leaderboard picks the top vision-only runs for physical evaluation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_sweep(path: Path):
    runs = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        name, _, flags = line.partition(' ')
        runs.append((name, flags.strip()))
    names = [n for n, _ in runs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f"duplicate run names in {path}: {sorted(dupes)}")
    if not runs:
        raise SystemExit(f"no runs in {path}")
    return runs


def submit(args):
    sweep_file = Path(args.sweep_file).resolve()
    runs = read_sweep(sweep_file)
    out_dir = ROOT / 'results' / args.tag
    if out_dir.exists() and any(out_dir.glob('*.pt')) and not args.force:
        raise SystemExit(f"{out_dir} already has checkpoints; pick a new --tag or pass --force")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / 'slurm_outputs' / args.tag
    log_dir.mkdir(parents=True, exist_ok=True)
    # Freeze the sweep file next to its results, so the leaderboard always
    # knows exactly which flags made each checkpoint.
    frozen = out_dir / 'sweep.txt'
    frozen.write_text(sweep_file.read_text())
    cmd = ['sbatch', f'--array=0-{len(runs) - 1}%{args.max_gpus}',
           f'--job-name=sw-{args.tag}', f'--output={log_dir}/%a-%A.out',
           f'--export=ALL,SWEEP_FILE={frozen},SWEEP_TAG={args.tag}']
    if args.time:
        cmd.append(f'--time={args.time}')
    cmd.append(str(ROOT / 'sweep.slurm'))
    print(f"{len(runs)} runs, up to {args.max_gpus} at once:")
    for i, (name, flags) in enumerate(runs):
        print(f"  [{i:2d}] {name:16s} {flags}")
    print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())


def status(args):
    runs = read_sweep(ROOT / 'results' / args.tag / 'sweep.txt')
    q = subprocess.run(['squeue', '--me', '-h', '-r', '-o', '%K %T %M', '-n', f'sw-{args.tag}'],
                       capture_output=True, text=True).stdout.split('\n')
    queue = {int(p[0]): (p[1], p[2]) for p in (l.split() for l in q) if len(p) == 3 and p[0].isdigit()}
    log_dir = ROOT / 'slurm_outputs' / args.tag
    for i, (name, _) in enumerate(runs):
        logs = sorted(log_dir.glob(f'{i}-*.out'))
        last = ''
        if logs:
            lines = [l for l in logs[-1].read_text(errors='replace').splitlines()
                     if l.startswith('epoch') or 'Error' in l or 'Best epoch' in l]
            last = lines[-1][:90] if lines else '(starting)'
        state = queue.get(i, ('DONE' if (ROOT / 'results' / args.tag / f'{name}.pt').exists()
                              and 'Best epoch' in last else 'NOT RUNNING', ''))
        print(f"[{i:2d}] {name:16s} {state[0]:11s} {state[1]:>8s}  {last}")


def _load(pt: Path):
    import torch
    ck = torch.load(pt, map_location='cpu', weights_only=False)
    hist_path = pt.with_suffix('.history.json')
    hist = json.load(open(hist_path)) if hist_path.exists() else []
    m = ck['metrics']
    val_losses = [h['val_loss'] for h in hist]
    return {
        'name': pt.stem,
        'path': str(pt.relative_to(ROOT)),
        'macro_recall': m['macro_recall'],
        'accuracy': m['accuracy'],
        'still': m.get('macro_recall_still_history'),
        'recolored': m.get('macro_recall_recolored'),
        'best_epoch': m['epoch'],
        'epochs': len(hist),
        'vision_only': ck.get('state_input', 'none') == 'none',
        'per_class': m['per_class_recall'],
        'min_val_loss_epoch': 1 + min(range(len(val_losses)), key=val_losses.__getitem__) if hist else None,
        'final_val_loss_rise': (val_losses[-1] - min(val_losses)) if hist else None,
        'flags': ck['args'],
    }


def collect(args):
    out_dir = ROOT / 'results' / args.tag
    rows = [_load(p) for p in sorted(out_dir.glob('*.pt'))]
    if not rows:
        raise SystemExit(f"no checkpoints in {out_dir} yet")
    rows.sort(key=lambda r: -r['macro_recall'])
    seeds = [r['macro_recall'] for r in rows if r['name'].startswith('r18_s')]
    noise = (max(seeds) - min(seeds)) if len(seeds) >= 2 else None
    bar = max(seeds) if seeds else None

    lines = [f"# Sweep {args.tag}: {len(rows)} runs", ""]
    if noise is not None:
        lines += [f"Plain-recipe seeds (r18_s*): {min(seeds):.3f} - {max(seeds):.3f}; "
                  f"seed spread {noise:.3f}. A variant needs more than {bar:.3f} + "
                  f"{noise:.3f} = {bar + noise:.3f} to be clearly better than the recipe.", ""]
    lines += ["| rank | run | macro recall | recolored poles | accuracy | still-history | best epoch | "
              "val loss rise after min | inputs |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, r in enumerate(rows, 1):
        still = f"{r['still']:.3f}" if r['still'] is not None else ''
        rise = f"+{r['final_val_loss_rise']:.3f}" if r['final_val_loss_rise'] is not None else ''
        rec = f"{r['recolored']:.3f}" if r['recolored'] is not None else ''
        lines.append(f"| {k} | {r['name']} | {r['macro_recall']:.3f} | {rec} | {r['accuracy']:.3f} | "
                     f"{still} | {r['best_epoch']}/{r['epochs']} | {rise} | "
                     f"{'camera' if r['vision_only'] else 'camera + state'} |")

    vision = [r for r in rows if r['vision_only']]
    picks = vision[:args.top]
    lines += ["", f"## Fly these {len(picks)} (best vision-only)", ""]
    for r in picks:
        verdict = ''
        if noise is not None:
            verdict = (" - clearly above the seed spread" if r['macro_recall'] > bar + noise
                       else " - within seed noise of the plain recipe")
        lines.append(f"- `{r['path']}`: macro recall {r['macro_recall']:.3f}{verdict}")
    lines += ["", "Per-class recall (right, hover, left, fwd-right, forward, fwd-left):"]
    for r in picks:
        lines.append(f"- {r['name']}: " + " / ".join(f"{v:.2f}" for v in r['per_class']))

    text = "\n".join(lines) + "\n"
    (out_dir / 'leaderboard.md').write_text(text)
    json.dump({'rows': rows, 'picks': [r['path'] for r in picks], 'seed_spread': noise},
              open(out_dir / 'leaderboard.json', 'w'), indent=1)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('submit')
    s.add_argument('sweep_file')
    s.add_argument('--tag', required=True, help="name of this sweep: results/<tag>/")
    s.add_argument('--max-gpus', type=int, default=20)
    s.add_argument('--time', default=None, help="override the per-run time limit, e.g. 04:00:00")
    s.add_argument('--force', action='store_true')
    for name in ('status', 'collect'):
        c = sub.add_parser(name)
        c.add_argument('--tag', required=True)
        if name == 'collect':
            c.add_argument('--top', type=int, default=3)
    args = p.parse_args()
    {'submit': submit, 'status': status, 'collect': collect}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
