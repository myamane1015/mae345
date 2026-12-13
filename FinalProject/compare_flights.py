"""
Physical evaluation: every flight in flight_logs/, grouped by the checkpoint
that flew it, so candidate policies can be compared on the real course.

    python compare_flights.py                 # all flights
    python compare_flights.py --since 30      # only flight_30 onward (e.g. today's session)

How a flight is scored. The policy is only to blame for flights where the
policy actually flew: a flight that ended on video static, a stale camera or
0 steps is a hardware or operator stop and is listed but not counted.
  * reached   - landed by the distance rule (flew --land-x forward)
  * stalled   - hit the time limit short of the distance
  * aborted   - stopped by Ctrl-C / ESC mid-flight (you judged it unsafe)
Plus, over the counted flights: time to the distance, how often the policy
flipped straight from left to right (the pole-dithering failure) and how much
it moved sideways. Fly candidates back to back on the same layout and battery,
or these numbers compare the conditions instead of the policies.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HARDWARE = ('video static', 'stale camera')


def classify(log) -> str:
    reason, entries = log.get('end_reason', ''), log.get('entries', [])
    if not entries or reason.startswith(HARDWARE):
        return 'hardware'
    if reason.startswith('distance'):
        return 'reached'
    if reason == 'timeout':
        return 'stalled'
    return 'aborted'                    # ctrl-c, stop_event (ESC)


def flips(entries) -> int:
    side = [int(np.sign(e['action'][1])) for e in entries]
    return sum(1 for a, b in zip(side, side[1:]) if a * b == -1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('--logs', default='flight_logs')
    p.add_argument('--since', type=int, default=0, help="first flight number to include")
    args = p.parse_args()

    by_model = defaultdict(list)
    for d in sorted(Path(args.logs).glob('flight_*')):
        n = int(d.name.split('_')[1])
        f = d / 'flight_log.json'
        if n < args.since or not f.exists():
            continue
        log = json.load(open(f))
        by_model[log.get('model') or '(not recorded)'].append((n, log))
    if not by_model:
        raise SystemExit(f"no flight logs in {args.logs}")

    print(f"{'model':40s} {'flown':>5s} {'reached':>7s} {'stalled':>7s} {'aborted':>7s} "
          f"{'hw':>3s} {'time to goal':>12s} {'L<->R flips/s':>13s} {'max |y|':>7s}")
    for model, flights in sorted(by_model.items()):
        kinds = [classify(log) for _, log in flights]
        counted = [(n, log) for (n, log), k in zip(flights, kinds) if k != 'hardware']
        times = [log['entries'][-1]['t'] for (n, log), k in zip(flights, kinds) if k == 'reached']
        rate = [flips(log['entries']) / max(log['entries'][-1]['t'], 1e-6) for _, log in counted]
        lateral = [max(abs(e['position']['y'] - log['entries'][0]['position']['y'])
                       for e in log['entries']) for _, log in counted]
        print(f"{model[-40:]:40s} {len(counted):>5d} {kinds.count('reached'):>7d} "
              f"{kinds.count('stalled'):>7d} {kinds.count('aborted'):>7d} {kinds.count('hardware'):>3d} "
              f"{(f'{np.median(times):.1f} s' if times else '-'):>12s} "
              f"{(f'{np.mean(rate):.2f}' if rate else '-'):>13s} "
              f"{(f'{np.mean(lateral):.2f} m' if lateral else '-'):>7s}")
        print("    " + "  ".join(f"#{n}:{k}" for (n, _), k in zip(flights, kinds)))


if __name__ == '__main__':
    main()
