# Flight checkpoints

Which checkpoint is the one to fly, where it came from, and how it did. Add a
new entry at the top whenever the flight model changes; never edit a
checkpoint file in place.

## Current: `checkpoints/r18_aug_s2.pt` (finalized 2026-12-12)

```
python fly_policy.py --model checkpoints/r18_aug_s2.pt
```

| | |
| --- | --- |
| SHA-256 | `5fd84f6552f1c2fa5fcf7f4357caf32f2992941eb1ecb29c7b60f2f0d344298d` |
| Model | ResNet-18 (ImageNet init, fine-tuned), camera only, action chunk 5, single frame |
| Data | 97 demos (`il_dataset/trial_01`-`trial_97`: 38 staff + 59 own) |
| Validation | fixed 14 flights: 4, 27, 29, 30, 32, 37, 41, 43, 44, 48, 52, 56, 60, 66 |
| Recipe | sweep `sweeps/data97.txt`, run `r18_aug_s2`: `--aug strong --seed 2`, 30 epochs, best epoch 20 |
| Offline | macro recall 0.526, accuracy 0.714 (previous flight model: 0.461 on the same 14 flights) |
| Flights | 9 flown (flights 25, 27-34): 8 reached the landing distance, 1 stalled; median 17.8 s |

To retrain it: `./il.sh train <tag> sweeps/data97.txt` with `il_dataset/` holding
trials 1-97 only. Other seeds of the same recipe scored 0.448-0.501, so expect
that spread, not 0.526 exactly.

Why this one: offline it is tied with the other 97-demo runs (seed noise is
about 0.08 on 14 validation flights), so it was chosen on flights. Training on
122 demos did not improve the offline score (0.485 average over 3 seeds).

## Previous: `results/policy_ft_resnet18.pt`

ResNet-18, standard augmentation, 68 demos, macro recall 0.461. Flew the
course on 2026-12-12 before the checkpoint was recorded per flight, so its
flight count is not known exactly (flights 2-21 include it).
