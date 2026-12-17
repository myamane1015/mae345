# Flight checkpoints

Which checkpoint is the one to fly, where it came from, and how it did. Add a
new entry at the top whenever the flight model changes; never edit a
checkpoint file in place.

## Color-robust candidate: `checkpoints/r18_polerecolor_s0.pt` (trained 2026-12-17, not flown yet)

```
python fly_policy.py --model checkpoints/r18_polerecolor_s0.pt
```

For courses whose poles are not blue or red. Same model and recipe as the
current flight checkpoint, plus pole recoloring: in half of the training
samples the poles, and only the poles, get a random new color.

| | |
| --- | --- |
| SHA-256 | `cd6f263d2f877b7c4fa529a23dc26a32bd5ec1586bb646e4d1367c766b39c988` |
| Model | ResNet-18 (ImageNet init, fine-tuned), camera only, action chunk 5, single frame |
| Data | 122 demos (`il_dataset/`: trials 1-131 minus 3 backward and 6 paused-heavy ones) |
| Pole masks | `polemask/`: Grounding DINO boxes -> SAM 2.1 masks, all 45,052 cached frames (SAM 3 is gated) |
| Validation | the same fixed 14 flights, scored as recorded and with every pole recolored |
| Recipe | sweep `sweeps/recolor.txt`, run `rc05_s0`: `--aug strong --pole-recolor 0.5 --seed 0`, 30 epochs, best epoch 14 |
| Offline | macro recall 0.511 as recorded, 0.511 with recolored poles, accuracy 0.701 |
| Flights | none yet |

Macro recall on the 14 validation flights (`recolor_eval.py` scores any checkpoint this way):

| model | as recorded | poles recolored |
| --- | --- | --- |
| `r18_polerecolor_s0.pt` (this one) | 0.511 | 0.511 |
| `r18_aug_s2.pt` (current flight model) | 0.527 | 0.500 |
| recolor 0.5, mean of 3 seeds | 0.494 | 0.485 |
| no recoloring, same 122 demos, mean of 3 seeds | 0.500 | 0.452 |
| 97 demos, standard augmentation (`r18_s2`) | 0.513 | 0.438 |

What this shows: recoloring removes most of the drop on recolored poles (0.048
-> 0.009 averaged over seeds) and costs nothing on the original colors. The
differences between single checkpoints are inside seed noise (about 0.05), so
this is a candidate until it has flown: fly it back to back with the current
model and compare with `./il.sh flights`.

To retrain: build masks with `polemask/` (16 GPU shards, then merge), then
`./il.sh train <tag> sweeps/recolor.txt`.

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
