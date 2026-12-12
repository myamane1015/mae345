"""
Ground test: does the policy SEE the pole? No drone connection, no flight.

    python pole_test.py                       # tests results/policy_ft_resnet18.pt
    python pole_test.py --model <ckpt.pt>

Carry the drone (powered on, feed locked) slowly toward a pole at hover
height. The window shows, live:
  * probability bars for all 6 actions (green = ensembled pick, white = raw)
  * RAW argmax vs ENSEMBLED choice -- if RAW flips to left/right near the pole
    but ENSEMBLED lags or stays forward, the smoothing is the problem;
    if RAW itself never leaves forward, the model doesn't see the pole.
Keys: q/ESC quit, r reset ensembler, s save a screenshot next to the script.
"""
import argparse, time
import cv2
import numpy as np
import torch

from policy import TemporalEnsembler, load_policy, load_frozen_encoder
from dataloader import preprocess_frame
import feat_cache

LABELS = ['slide R', 'stop', 'slide L', 'fwd-R', 'FWD', 'fwd-L']   # action_set order


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='results/policy_ft_resnet18.pt')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--ensemble-decay', type=float, default=0.1)
    args = p.parse_args()

    model, ckpt = load_policy(args.model, device=args.device)
    stats = ckpt['stats']
    action_set = [tuple(a) for a in stats['action_set']]
    frozen = ckpt.get('policy_type') == 'frozen'
    if ckpt.get('state_input', 'none') != 'none':
        raise SystemExit("ground test is for vision-only checkpoints")
    enc = in_size = None
    if frozen:
        enc, _, in_size = load_frozen_encoder(ckpt['model_config']['encoder'], args.device)
    ens = TemporalEnsembler(chunk=ckpt['chunk'], decay=args.ensemble_decay)
    print(f"{args.model}: chunk {ckpt['chunk']}, ensemble decay {args.ensemble_decay}")
    print("Carry the drone toward a pole. q=quit, r=reset ensembler, s=screenshot")

    cap = cv2.VideoCapture(args.camera)
    shot = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02); continue
        with torch.no_grad():
            if frozen:
                f = feat_cache.encode_frame(enc, in_size, frame, stats['crop_top'],
                                            tuple(stats['image_size']), args.device)
                probs = model(f).softmax(-1)[0].cpu().numpy()
            else:
                x = preprocess_frame(frame, stats['crop_top'],
                                     tuple(stats['image_size'])).to(args.device)
                probs = model(x).softmax(-1)[0].cpu().numpy()
        merged = ens.step(probs)
        raw0 = probs[0]
        i_raw, i_ens = int(raw0.argmax()), int(merged.argmax())

        canvas = np.zeros((frame.shape[0] + 180, frame.shape[1], 3), np.uint8)
        canvas[:frame.shape[0]] = frame
        ct = stats['crop_top']
        cv2.line(canvas, (0, ct), (frame.shape[1], ct), (0, 255, 255), 2)
        y0 = frame.shape[0] + 10
        for k in range(len(action_set)):
            y = y0 + 26 * k
            # white = raw step-0 prob, green = ensembled
            cv2.rectangle(canvas, (150, y + 4), (150 + int(300 * raw0[k]), y + 11),
                          (255, 255, 255), -1)
            cv2.rectangle(canvas, (150, y + 13), (150 + int(300 * merged[k]), y + 20),
                          (0, 220, 0), -1)
            color = (0, 220, 0) if k == i_ens else (255, 255, 255)
            tag = ('<RAW ' if k == i_raw else '     ') + ('<ENS' if k == i_ens else '')
            cv2.putText(canvas, f"{LABELS[k]:8s}", (10, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2 if k == i_ens else 1)
            cv2.putText(canvas, tag, (470, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 255), 1)
        cv2.imshow('pole test (q quit / r reset / s screenshot)', canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('r'):
            ens.reset()
        if key == ord('s'):
            shot += 1
            cv2.imwrite(f'pole_test_{shot:02d}.png', canvas)
            print(f"saved pole_test_{shot:02d}.png")
    cap.release()
    cv2.destroyAllWindows(); cv2.waitKey(1)


if __name__ == '__main__':
    main()
