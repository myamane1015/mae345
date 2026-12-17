"""Per-frame binary masks of the obstacle poles in the IL image cache.

Pipeline (SAM 3 was not obtainable - facebook/sam3 is gated and the token is not
authorized - so this is the Grounding-DINO + SAM 2.1 fallback):

  1. upsample each 144x256 frame bicubically (default 4x -> 576x1024),
  2. Grounding DINO (text prompt) proposes boxes,
  3. geometric filters drop boxes that cannot be a pole,
  4. SAM 2.1 turns every surviving box into a mask,
  5. the union is area-downsampled back to 144x256 and bit-packed.

Sub-commands:
  pilot  - run on a small spread of frames, write contact sheets with boxes drawn
  shard  - process one contiguous shard of the cache (Slurm array task)
  merge  - verify every row is covered exactly once, write masks_packed.npy,
           meta.json and the qa/ contact sheets
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path.home() / "mae345_il" / "FinalProject"
CACHE = PROJECT / "cache_il" / "il_dataset_crop110_144x256"
OUT = PROJECT / "cache_il" / "il_dataset_crop110_144x256_polemask"
WORK = Path("/n/fs/omnidata/jb7936/mae345_polemask")
GDINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam2.1-hiera-large"
H, W = 144, 256


def load_cache():
    images = np.load(CACHE / "images.npy", mmap_mode="r")
    index = json.load(open(CACHE / "index.json"))
    assert images.shape == (len(index), H, W, 3), images.shape
    return images, index


def rows_by_trial(index):
    """trial number -> rows sorted by frame number."""
    by = {}
    for key, row in index.items():
        trial, frame = key.split("/")
        by.setdefault(int(trial), []).append((int(frame), row))
    return {t: [r for _, r in sorted(v)] for t, v in sorted(by.items())}


# --------------------------------------------------------------------------- model
BLUE_OFFSET = 6


def red_blue(rgb, cast=(0.0, 0.0)):
    """Per-pixel redness a* and blueness -b* in CIELAB (8-bit OpenCV units, 0 = neutral).

    The noodles are blue (b* << 0) or red / pink / orange (a* >> 0). Everything else in
    the room is neutral (net, walls, tape, metal bases), green-yellow (turf, lime wall:
    a* < 0, b* > 0) or dark olive (the drone's own propeller guards: b* > 0). Unlike HSV
    saturation these do not blow up on dark pixels, so they separate poles from guards.
    `cast` is the frame's global colour cast, subtracted from both.
    """
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 1] - 128 - cast[0], 128 - lab[..., 2] - cast[1]


def pole_chroma(rgb, cast=(0.0, 0.0)):
    """max(redness, blueness - BLUE_OFFSET). The net is knotted from bluish cord, so its
    seams and ropes read slightly blue; faded pink poles read only slightly red. Asking
    more of blueness than of redness keeps the faded pink poles and drops the net."""
    red, blue = red_blue(rgb, cast)
    return np.maximum(red, blue - BLUE_OFFSET)


def pole_coloured(red, blue, width):
    """Is a mask with these median redness / blueness values (cast-corrected) and this
    mean width (native px) coloured like a noodle? Thresholds were read off ~300 pilot
    frames: net seams and ropes measured red <= 4, blue <= 9, width <= 6; the weakest
    real poles were faded pink (red 7-10), washed-out blue (blue 8-11, but wide) and
    blue poles rendered teal by a hue shift (red about -10, blue 5-10)."""
    return bool(red >= 6 or blue >= 6 + BLUE_OFFSET
                or (blue >= 7 and width >= 8)
                or (blue >= 5 and red <= -5 and width >= 4))


def colour_cast(rgb):
    """Global colour cast of an analog frame, measured on its bright neutral surfaces
    (white walls / net); (0, 0) when there are too few of them."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    bright = lab[..., 0] >= 160
    if bright.mean() < 0.03:
        return 0.0, 0.0
    return float(np.median(lab[..., 1][bright])) - 128, 128 - float(np.median(lab[..., 2][bright]))


class PoleSegmenter:
    def __init__(self, prompt, box_thr, text_thr, up, max_w_frac, max_area_frac,
                 min_aspect, prop_chroma, grey_score, grey_width,
                 grey_light, sam_thr=0.0):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor, Sam2Model, Sam2Processor)
        self.torch = torch
        self.cfg = dict(prompt=prompt, box_thr=box_thr, text_thr=text_thr, up=up,
                        max_w_frac=max_w_frac, max_area_frac=max_area_frac,
                        min_aspect=min_aspect, prop_chroma=prop_chroma,
                        grey_score=grey_score, grey_width=grey_width, grey_light=grey_light,
                        sam_thr=sam_thr)
        self.dev = "cuda"
        self.gp = AutoProcessor.from_pretrained(GDINO_ID)
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(self.dev).eval()
        self.sp = Sam2Processor.from_pretrained(SAM_ID)
        self.sm = Sam2Model.from_pretrained(SAM_ID).to(self.dev).eval()

    def upsample(self, frame):
        u = self.cfg["up"]
        return cv2.resize(np.ascontiguousarray(frame), (W * u, H * u), interpolation=cv2.INTER_CUBIC)

    def detect(self, ups):
        """Grounding DINO on a batch of upsampled frames -> per-frame (boxes, scores)."""
        torch = self.torch
        inputs = self.gp(images=ups, text=[self.cfg["prompt"]] * len(ups), return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            out = self.gm(**inputs)
        res = self.gp.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.cfg["box_thr"],
            text_threshold=self.cfg["text_thr"],
            target_sizes=[u.shape[:2] for u in ups])
        return [(r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy()) for r in res]

    def keep(self, boxes):
        """Geometric plausibility of a pole box, in upsampled pixel units."""
        c = self.cfg
        u = c["up"]
        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]
        ok = bw <= c["max_w_frac"] * W * u
        ok &= bw * bh <= c["max_area_frac"] * W * u * H * u
        ok &= bh >= c["min_aspect"] * bw
        return ok

    def segment(self, up, boxes):
        """SAM 2.1 box prompts -> one mask per box [n,Hup,Wup] at upsampled resolution."""
        torch = self.torch
        inputs = self.sp(images=up, input_boxes=[boxes.tolist()], return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            out = self.sm(**inputs, multimask_output=False)
        m = self.sp.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"], binarize=False)[0]
        m = m.float().numpy().reshape(len(boxes), -1, up.shape[0], up.shape[1])[:, 0]
        m = m > self.cfg["sam_thr"]
        # a box prompt must not leak far outside its box (e.g. onto a neighbouring pole
        # or the net); clip each mask to its box grown by a small margin
        clipped = np.zeros_like(m)
        for k, b in enumerate(boxes):
            pad = 0.15 * (b[2] - b[0]) + 4
            x0, y0 = int(max(b[0] - pad, 0)), int(max(b[1] - pad, 0))
            x1, y1 = int(b[2] + pad) + 1, int(b[3] + pad) + 1
            clipped[k, y0:y1, x0:x1] = m[k, y0:y1, x0:x1]
        return clipped

    def mask_stats(self, m, red_up, blue_up, light_up):
        """Median redness / blueness / lightness and mean width (native px) of a mask."""
        if not m.any():
            return dict(red=0.0, blue=0.0, light=0.0, width=0.0)
        height = np.ptp(np.nonzero(m.any(1))[0]) + 1
        return dict(red=float(np.median(red_up[m])), blue=float(np.median(blue_up[m])),
                    light=float(np.median(light_up[m])), width=float(m.sum() / height / self.cfg["up"]))

    def color_proposals(self, frame, covered, cast):
        """Boxes (native px) of red/blue-chroma, vertically elongated blobs that the
        detector left uncovered. The poles are the only strongly coloured tall things in
        the room, so this recovers poles Grounding DINO misses (mostly ones cut by the
        frame edge or half hidden behind another pole)."""
        c = self.cfg
        cand = pole_chroma(cv2.GaussianBlur(np.ascontiguousarray(frame), (3, 3), 0), cast) >= c["prop_chroma"]
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        boxes = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if h < 14 or area < 40 or h < 1.8 * w or area < 0.45 * w * h:
                continue
            comp = lab == k
            if (comp & covered).sum() > 0.5 * area:
                continue
            boxes.append((x, y, x + w, y + h, comp))
        return boxes

    def __call__(self, frames):
        """frames uint8 [B,144,256,3] -> (masks bool [B,144,256], debug list)."""
        c = self.cfg
        u = c["up"]
        ups = [self.upsample(f) for f in frames]
        dets = self.detect(ups)
        masks = np.zeros((len(frames), H, W), bool)
        debug = []
        down = lambda big: cv2.resize(big.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
        for i, (frame, up, (boxes, scores)) in enumerate(zip(frames, ups, dets)):
            light_up = cv2.cvtColor(up, cv2.COLOR_RGB2LAB)[..., 0]
            cast = colour_cast(frame)
            red_up, blue_up = red_blue(up, cast)
            dbg = []
            # 1) detector boxes -> SAM masks, kept only if the masked pixels are coloured
            ok = self.keep(boxes) if len(boxes) else np.zeros(0, bool)
            for b, s in zip(boxes[~ok], scores[~ok]):
                dbg.append(dict(box=b, score=float(s), status="geom", src="det", red=0.0, blue=0.0, light=0.0, width=0.0))
            if ok.any():
                for b, s, m in zip(boxes[ok], scores[ok], self.segment(up, boxes[ok])):
                    st = self.mask_stats(m, red_up, blue_up, light_up)
                    if st["width"] < 1.5:
                        status = "colour"  # hairline masks are video glitches, not poles
                    elif pole_coloured(st["red"], st["blue"], st["width"]):
                        status = "ok"
                    elif (s >= 0.35 and st["width"] >= 5 and st["light"] >= 60
                          and np.hypot(st["red"], st["blue"]) >= 12):
                        # Analog hue errors repaint whole frames (red poles turn yellow-
                        # green, blue ones teal). A confident, wide, bright, clearly
                        # chromatic "pole" is a pole whatever hue it came out as; the
                        # guards are dark and the net seams thin and neutral.
                        status = "vivid"
                    elif s >= c["grey_score"] and st["width"] >= c["grey_width"] and st["light"] >= c["grey_light"]:
                        # Analog colour drop-outs turn whole frames grey; a pole is then
                        # colourless. Accept a colourless mask only when it cannot be what
                        # the colour test exists to reject: net seams/ropes (thin, weak
                        # score) and the propeller guards (dark, weak score).
                        status = "grey"
                    else:
                        status = "colour"
                    dbg.append(dict(box=b, score=float(s), status=status, src="det", **st))
                    if status in ("ok", "grey", "vivid"):
                        masks[i] |= down(m)
            # 2) colour blobs the detector did not explain -> SAM masks, kept only if the
            #    mask agrees with the blob (covers it, and does not balloon past it)
            props = self.color_proposals(frame, masks[i], cast) if c["prop_chroma"] > 0 else []
            if props:
                pb = np.array([p[:4] for p in props], np.float32) * u
                for (x0, y0, x1, y1, comp), b, m in zip(props, pb, self.segment(up, pb)):
                    ms = down(m)
                    st = self.mask_stats(m, red_up, blue_up, light_up)
                    agree = (ms & comp).sum() >= 0.6 * comp.sum() and ms.sum() <= 2.5 * comp.sum()
                    good = bool(agree and pole_coloured(st["red"], st["blue"], st["width"]))
                    dbg.append(dict(box=b, score=0.0, status="ok" if good else "prop_rej", src="color", **st))
                    if good:
                        masks[i] |= ms
            debug.append(dbg)
        return masks, debug


def add_model_args(p):
    p.add_argument("--prompt", default="pole. pool noodle.")
    p.add_argument("--box-thr", type=float, default=0.15)
    p.add_argument("--text-thr", type=float, default=0.25)
    p.add_argument("--up", type=int, default=4)
    p.add_argument("--max-w-frac", type=float, default=0.35)
    p.add_argument("--max-area-frac", type=float, default=0.30)
    p.add_argument("--min-aspect", type=float, default=1.2)
    p.add_argument("--prop-chroma", type=float, default=25.0, help="pole_chroma of colour proposals; 0 = off")
    p.add_argument("--grey-score", type=float, default=0.30, help="colourless masks: min detector score")
    p.add_argument("--grey-width", type=float, default=8.0, help="colourless masks: min mean width, native px")
    p.add_argument("--grey-light", type=float, default=70.0, help="colourless masks: min median L (0-255)")


def make_segmenter(a):
    return PoleSegmenter(a.prompt, a.box_thr, a.text_thr, a.up, a.max_w_frac,
                         a.max_area_frac, a.min_aspect, a.prop_chroma, a.grey_score,
                         a.grey_width, a.grey_light)


# ------------------------------------------------------------------ contact sheets
def tile(frame, mask, label, scale, debug=None, up=4):
    """image | overlay, both `scale`x nearest-upscaled, with a text label."""
    big = cv2.resize(np.ascontiguousarray(frame), (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    ov = big.copy()
    mb = cv2.resize(mask.astype(np.uint8), (W * scale, H * scale), interpolation=cv2.INTER_NEAREST).astype(bool)
    ov[mb] = (0.5 * ov[mb] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnts, -1, (255, 255, 255), 1)
    if debug is not None:
        s = scale / up
        for d in debug:
            if d["status"] == "geom":
                continue
            b = d["box"]
            col = {"ok": (0, 255, 255), "grey": (255, 255, 255), "vivid": (255, 255, 255), "colour": (255, 0, 0), "prop_rej": (255, 128, 0)}[d["status"]]
            if d["src"] == "color" and d["status"] == "ok":
                col = (0, 255, 0)
            p0, p1 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            cv2.rectangle(ov, p0, p1, col, 1)
            if d["status"] != "ok":
                cv2.putText(ov, f"{d['red']:.0f}/{d['blue']:.0f}/{d['width']:.0f}", (p0[0] + 2, p0[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    cv2.putText(big, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(big, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([big, ov], axis=1)


def write_sheet(path, tiles, cols=1, quality=85):
    rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(str(path), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])


def spread(lst, n):
    idx = np.unique(np.linspace(0, len(lst) - 1, n).round().astype(int))
    return [lst[i] for i in idx]


# ------------------------------------------------------------------------ commands
def cmd_pilot(a):
    images, index = load_cache()
    by = rows_by_trial(index)
    trials = [int(t) for t in a.trials.split(",")] if a.trials else spread(sorted(by), a.n_trials)
    seg = make_segmenter(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inv = {r: k for k, r in index.items()}
    for t in trials:
        rows = spread(by[t][a.skip:-5] if len(by[t]) > 40 else by[t], a.per_trial)
        frames = np.stack([images[r] for r in rows])
        masks, dbg = seg(frames)
        tiles = [tile(f, m, f"trial/frame {inv[r]} row {r}", a.scale, d, a.up)
                 for f, m, r, d in zip(frames, masks, rows, dbg)]
        write_sheet(out / f"trial{t:03d}.jpg", tiles, cols=a.cols)
        for r, d in zip(rows, dbg):
            print(inv[r], [(x["src"][0], x["status"], round(x["score"], 2), round(x["red"]), round(x["blue"]), round(x["width"], 1), round(x["light"])) for x in d], flush=True)
    json.dump(seg.cfg, open(out / "cfg.json", "w"))


def shard_path(i, n):
    return WORK / "shards" / f"shard_{i:03d}_of_{n:03d}.npz"


def cmd_shard(a):
    images, _ = load_cache()
    n = len(images)
    bounds = np.linspace(0, n, a.num_shards + 1).round().astype(int)
    lo, hi = int(bounds[a.shard]), int(bounds[a.shard + 1])
    path = shard_path(a.shard, a.num_shards)
    if path.exists():
        print("already done", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    seg = make_segmenter(a)
    packed = np.zeros((hi - lo, H, W // 8), np.uint8)
    nbox = np.zeros(hi - lo, np.uint8)
    maxscore = np.zeros(hi - lo, np.float32)
    t0 = time.time()
    for s in range(lo, hi, a.batch):
        e = min(s + a.batch, hi)
        masks, dbg = seg(np.asarray(images[s:e]))
        packed[s - lo:e - lo] = np.packbits(masks, axis=2)
        for j, d in enumerate(dbg):
            good = [x for x in d if x["status"] in ("ok", "grey", "vivid")]
            nbox[s - lo + j] = min(len(good), 255)
            maxscore[s - lo + j] = max([x["score"] for x in good], default=0.0)
        if (s - lo) // a.batch % 25 == 0:
            print(f"{e - lo}/{hi - lo} rows, {(e - lo) / (time.time() - t0):.1f} fps", flush=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, lo=lo, hi=hi, packed=packed, nbox=nbox, maxscore=maxscore, cfg=json.dumps(seg.cfg))
    os.replace(tmp, path)
    print("wrote", path, f"{time.time() - t0:.0f}s")


def cmd_merge(a):
    images, index = load_cache()
    n = len(images)
    covered = np.zeros(n, np.int32)
    packed = np.zeros((n, H, W // 8), np.uint8)
    nbox = np.zeros(n, np.uint8)
    cfgs = set()
    for i in range(a.num_shards):
        z = np.load(shard_path(i, a.num_shards))
        lo, hi = int(z["lo"]), int(z["hi"])
        assert z["packed"].shape == (hi - lo, H, W // 8), (i, z["packed"].shape)
        covered[lo:hi] += 1
        packed[lo:hi] = z["packed"]
        nbox[lo:hi] = z["nbox"]
        cfgs.add(str(z["cfg"]))
    assert (covered == 1).all(), f"coverage broken: {np.bincount(covered)}"
    assert len(cfgs) == 1, cfgs
    cfg = json.loads(cfgs.pop())
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "masks_packed.tmp.npy"
    np.save(tmp, packed)
    os.replace(tmp, OUT / "masks_packed.npy")

    # per-frame pole fraction straight from the packed bits
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    frac = popcount[packed].reshape(n, -1).sum(1) / (H * W)
    by = rows_by_trial(index)
    per_trial = {str(t): {"frames": len(r), "pole_pixel_fraction": float(frac[r].mean()),
                          "frames_with_pole_fraction": float((frac[r] > 0).mean())}
                 for t, r in by.items()}
    meta = {
        "method": "Grounding DINO boxes -> SAM 2.1 box-prompted masks (SAM 3 fallback: facebook/sam3 is gated and the HF token was not authorized)",
        "detector_model_id": GDINO_ID, "segmenter_model_id": SAM_ID,
        "prompt": cfg["prompt"], "score_threshold": cfg["box_thr"], "text_threshold": cfg["text_thr"],
        "upsample_factor": cfg["up"], "upsample_interpolation": "bicubic",
        "box_filters": {k: cfg[k] for k in ("max_w_frac", "max_area_frac", "min_aspect")},
        "mask_colour_rule": "per SAM mask, medians of cast-corrected redness r=a*-128 and blueness b=128-b* (8-bit OpenCV CIELAB), mean width w in native px; keep if r>=6 or b>=12 or (b>=7 and w>=8) or (b>=5 and r<=-5 and w>=4)",
        "color_proposal_pole_chroma": cfg["prop_chroma"],
        "min_mask_mean_width_px": 1.5,
        "hue_shift_exception": "a colour-rejected mask is kept if score>=0.35, w>=5, median L>=60 and hypot(r,b)>=12",
        "colourless_mask_exception": {k: cfg[k] for k in ("grey_score", "grey_width", "grey_light")},
        "pole_chroma": "max(r, b-6), frame colour cast (median over pixels with L>=160) subtracted",
        "color_proposals": "red/blue-chroma tall blobs not covered by detector masks are also box-prompted to SAM 2.1; kept if the mask agrees with the blob",
        "mask_downsample": "area average > 0.5",
        "format": "masks_packed.npy uint8 [N,144,32] = np.packbits(mask[N,144,256], axis=2); row i <-> images.npy row i; 1 = pole pixel",
        "num_rows": n, "rows_covered": int((covered == 1).sum()),
        "frames_with_any_pole_fraction": float((frac > 0).mean()),
        "mean_pole_pixel_fraction": float(frac.mean()),
        "per_trial": per_trial,
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "per_trial"}, indent=1))

    # QA sheets: 40 trials (all-range spread, biased to include the newest), 6 frames each
    qa = OUT / "qa"
    qa.mkdir(exist_ok=True)
    for f in qa.glob("*.jpg"):
        f.unlink()
    trials = sorted(by)
    new = [t for t in trials if t >= 69]
    old = [t for t in trials if t < 69]
    chosen = sorted(set(spread(old, 16) + spread(new, 24)))
    inv = {r: k for k, r in index.items()}
    rng = np.random.default_rng(0)
    for t in chosen:
        rows = sorted(rng.choice(by[t], size=min(8, len(by[t])), replace=False).tolist())
        tiles = [tile(images[r], np.unpackbits(packed[r], axis=1).astype(bool), f"{inv[r]} row {r}", 2)
                 for r in rows]
        write_sheet(qa / f"trial{t:03d}.jpg", tiles, cols=2, quality=80)
    print("qa sheets:", len(chosen), "trials", chosen)
    worst = sorted(per_trial.items(), key=lambda kv: kv[1]["frames_with_pole_fraction"])[:10]
    print("lowest detection-rate trials:", [(k, round(v["frames_with_pole_fraction"], 3)) for k, v in worst])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    add_model_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--trials", default="")
    p.add_argument("--n-trials", type=int, default=15)
    p.add_argument("--per-trial", type=int, default=4)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--cols", type=int, default=1)
    p.add_argument("--skip", type=int, default=5, help="first frame of each trial to sample from")
    p = sub.add_parser("shard")
    add_model_args(p)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p = sub.add_parser("merge")
    p.add_argument("--num-shards", type=int, required=True)
    a = ap.parse_args()
    {"pilot": cmd_pilot, "shard": cmd_shard, "merge": cmd_merge}[a.cmd](a)
