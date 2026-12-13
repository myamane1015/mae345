"""
Fly the trained imitation-learning policy on the Crazyflie.

    conda activate mae345-il        # has both cflib and torch
    python fly_policy.py --group <radio channel> --camera <receiver index>
    python fly_policy.py --estimator-check     # no flight: does the estimator settle?

Follows the structure of keyboard_control_IL.py (connect, arm, PID setup,
take off, 20 Hz command loop, land), with the network in place of the
keyboard. Safety, in order of reach:
  * ESC or Ctrl-C at any moment -> immediate mc.land() and disarm
  * the loop lands by itself once the position estimate shows the drone has
    flown --land-x meters forward (default: the demos' mean forward distance,
    since no demo ever shows a landing)
  * a hard --max-seconds time limit on the whole flight
  * a stale-frame guard: if the camera feed stops, the drone lands

The policy side mirrors training exactly:
  * preprocess_frame() with the crop/image size saved in the checkpoint
  * TemporalEnsembler averages the chunk predictions over time (probs, then
    argmax -- see policy.py for why probabilities and not velocities)
  * the argmax index picks an action from the checkpoint's action_set
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
import torch

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig
from cflib.positioning.motion_commander import MotionCommander

from dataloader import preprocess_frame, mean_forward_distance
import feat_cache
from policy import (FrameHistory, TemporalEnsembler, grouped_decision, load_frozen_encoder,
                    load_policy)

try:
    from pynput import keyboard
except ImportError:
    keyboard = None

logging.basicConfig(level=logging.ERROR)

RECEIVER_FRAME_SIZE = (640, 480)
CONTROL_RATE_HZ = 20
TAKEOFF_HEIGHT = 0.5
VELOCITY = 0.2


# --- estimator / PID setup, same as keyboard_control_IL.py and the labs ----
EST_AXES = (('x', 'kalman.varPX'), ('y', 'kalman.varPY'), ('z', 'kalman.varPZ'))
EST_PERIOD_MS = 500
EST_WINDOW = 10          # variance samples -> a 5 s window
EST_TOLERANCE = 0.001    # each axis' variance must move less than this over the window
EST_HINT_EVERY_S = 15.0  # a healthy drone settles in ~5 s; past this, say what to check
DRIFT_WARN_M = 0.3       # position estimate moving this far during takeoff + hover is not normal
TAKEOFF_MIN_FRACTION = 0.5  # below this fraction of TAKEOFF_HEIGHT after the hover = never took off
# Shown next to the variances when this firmware logs them (23 of the 26 bytes
# one log packet can carry).
EST_DIAG_VARS = ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
                 'stabilizer.roll', 'stabilizer.pitch', 'range.zrange', 'motion.squal')


class EstimatorMonitor:
    """The labs' convergence rule - every axis' Kalman position variance has
    stopped moving over the last EST_WINDOW samples - kept as plain data, so the
    wait loop can show which axis is holding things up."""

    def __init__(self):
        self.hist = {axis: [] for axis, _ in EST_AXES}

    def update(self, sample: dict) -> dict:
        """Feed one variance sample. Returns each axis' spread (max - min) over
        the window, or None while the window is still filling."""
        spreads = {}
        for axis, key in EST_AXES:
            h = self.hist[axis]
            h.append(float(sample[key]))
            del h[:-EST_WINDOW]
            spreads[axis] = max(h) - min(h) if len(h) == EST_WINDOW else None
        return spreads

    @staticmethod
    def unsettled(spreads: dict) -> list:
        """Axes that keep the estimator from counting as converged (NaN included)."""
        return [a for a, s in spreads.items() if s is None or not s < EST_TOLERANCE]


def estimator_status(elapsed: float, sample: dict, spreads: dict, diag: dict) -> str:
    """One line: per axis the variance and how far it moved over the window
    ('!' = still moving), then where the drone thinks it is and what the Flow
    deck sees."""
    parts = []
    for axis, key in EST_AXES:
        s = spreads[axis]
        moved = '  ...  ' if s is None else f"{s:.5f}"
        mark = '!' if s is None or not s < EST_TOLERANCE else ' '
        parts.append(f"{axis} {float(sample[key]):.5f}/{moved}{mark}")
    line = f"  [estimator] t+{elapsed:5.1f}s  " + "  ".join(parts)
    if all(k in diag for k in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z')):
        line += (f" | pos {diag['stateEstimate.x']:+.2f} {diag['stateEstimate.y']:+.2f} "
                 f"{diag['stateEstimate.z']:+.2f} m")
    if 'stabilizer.roll' in diag and 'stabilizer.pitch' in diag:
        line += f" | tilt {diag['stabilizer.roll']:+.1f} {diag['stabilizer.pitch']:+.1f} deg"
    if 'range.zrange' in diag:
        line += f" | floor {diag['range.zrange']:.0f} mm"
    if 'motion.squal' in diag:
        line += f" | flow quality {diag['motion.squal']:.0f}"
    return line


def estimator_hint(elapsed: float, unsettled: list, diag: dict, deck: str) -> str:
    tilt = ''
    if 'stabilizer.roll' in diag and 'stabilizer.pitch' in diag:
        tilt = (f" (tilt now: roll {diag['stabilizer.roll']:+.1f}, "
                f"pitch {diag['stabilizer.pitch']:+.1f} deg)")
    return "\n".join([
        f"  [estimator] not settled after {elapsed:.0f} s (still moving: "
        f"{', '.join(unsettled)}). Not armed yet; Ctrl-C aborts. Check, most likely first:",
        f"      - the drone is flat, still and hands-off{tilt}",
        "      - the Flow deck has a clear view of the floor: turf blades or dirt on",
        "        its lens blind it, so take off from the flat pad",
        f"      - the Flow deck is seated (deck: {deck}); if not detected, reseat it",
        "        and power-cycle the drone",
        "      - power-cycle the drone on the pad, then rerun",
    ])


def flow_deck_state(scf) -> str:
    """'detected', 'NOT detected' or 'unknown', from the deck-detection params."""
    found = None
    for name in ('deck.bcFlow2', 'deck.bcFlow'):
        try:
            if scf.cf.param.toc.get_element_by_complete_name(name) is None:
                continue
            found = bool(found) or int(scf.cf.param.get_value(name)) == 1
        except Exception:
            pass
    return 'unknown' if found is None else ('detected' if found else 'NOT detected')


def monitor_estimator(scf, until_settled: bool = True, seconds: float | None = None):
    """Print the estimator's state once a second. With until_settled, return as
    soon as the labs' convergence rule holds (the pre-flight wait); otherwise
    keep printing for `seconds` (the --estimator-check watch)."""
    from cflib.crazyflie.syncLogger import SyncLogger
    var_config = LogConfig(name='Kalman Variance', period_in_ms=EST_PERIOD_MS)
    for _, key in EST_AXES:
        var_config.add_variable(key, 'float')
    configs = [var_config]
    toc = scf.cf.log.toc
    diag_vars = [v for v in EST_DIAG_VARS if toc.get_element_by_complete_name(v) is not None]
    if diag_vars:
        diag_config = LogConfig(name='Estimator Diag', period_in_ms=EST_PERIOD_MS)
        for v in diag_vars:
            diag_config.add_variable(v)
        configs.append(diag_config)

    monitor, diag = EstimatorMonitor(), {}
    t0, next_hint, n = time.time(), EST_HINT_EVERY_S, 0
    with SyncLogger(scf, configs) as logger:
        for _, data, config in logger:
            if config is not var_config:
                diag = data
                continue
            n += 1
            elapsed = time.time() - t0
            spreads = monitor.update(data)
            unsettled = monitor.unsettled(spreads)
            done = (not unsettled) if until_settled else (elapsed >= seconds)
            if done or n % 2 == 0:
                print(estimator_status(elapsed, data, spreads, diag))
            if done:
                return
            if unsettled and elapsed >= next_hint:
                next_hint += EST_HINT_EVERY_S
                print(estimator_hint(elapsed, unsettled, diag, flow_deck_state(scf)))
    # The logger only stops by itself when the radio link drops.
    raise SystemExit("Radio link to the drone dropped while waiting for the estimator; "
                     "not flying. Check the drone's battery and power, then rerun.")


def wait_for_position_estimator(scf):
    print('Waiting for estimator to find position...')
    print(f"  [estimator] Flow deck: {flow_deck_state(scf)}. Per axis: variance / its change "
          f"over the last {EST_WINDOW * EST_PERIOD_MS / 1000:.0f} s; "
          f"'!' = still moving (needs < {EST_TOLERANCE})")
    monitor_estimator(scf, until_settled=True)


def estimator_check(uri: str, seconds: float = 15.0):
    """Connect, reset the estimator exactly as a flight does, then keep printing
    its readings. Never arms: use it to see whether the estimator settles and
    stays put with the drone sitting on its takeoff spot."""
    cflib.crtp.init_drivers(enable_debug_driver=False)
    print(f"Connecting to {uri} ...")
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        set_pid_controller(scf)
        print(f"Battery: {read_vbat(scf):.2f} V")
        print(f"Settled. Watching for {seconds:.0f} s more (drone stays disarmed): the "
              "position should hold still.")
        monitor_estimator(scf, until_settled=False, seconds=seconds)
    print("Estimator check done.")


def read_vbat(scf) -> float:
    """One battery-voltage sample. The 5.8G camera TX shares this battery:
    a tired pack sags under motor load and the video link browns out into
    static (seen as: camera check OK on the ground, static once flying)."""
    from cflib.crazyflie.syncLogger import SyncLogger
    lc = LogConfig(name='Battery', period_in_ms=100)
    lc.add_variable('pm.vbat', 'float')
    with SyncLogger(scf, lc) as logger:
        for entry in logger:
            return float(entry[1]['pm.vbat'])
    return float('nan')


def supervisor_problem(cf) -> str | None:
    """Why the firmware supervisor will refuse to fly, or None if it will.
    It ignores setpoints silently when it refuses, so without this check a
    flight "takes off" and then runs its whole loop with the drone sitting on
    the floor. A crashed state is cleared by a recovery request; a locked one
    (entered after a tumble or hard crash) only by a power cycle."""
    sup = cf.supervisor
    if sup.is_crashed:
        print("Supervisor reports a crash from an earlier flight: sending crash recovery")
        sup.send_crash_recovery_request()
        time.sleep(0.5)
    states = sup.read_state_list()
    print(f"Supervisor: {', '.join(states) or '(no flags)'}")
    if 'Is locked' in states:
        return ("the drone is LOCKED: it tumbled or crashed on an earlier flight and has not "
                "been power-cycled since. Power-cycle it on the pad and rerun.")
    if 'Is tumbled' in states:
        return "the drone reads as tumbled: set it flat on the pad."
    if 'Is crashed' in states:
        return "crash recovery did not clear the crashed state: power-cycle the drone."
    return None


def set_pid_controller(scf):
    print('Initializing PID controller')
    scf.cf.param.set_value('stabilizer.controller', '1')
    scf.cf.param.set_value('kalman.resetEstimation', '1')
    time.sleep(0.1)
    scf.cf.param.set_value('kalman.resetEstimation', '0')
    wait_for_position_estimator(scf)
    time.sleep(0.1)
    print('Estimator converged')


class FlightLogger:
    """Records everything the policy saw and thought, for post-flight debugging:
    flight_logs/flight_XX/{images/*.jpg, flight_log.json, review.mp4}.
    Frames are written by a background thread so the 20 Hz loop never waits."""

    def __init__(self, root='flight_logs'):
        import queue
        from threading import Thread
        self.dir = None
        self.model_path = None
        root = Path(root)
        root.mkdir(exist_ok=True)
        n = 1 + max([int(d.name.split('_')[1]) for d in root.glob('flight_*')] or [0])
        self.dir = root / f"flight_{n:02d}"
        (self.dir / 'images').mkdir(parents=True)
        self.entries = []
        self.q = queue.Queue(maxsize=200)
        self.writer = Thread(target=self._write_loop, daemon=True)
        self.writer.start()
        print(f"Logging this flight to {self.dir}")

    def _write_loop(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            path, frame = item
            cv2.imwrite(str(path), frame)

    def log(self, frame, position, velocity, probs, merged, action, infer_ms, t):
        i = len(self.entries)
        img = f"images/frame_{i:06d}.jpg"
        try:
            self.q.put_nowait((self.dir / img, frame.copy()))
        except Exception:
            img = None                          # writer behind; keep the numbers anyway
        self.entries.append({
            't': t, 'image': img,
            'position': dict(position), 'velocity': dict(velocity),
            'probs_raw': np.asarray(probs)[0].round(4).tolist(),
            'probs_ensembled': np.asarray(merged).round(4).tolist(),
            'action': list(action), 'infer_ms': round(infer_ms, 1),
        })

    def close(self, action_set, reason=''):
        import json
        self.q.put(None)
        self.writer.join(timeout=10)
        json.dump({'action_set': [list(a) for a in action_set],
                   'end_reason': reason, 'model': self.model_path, 'entries': self.entries},
                  open(self.dir / 'flight_log.json', 'w'))
        self._render(action_set)
        print(f"Flight log saved: {self.dir} ({len(self.entries)} steps, "
              f"end: {reason}). Review: open {self.dir / 'review.mp4'}")

    def _render(self, action_set):
        labels = ['slide R', 'stop', 'slide L', 'fwd-R', 'FWD', 'fwd-L'][:len(action_set)]
        vw = None
        for e in self.entries:
            if e['image'] is None:
                continue
            frame = cv2.imread(str(self.dir / e['image']))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if vw is None:
                vw = cv2.VideoWriter(str(self.dir / 'review.mp4'),
                                     cv2.VideoWriter_fourcc(*'mp4v'), 20, (w, h + 170))
            canvas = np.zeros((h + 170, w, 3), np.uint8)
            canvas[:h] = frame
            raw, ens = e['probs_raw'], e['probs_ensembled']
            i_ens = int(np.argmax(ens))
            for k in range(len(action_set)):
                y = h + 8 + 26 * k
                cv2.rectangle(canvas, (130, y + 4), (130 + int(260 * raw[k]), y + 10),
                              (255, 255, 255), -1)
                cv2.rectangle(canvas, (130, y + 12), (130 + int(260 * ens[k]), y + 18),
                              (0, 220, 0), -1)
                cv2.putText(canvas, labels[k], (8, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 220, 0) if k == i_ens else (255, 255, 255),
                            2 if k == i_ens else 1)
            p, v = e['position'], e['velocity']
            cv2.putText(canvas, f"t={e['t']:5.1f}s x={p['x']:+.2f} y={p['y']:+.2f} "
                                f"vx={v['vx']:+.2f} vy={v['vy']:+.2f} {e['infer_ms']}ms",
                        (410, h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            vw.write(canvas)
        if vw is not None:
            vw.release()


class PolicyFlight:
    def __init__(self, args):
        self.args = args
        if args.device == 'auto':
            # fine-tuned ResNet18 fits the 50 ms budget on CPU (~17 ms); the
            # frozen DINOv2 path does not (~42 ms + head), so prefer MPS.
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        else:
            device = args.device
        self.device = device
        self.model, ckpt = load_policy(args.model, device=device)
        self.frozen = ckpt.get('policy_type') == 'frozen'
        if self.frozen:
            name = ckpt['model_config']['encoder']
            print(f"Frozen-encoder checkpoint: loading {name} ...")
            self.encoder, _, self.enc_in_size = load_frozen_encoder(name, device)
        self.stats = ckpt['stats']
        self.action_set = [tuple(a) for a in self.stats['action_set']]
        # State input: 'vel' feeds the drone's body velocities (vx, vy, vz),
        # normalized exactly as in training (the full 9-dim stats are saved
        # with the model; vx,vy,vz are STATE_KEYS indices 3:6).
        self.state_input = ckpt.get('state_input', 'none')
        if self.state_input not in ('none', 'vel'):
            raise SystemExit(f"checkpoint wants state_input={self.state_input!r}; "
                             f"fly_policy.py supports 'none' and 'vel'")
        if self.state_input == 'vel':
            ss = ckpt['stats']['state_stats']
            self.vel_mean = ss['mean'][3:6].cpu().clone()   # math happens on CPU
            self.vel_std = ss['std'][3:6].cpu().clone()
        self.ensembler = TemporalEnsembler(chunk=ckpt['chunk'], decay=args.ensemble_decay)
        # Frame history, as trained: the current frame plus the ones nearest
        # dt, 2*dt, ... seconds ago. Checkpoints without it see one frame.
        history = ckpt.get('history') or {'frames': 1, 'dt': 0.0}
        if history['frames'] > 1 and self.frozen:
            raise SystemExit("frame history is only implemented for fine-tuned checkpoints")
        self.frames = FrameHistory(history['frames'], history['dt'])
        if history['frames'] > 1:
            print(f"Frame history: {history['frames']} frames, {history['dt']:.2f} s apart")
        arch = ckpt['model_config'].get('backbone') or ckpt['model_config'].get('encoder')
        print(f"Policy: {arch} ({ckpt.get('policy_type', 'finetuned')}) on {device}, chunk {ckpt['chunk']}, "
              f"crop {self.stats['crop_top']}, actions {self.action_set}")
        print(f"Trained metrics: macro recall {ckpt['metrics']['macro_recall']:.3f}, "
              f"accuracy {ckpt['metrics']['accuracy']:.3f} (epoch {ckpt['metrics']['epoch']})")

        self.stop_event = Event()   # set from anywhere -> land now
        self.pending_log = None     # (FlightLogger, end reason), closed after landing
        self.position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.velocity = {'vx': 0.0, 'vy': 0.0, 'vz': 0.0}

        if args.dry_run:
            self.cap = None
            return
        self.cap = cv2.VideoCapture(args.camera)
        if not self.cap.isOpened():
            raise SystemExit(f"camera index {args.camera} did not open; check camera_test.ipynb")
        ret, frame = self.cap.read()
        if not ret or frame.shape[:2] != RECEIVER_FRAME_SIZE[::-1]:
            raise SystemExit(f"camera {args.camera} gave "
                             f"{None if not ret else frame.shape[:2][::-1]}, expected "
                             f"{RECEIVER_FRAME_SIZE}; is this the Skydroid receiver's index?")
        print(f"Camera {args.camera} OK ({frame.shape[1]}x{frame.shape[0]})")

    # ---------------------------------------------------------------- flight
    def run(self):
        # Start the ESC listener before any OpenCV window: starting pynput
        # after cv2 has touched AppKit can SIGTRAP the process on macOS.
        listener = None if self.args.no_esc else self._start_esc_listener()
        if not self.args.skip_camera_check:
            if not self.camera_check():
                print("Aborted at camera check.")
                self.cap.release()
                if listener is not None:
                    listener.stop()
                return
        # Watch the video signal through every pre-flight phase so we learn
        # exactly which event kills the link (connect? arm? spin-up? climb?).
        self.phase = 'post-check'
        watch_stop = Event()
        def watch():
            prev, state, t0 = None, 'LIVE', time.time()
            while not watch_stop.is_set():
                ret, fr = self.cap.read()
                if not ret or fr is None:
                    continue
                g = self.gray(fr)
                now = 'STATIC' if self.is_static(fr, prev) else 'LIVE'
                prev = g
                if now != state:
                    print(f"  [signal] {state} -> {now} at t+{time.time()-t0:.1f}s "
                          f"(phase: {self.phase})")
                    state = now
        watcher = Thread(target=watch, daemon=True)
        watcher.start()

        cflib.crtp.init_drivers(enable_debug_driver=False)
        uri = self.args.uri
        print(f"Connecting to {uri} ...")
        with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
            self.phase = 'connected/PID-setup'
            set_pid_controller(scf)
            self._start_state_log(scf)
            mc = MotionCommander(scf, default_height=TAKEOFF_HEIGHT)
            cf = scf.cf
            try:
                self.phase = 'reading battery'
                vbat = read_vbat(scf)
                print(f"Battery: {vbat:.2f} V")
                if vbat < 3.85:
                    print("WARNING: battery is low -- the camera transmitter is "
                          "likely to brown out into static under motor load. "
                          "Swap to a fresh battery for a usable flight.")
                if self._takeoff(cf, mc):
                    self.phase = 'FLYING'
                    watch_stop.set()         # control loop takes over the camera
                    time.sleep(0.1)
                    self.control_loop(mc)
            finally:
                watch_stop.set()
                print("Landing...")
                try:
                    mc.land()
                except Exception as e:
                    print(f"land() failed ({e}); sending stop setpoint")
                    cf.commander.send_stop_setpoint()
                cf.supervisor.send_arming_request(False)
                if listener is not None:
                    listener.stop()
                # Only now, with the drone down: writing the log and rendering
                # the review video takes seconds, and until mc.land() the
                # MotionCommander keeps replaying the last velocity command.
                if self.pending_log is not None:
                    self.pending_log[0].close(self.action_set, self.pending_log[1])
        self.cap.release()
        print("Done.")

    def _takeoff(self, cf, mc) -> bool:
        """Arm, take off and hover, verifying each step actually happened.
        False (after saying why) means do not start the policy loop."""
        problem = supervisor_problem(cf)
        if problem:
            print(f"ABORT before arming: {problem}")
            return False
        print("Arming...")
        self.phase = 'ARMING (motors idle)'
        cf.supervisor.send_arming_request(True)
        time.sleep(1.0)
        # ESC/Ctrl-C pressed before takeoff means "don't fly", not "fly, then land".
        if self.stop_event.is_set():
            print("ESC pressed before takeoff -> not taking off")
            return False
        if not cf.supervisor.is_armed:
            print("ABORT: the drone refused to arm (supervisor: "
                  f"{', '.join(cf.supervisor.read_state_list()) or 'no flags'}). "
                  "Power-cycle it on the pad and rerun.")
            return False
        print("Taking off...")
        self.phase = 'TAKEOFF (motors spinning)'
        mc.take_off(TAKEOFF_HEIGHT, velocity=VELOCITY)
        self.phase = 'HOVER'
        print("Hovering 3 s to stabilize PID...")
        if self.stop_event.wait(3.0):          # ESC during the hover lands at once
            print("ESC during hover -> landing")
            return False
        # The estimator was reset to the origin on the ground, so anything
        # beyond a few cm here is drift (real, or the estimator's).
        p = self.position
        print(f"Position estimate after takeoff + hover: x {p['x']:+.2f}, "
              f"y {p['y']:+.2f}, z {p['z']:.2f} m")
        if p['z'] < TAKEOFF_MIN_FRACTION * TAKEOFF_HEIGHT:
            print(f"ABORT: still on the ground after takeoff (z {p['z']:.2f} m, expected "
                  f"~{TAKEOFF_HEIGHT} m; supervisor: "
                  f"{', '.join(cf.supervisor.read_state_list()) or 'no flags'}). "
                  "Power-cycle the drone on the pad and rerun.")
            return False
        if max(abs(p['x']), abs(p['y'])) > DRIFT_WARN_M:
            print(f"WARNING: the estimate moved more than {DRIFT_WARN_M} m before "
                  "the policy took over - the Flow deck is not tracking the floor "
                  "well; expect a skewed flight.")
        return True

    def control_loop(self, mc):
        dt = 1.0 / CONTROL_RATE_HZ
        land_x = self.args.land_x
        x0 = self.position['x']
        print(f"Flying. Landing at x - x0 >= {land_x:.2f} m, "
              f"or after {self.args.max_seconds:.0f} s, or on ESC/Ctrl-C.")
        self.ensembler.reset()
        self.frames.reset()       # no frames from before this point (camera check, hover)
        logger = None if self.args.no_log else FlightLogger()
        if logger is not None:
            logger.model_path = str(self.args.model)   # which checkpoint flew this
        end_reason = 'stop_event'
        t_start = time.time()
        last_frame_t = time.time()
        prev_gray, static_run = None, 0
        try:
            while not self.stop_event.is_set():
                t_loop = time.time()
                if t_loop - t_start > self.args.max_seconds:
                    end_reason = 'timeout'; print("Time limit reached -> landing"); break
                flown = self.position['x'] - x0
                if flown >= land_x:
                    end_reason = f'distance {flown:.2f}m'
                    print(f"Flew {flown:.2f} m forward -> landing"); break

                # Drain buffered frames so the net sees the newest one, not a queue.
                ret, frame = self.cap.read()
                while True:
                    ret2, newer = self.cap.read()
                    if not ret2:
                        break
                    ret, frame = ret2, newer
                    if time.time() - t_loop > 0.5 * dt:
                        break
                if not ret or frame is None:
                    if time.time() - last_frame_t > self.args.frame_timeout:
                        end_reason = 'stale camera'
                        print("Camera feed stale -> landing"); break
                    time.sleep(0.005)
                    continue
                last_frame_t = time.time()
                static_run = static_run + 1 if self.is_static(frame, prev_gray) else 0
                prev_gray = self.gray(frame)
                if static_run >= 8:                 # ~0.5 s of pure static
                    end_reason = 'video static (no signal)'
                    print("Video is STATIC (receiver lost lock) -> landing"); break

                t_inf = time.time()
                probs = self.predict(frame)                        # [chunk, A]
                merged = self.ensembler.step(probs)
                if self.args.decision == 'grouped':
                    action = self.action_set[grouped_decision(merged, self.action_set)]
                else:
                    action = self.action_set[int(merged.argmax())]
                vx, vy, vz, yaw_rate = action
                mc.start_linear_motion(vx, vy, vz, yaw_rate)
                if logger is not None:
                    logger.log(frame, self.position, self.velocity, probs, merged,
                               action, (time.time() - t_inf) * 1000, t_loop - t_start)

                sleep = dt - (time.time() - t_loop)
                if sleep > 0:
                    time.sleep(sleep)
        except KeyboardInterrupt:
            end_reason = 'ctrl-c'
            print("Ctrl-C -> landing")
        finally:
            # run() closes the log after landing, so the drone is not left
            # flying its last command while the review video renders.
            if logger is not None:
                self.pending_log = (logger, end_reason)

    @staticmethod
    def is_static(frame, prev) -> bool:
        """Analog no-signal static: dark (mean ~25 vs ~100 for a real scene)
        AND consecutive frames uncorrelated (noise diff ~ same size as the
        mean). Measured on real static from flight logs 01/02."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        m = float(g.mean())
        if m > 45.0 or prev is None:
            return False
        d = float(np.abs(g.astype(np.int16) - prev.astype(np.int16)).mean())
        return d > 0.5 * m

    def gray(self, frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def camera_check(self) -> bool:
        """Pre-flight verification (replaces camera_test.ipynb Parts 1-2 at
        flight time): live receiver view with the training crop line and the
        policy's LIVE prediction overlaid. Power the drone on and, if the feed
        is static, hold the receiver's left button until it locks onto the
        drone's camera; wave a hand in front of the lens to confirm it is live.
        ENTER/y in the window = proceed to flight, ESC/q = abort."""
        print()
        print("=== CAMERA CHECK " + "=" * 45)
        print("1. Power on the drone (props clear -- it will NOT fly yet)")
        print("2. Static/frozen image? Hold the receiver's LEFT button a few")
        print("   seconds so it scans and locks onto your drone's camera")
        print("3. Wave a hand in front of the drone's camera: the view AND the")
        print("   policy arrow below it should react")
        print("4. In the window: ENTER or 'y' = fly, ESC or 'q' = abort")
        print("=" * 62)
        arrow = {1: '<- LEFT', 0: 'STRAIGHT', -1: 'RIGHT ->'}
        win = 'camera check (ENTER=fly, ESC=abort)'
        self.ensembler.reset()
        self.frames.reset()       # no frames from before this point (camera check, hover)
        t_pred, probs_txt, fps, n, t0 = 0.0, '...', 0.0, 0, time.time()
        prev_gray, static_run = None, 0
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue
                g = self.gray(frame)
                static_run = static_run + 1 if self.is_static(frame, prev_gray) else 0
                prev_gray = g
                n += 1
                if time.time() - t0 >= 1.0:
                    fps, n, t0 = n / (time.time() - t0), 0, time.time()
                # Live prediction on every 3rd frame (keeps preview smooth)
                if n % 3 == 0:
                    t = time.time()
                    probs = self.predict(frame)
                    t_pred = (time.time() - t) * 1000
                    merged = self.ensembler.step(probs)
                    a = self.action_set[int(merged.argmax())]
                    probs_txt = f"{arrow[int(np.sign(a[1]))]:>9}  vx={a[0]:.1f} vy={a[1]:+.1f}"
                canvas = frame.copy()
                ct = self.stats['crop_top']
                cv2.line(canvas, (0, ct), (canvas.shape[1], ct), (0, 255, 255), 2)
                cv2.putText(canvas, f"crop_top={ct} (network sees below this line)",
                            (10, ct - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                sig_bad = static_run >= 3
                cv2.putText(canvas, f"{fps:4.1f} fps   policy {t_pred:4.1f} ms   " +
                            ("** NO SIGNAL - STATIC **" if sig_bad else "signal OK"),
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255) if sig_bad else (0, 220, 0), 2)
                cv2.putText(canvas, f"policy: {probs_txt}",
                            (10, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 220, 0), 2)
                cv2.imshow(win, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (13, ord('y')):          # ENTER / y
                    if static_run >= 3:
                        print("Refusing: the feed is STATIC (no signal). Hold the "
                              "receiver's left button to re-lock, then press ENTER again.")
                        continue
                    print(f"Camera check passed ({fps:.1f} fps, signal OK).")
                    return True
                if key in (27, ord('q')):          # ESC / q
                    return False
        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)                         # let macOS actually close it

    def predict(self, frame_bgr) -> 'np.ndarray':
        """Raw 480-row BGR frame -> per-chunk action probabilities [chunk, A],
        through exactly the preprocessing the checkpoint was trained with."""
        state = None
        if self.state_input == 'vel':
            v = torch.tensor([self.velocity['vx'], self.velocity['vy'],
                              self.velocity['vz']], dtype=torch.float32)
            state = ((v - self.vel_mean) / self.vel_std).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.frozen:
                f = feat_cache.encode_frame(self.encoder, self.enc_in_size, frame_bgr,
                                            self.stats['crop_top'],
                                            tuple(self.stats['image_size']), self.device)
                logits = self.model(f, state)
            else:
                x = preprocess_frame(frame_bgr, self.stats['crop_top'],
                                     tuple(self.stats['image_size'])).to(self.device)
                # Only the new frame goes through the trunk; earlier frames'
                # features are reused, so history adds no trunk passes.
                features = self.model.encode(x)                       # [1, D]
                stack = torch.stack(self.frames.push(time.time(), features), dim=1)
                logits = self.model.decide(stack, state)              # stack [1, history, D]
            return logits.softmax(dim=-1)[0].cpu().numpy()

    def dry_run(self, iters=60):
        """No drone, no camera: time the full per-frame inference path and
        check it fits the 50 ms control period."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        self.predict(frame)                                    # warm-up
        ts = []
        for _ in range(iters):
            t0 = time.time()
            probs = self.predict(frame)
            self.ensembler.step(probs)
            ts.append((time.time() - t0) * 1000)
        dt = 1000.0 / CONTROL_RATE_HZ
        print(f"Dry run on {self.device}: median {np.median(ts):.1f} ms, "
              f"p95 {np.percentile(ts, 95):.1f} ms, max {max(ts):.1f} ms "
              f"(budget {dt:.0f} ms at {CONTROL_RATE_HZ} Hz)")
        if np.percentile(ts, 95) > 0.8 * dt:
            print("WARNING: inference is close to or over the control period; "
                  "try --device mps or a smaller model")

    # ------------------------------------------------------------- utilities
    def _start_state_log(self, scf):
        log_config = LogConfig(name='Position', period_in_ms=50)
        for var in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
                    'stateEstimate.vx', 'stateEstimate.vy', 'stateEstimate.vz'):
            log_config.add_variable(var, 'float')
        def cb(ts, data, conf):
            for k, v in data.items():
                key = k.split('.')[-1]
                (self.velocity if key.startswith('v') else self.position)[key] = v
        scf.cf.log.add_config(log_config)
        log_config.data_received_cb.add_callback(cb)
        log_config.start()

    def _start_esc_listener(self):
        if keyboard is None:
            print("pynput not installed: ESC-to-land disabled, Ctrl-C still lands")
            return None
        # macOS SIGTRAPs the whole process if pynput starts without Input
        # Monitoring permission -- mid-flight that would drop the drone. Ask
        # the OS first and fall back to Ctrl-C-only if not granted.
        if sys.platform == 'darwin':
            try:
                import ctypes
                cg = ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
                trusted = bool(cg.CGPreflightListenEventAccess())
            except Exception:
                trusted = False
            if not trusted:
                print("No Input Monitoring permission for this terminal: ESC-to-land is OFF.")
                print("  (Ctrl-C still lands. To enable ESC: System Settings -> Privacy &")
                print("   Security -> Input Monitoring -> enable your terminal, then rerun.)")
                return None
        def on_press(key):
            if key == keyboard.Key.esc:
                print("ESC -> landing")
                self.stop_event.set()
        listener = keyboard.Listener(on_press=on_press)
        listener.start()
        return listener


def detect_camera(max_index: int = 6) -> int:
    """Find the Skydroid receiver: the camera whose native frame is 640x480
    (the Mac's built-in camera is 1920x1080). Same check as
    keyboard_control_IL.py, but scanned over all indices."""
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            break          # indices are contiguous; probing past the end only logs errors
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            size = (frame.shape[1], frame.shape[0])
            print(f"  camera {idx}: {size[0]}x{size[1]}" +
                  ("  <- receiver" if size == RECEIVER_FRAME_SIZE else ""))
            if size == RECEIVER_FRAME_SIZE:
                found.append(idx)
    if len(found) == 1:
        print(f"Receiver detected at camera index {found[0]}")
        return found[0]
    if not found:
        raise SystemExit("No 640x480 camera found -- is the receiver plugged in? "
                         "(or pass --camera explicitly)")
    while True:
        pick = input(f"Several 640x480 cameras {found}; which index? ").strip()
        if pick.isdigit() and int(pick) in found:
            return int(pick)


def detect_drone() -> str:
    """Scan the Crazyradio for drones and return a URI. One drone -> use it;
    several -> ask; none -> ask for the channel number."""
    print("Scanning for Crazyflies (radio must be plugged in)...")
    cflib.crtp.init_drivers(enable_debug_driver=False)
    uris = [u for u, _ in cflib.crtp.scan_interfaces() if u.startswith('radio://')]
    if len(uris) == 1:
        print(f"Found {uris[0]}")
        return uris[0]
    if uris:
        print("Found several drones:")
        for i, u in enumerate(uris):
            print(f"  [{i}] {u}")
        while True:
            pick = input("Which one? ").strip()
            if pick.isdigit() and int(pick) < len(uris):
                # The radio link and the video link are separate: picking a
                # drone here does not pick its video. The receiver shows
                # whichever camera transmitter it is tuned to.
                print("NOTE: several drones are on. The video receiver shows whichever drone's "
                      "camera it is tuned to, not necessarily this one. In the camera check, "
                      "wave a hand in front of THIS drone's camera; if the view doesn't react, "
                      "hold the receiver's left button to rescan, or power off the other drone.")
                return uris[int(pick)]
    while True:
        ch = input("No drone found by scan. Enter your radio channel (--group number): ").strip()
        if ch.isdigit():
            return f"radio://0/{int(ch)}/2M"


def parse_args():
    p = argparse.ArgumentParser(description="Fly the trained IL policy.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    default_model = ('results/policy_frozen_defm_vel.pt'
                     if Path('results/policy_frozen_defm_vel.pt').exists() else 'my_policy.pt')
    p.add_argument('--model', default=default_model)
    p.add_argument('--group', type=int, default=None, help="drone radio channel (required to fly)")
    p.add_argument('--camera', type=int, default=None,
                   help="Skydroid receiver index (default: auto-detect by frame size)")
    p.add_argument('--land-x', type=float, default=None,
                   help="land after flying this far forward (default: demos' mean)")
    p.add_argument('--max-seconds', type=float, default=45.0, help="hard flight time limit")
    p.add_argument('--frame-timeout', type=float, default=1.0,
                   help="land if no camera frame for this long")
    p.add_argument('--decision', default='grouped', choices=['grouped', 'argmax'],
                   help="grouped: pick direction by summed left/straight/right mass, "
                        "then best action within it (fixes left/right vote-splitting)")
    p.add_argument('--ensemble-decay', type=float, default=0.1,
                   help="temporal ensembling weight decay (0 = uniform over the chunk)")
    p.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps'])
    p.add_argument('--dry-run', action='store_true',
                   help="no drone/camera: just time the inference path")
    p.add_argument('--skip-camera-check', action='store_true',
                   help="skip the pre-flight live-view verification")
    p.add_argument('--no-log', action='store_true',
                   help="don't record the flight to flight_logs/")
    p.add_argument('--no-esc', action='store_true',
                   help="don't start the pynput ESC listener (Ctrl-C still lands); "
                        "use if the process crashes with 'trace trap' after arming")
    p.add_argument('--camera-check', action='store_true',
                   help="run ONLY the camera detection + live-view check, no flight")
    p.add_argument('--estimator-check', action='store_true',
                   help="run ONLY the estimator setup and print its readings; never arms")
    args = p.parse_args()
    if args.dry_run:
        return args
    if args.estimator_check:
        args.uri = (f'radio://0/{args.group}/2M' if args.group is not None else detect_drone())
        return args
    if not args.camera_check:
        args.uri = (f'radio://0/{args.group}/2M' if args.group is not None else detect_drone())
    if args.camera is None:
        print("Scanning cameras for the receiver (640x480)...")
        args.camera = detect_camera()
    if args.land_x is None:
        args.land_x = mean_forward_distance()
        print(f"--land-x not given: using the demos' mean forward distance, {args.land_x:.2f} m")
    return args


if __name__ == '__main__':
    cli_args = parse_args()
    if cli_args.estimator_check:          # needs neither the model nor the camera
        estimator_check(cli_args.uri)
        sys.exit(0)
    flight = PolicyFlight(cli_args)
    if flight.args.dry_run:
        flight.dry_run()
    elif flight.args.camera_check:
        ok = flight.camera_check()
        flight.cap.release()
        print("Camera check:", "PASSED" if ok else "ABORTED")
    else:
        flight.run()
