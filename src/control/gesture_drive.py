"""Gesture drive: SEE -> DECIDE -> ACT.

    camera (ESP32-CAM stream or webcam) -> YOLO gesture detector -> CommandDecider -> robot (F/B/L/R/S)

Usage:
    python src/control/gesture_drive.py                               # laptop webcam, DRY RUN (prints commands)
    python src/control/gesture_drive.py --source esp32                # ESP32-CAM stream, dry run
    python src/control/gesture_drive.py --source esp32 --port COM3    # drive the robot over serial

Without --port nothing is sent to the robot: the commands are only shown and printed (dry run).

Keys:  SPACE emergency stop on/off (forces STOP)   u release operator lock   m mirror view
       q / ESC quit (robot stops)

Safety: the robot only moves while a clear gesture is held (see control/decision.py). On quit, on any error,
and while the emergency stop is on, STOP is sent. The Arduino also stops by itself if no command arrives for 0.5 s.

Every decision is logged to results/final/logs/ (frame time, inference time, state, command, latency).
"""
import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from control.decision import NO_HAND, UNCERTAIN, CommandDecider  # noqa: E402
from vision.detector import PALETTE, GestureDetector, draw_detections  # noqa: E402

WINDOW = "Gesture Drive - SnorlaxTheDog"
LOG_DIR = C.ROOT / "results" / "final" / "logs"
COMMAND_NAMES = {"F": "FORWARD", "B": "BACKWARD", "L": "LEFT", "R": "RIGHT", "S": "STOP"}


# ------------------------------------------------------------------ SEE: newest-frame camera reader
class LatestFrameReader(threading.Thread):
    """Reads the camera continuously and keeps only the newest frame, so a slow detector never works on
    old, buffered frames (important for network streams, which OpenCV buffers)."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self.cap = self._open(source)
        self.cond = threading.Condition()
        self.frame, self.t, self.seq, self.running, self.failed = None, 0.0, 0, True, False

    @staticmethod
    def _open(source):
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(source)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        misses = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                misses += 1
                if misses > 50:                 # ~ a few seconds without frames
                    self.failed = True
                time.sleep(0.02)
                continue
            misses, self.failed = 0, False
            with self.cond:
                self.frame, self.t, self.seq = frame, time.perf_counter(), self.seq + 1
                self.cond.notify_all()

    def newer_than(self, seq, timeout=0.1):
        """Wait up to `timeout` for a frame newer than `seq`. Returns (frame, capture_time, seq) or None."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq > seq or not self.running, timeout)
            if self.seq > seq and self.frame is not None:
                return self.frame, self.t, self.seq
        return None

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.cap.release()


# ------------------------------------------------------------------ ACT: robot link (real or dry run)
class DryRunLink:
    """Same interface as robot.controller.RobotLink, but only prints command changes."""

    def __init__(self):
        self.cmd = None

    def start(self):
        print("DRY RUN: no robot connected; commands are printed only.")

    def set(self, cmd):
        if cmd != self.cmd:
            print(f"  -> {cmd} ({COMMAND_NAMES.get(cmd, cmd)})")
            self.cmd = cmd

    def speed(self, level):
        print(f"  -> speed {level}")

    def close(self):
        self.set(C.STOP)


def open_link(port, speed):
    if not port:
        link = DryRunLink()
    else:
        from robot.controller import RobotLink   # needs pyserial; owned by the robot team, used as-is
        link = RobotLink(port)
    link.start()
    link.set(C.STOP)
    if speed is not None:
        link.speed(speed)
    return link


# ------------------------------------------------------------------ display
def draw_overlay(frame, dets, obs, dec, estop, stats, dry_run):
    out = frame.copy()
    for d in dets:                                   # every hand: thin grey box
        if obs.det is None or d is not obs.det:
            cv2.rectangle(out, d.box[:2], d.box[2:], (160, 160, 160), 1)
    if obs.det is not None:                          # the operator: full label
        draw_detections(out, [obs.det])
    if obs.stop_det is not None and obs.stop_det is not obs.det:   # another hand's fist: STOP wins
        cv2.rectangle(out, obs.stop_det.box[:2], obs.stop_det.box[2:], (40, 40, 220), 3)

    h, w = out.shape[:2]
    bar = 70
    canvas = np.full((h + bar, w, 3), 245, np.uint8)
    canvas[bar:] = out
    if obs.state in C.CLASSES:
        state = f"{C.DISPLAY_NAMES[obs.state]} {obs.det.conf:.2f}"
    elif obs.state == UNCERTAIN:
        state = f"UNCERTAIN ({C.DISPLAY_NAMES[obs.det.label]} {obs.det.conf:.2f})"
    else:
        state = obs.state.replace("_", " ")
    cmd = "E-STOP" if estop else COMMAND_NAMES[dec.command]
    color = (40, 40, 220) if estop or dec.command == C.STOP else PALETTE[1]
    cv2.putText(canvas, cmd, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
    state += "  [operator LOCKED]" if obs.locked else "  [no operator yet]"
    cv2.putText(canvas, f"seen: {state}", (230, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"why: {'emergency stop (SPACE)' if estop else dec.reason}", (230, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    info = f"{stats['fps']:.1f} det/s  infer {stats['infer_ms']:.0f} ms  latency {stats['lat_ms']:.0f} ms"
    info += "  DRY RUN" if dry_run else ""
    cv2.putText(canvas, info, (8, h + bar - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, info, (8, h + bar - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


# ------------------------------------------------------------------ main loop
def run(args):
    source = C.ESP32_STREAM_URL if args.source == "esp32" else (int(args.source) if args.source.isdigit()
                                                                 else args.source)
    mirror = isinstance(source, int) if args.mirror is None else args.mirror
    det = GestureDetector(args.model, conf=C.UNCERTAIN_FLOOR)   # keep weak boxes: the decider labels them UNCERTAIN
    decider = CommandDecider(use_lock=not args.no_lock)
    reader = LatestFrameReader(source)
    if not reader.cap.isOpened():
        sys.exit(f"Cannot open camera source {source!r}")
    reader.start()
    link = open_link(args.port, args.speed)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"gesture_drive_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["t_frame", "t_command", "latency_ms", "infer_ms", "state", "label", "conf", "n_hands",
                  "locked", "stop_by_other", "command", "reason", "estop"])

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    estop, seq, stats = False, 0, {"fps": 0.0, "infer_ms": 0.0, "lat_ms": 0.0}
    last_t, canvas, t0 = time.perf_counter(), None, time.perf_counter()
    try:
        while True:
            got = reader.newer_than(seq)
            if got is not None:
                frame, t_frame, seq = got
                if mirror:
                    frame = cv2.flip(frame, 1)
                t = time.perf_counter()
                dets = det(frame)
                stats["infer_ms"] = (time.perf_counter() - t) * 1000
                obs = decider.observe(dets, frame.shape, t_frame)
            dec = decider.command(time.perf_counter())
            command = C.STOP if estop else dec.command
            link.set(command)
            t_cmd = time.perf_counter()

            if got is not None:
                stats["lat_ms"] = (t_cmd - t_frame) * 1000
                stats["fps"] = 0.9 * stats["fps"] + 0.1 / max(t_cmd - last_t, 1e-6)
                last_t = t_cmd
                log.writerow([f"{t_frame - t0:.3f}", f"{t_cmd - t0:.3f}", f"{stats['lat_ms']:.1f}",
                              f"{stats['infer_ms']:.1f}", obs.state, obs.det.label if obs.det else "",
                              f"{obs.det.conf:.3f}" if obs.det else "", len(dets), int(obs.locked),
                              int(obs.stop_det is not None and obs.stop_det is not obs.det),
                              command, dec.reason, int(estop)])
                canvas = draw_overlay(frame, dets, obs, dec, estop, stats, args.port is None)
            elif reader.failed:
                print("Camera stopped delivering frames; robot is stopped (stale).")

            if canvas is not None:
                cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                estop = not estop
                link.set(C.STOP)
                print("EMERGENCY STOP " + ("ON" if estop else "off"))
            elif key == ord("m"):
                mirror = not mirror
                decider.release()                    # the image flipped, so the operator's position did too
            elif key == ord("u"):
                decider.release()
                print("Operator lock released")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        link.set(C.STOP)
        link.close()
        reader.stop()
        log_file.close()
        cv2.destroyAllWindows()
        print(f"Stopped. Log: {log_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(C.CAMERA_INDEX),
                    help="webcam index (0), 'esp32' for the ESP32-CAM stream, or any stream URL / video file")
    ap.add_argument("--port", help="serial port of the Arduino (COM3, /dev/cu.usbserial-...). Omit = dry run")
    ap.add_argument("--speed", type=int, choices=range(10), help="robot speed level 0-9 sent at start")
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--no-lock", action="store_true",
                    help="turn the operator lock off (always follow the largest hand)")
    mirror = ap.add_mutually_exclusive_group()
    mirror.add_argument("--mirror", dest="mirror", action="store_true", default=None,
                        help="mirror the view (default: on for a webcam, off for streams)")
    mirror.add_argument("--no-mirror", dest="mirror", action="store_false")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
