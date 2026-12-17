"""DECIDE: turn per-frame gesture detections into one safe robot command.

Per frame (observe):
  1. Ignore hands smaller than MIN_BOX_AREA of the frame (people far in the background).
  2. The operator is the LARGEST remaining hand (nearest to the camera).
  3. Its state is the gesture if its confidence reaches that gesture's threshold, UNCERTAIN if not,
     or NO_HAND if there is no hand at all.

Over time (command):
  4. A gesture becomes a command only when at least `agree` of the last `window` frame states are that
     same gesture. A single wrong frame (e.g. Thumbs Up read as Call Sign) can't move the robot.
  5. Anything else -> STOP: not stable yet, NO_HAND, UNCERTAIN, mixed gestures, or no fresh result for
     `stale_after` seconds (camera froze or detection stalled).

The robot therefore only moves while a clear gesture is held, and stops by itself in every other case.
"""
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

NO_HAND = "NO_HAND"
UNCERTAIN = "UNCERTAIN"


@dataclass
class Observation:
    t: float                # capture time of the frame (time.perf_counter)
    state: str              # a class name from C.CLASSES, NO_HAND or UNCERTAIN
    det: object = None      # the operator's Detection (None when no hand)


@dataclass
class Decision:
    command: str            # one letter: F/B/L/R/S
    reason: str             # short human-readable reason (shown on screen and logged)
    votes: int = 0          # frames in the window agreeing with the leading state


class CommandDecider:
    def __init__(self, window=C.DECISION_WINDOW, agree=C.DECISION_AGREE, thresholds=None,
                 stale_after=C.STALE_AFTER_S, min_area=C.MIN_BOX_AREA, letters=None):
        if not 1 <= agree <= window:
            raise ValueError("need 1 <= agree <= window")
        self.window, self.agree = window, agree
        self.thresholds = dict(thresholds or C.GESTURE_THRESHOLDS)
        self.stale_after, self.min_area = stale_after, min_area
        self.letters = dict(letters or C.COMMAND_LETTERS)
        self.history = deque(maxlen=window)

    def reset(self):
        self.history.clear()

    # ------------------------------------------------------------------ per frame
    def select_operator(self, dets, frame_shape):
        """Largest hand that is not too small, or None."""
        h, w = frame_shape[:2]
        min_px = self.min_area * w * h
        big = [d for d in dets if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) >= min_px]
        return max(big, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), default=None)

    def observe(self, dets, frame_shape, t):
        """Record one detection result (detections of one frame, captured at time t)."""
        op = self.select_operator(dets, frame_shape)
        if op is None:
            obs = Observation(t, NO_HAND)
        elif op.conf >= self.thresholds.get(op.label, 1.0):
            obs = Observation(t, op.label, op)
        else:
            obs = Observation(t, UNCERTAIN, op)
        self.history.append(obs)
        return obs

    # ------------------------------------------------------------------ over time
    def command(self, now):
        """The command to send right now."""
        if not self.history:
            return Decision(C.STOP, "waiting for camera")
        if now - self.history[-1].t > self.stale_after:
            return Decision(C.STOP, "stale: no fresh detection")
        state, votes = Counter(o.state for o in self.history).most_common(1)[0]
        if state in self.letters and votes >= self.agree:
            return Decision(self.letters[state], f"{state} held ({votes}/{len(self.history)})", votes)
        if state == NO_HAND:
            return Decision(C.STOP, "no hand", votes)
        if state == UNCERTAIN:
            return Decision(C.STOP, "uncertain", votes)
        return Decision(C.STOP, f"not stable ({state} {votes}/{len(self.history)}, need {self.agree})", votes)
