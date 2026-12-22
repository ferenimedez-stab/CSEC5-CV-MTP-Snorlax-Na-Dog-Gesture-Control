"""DECIDE: turn per-frame gesture detections into one safe robot command.

Per frame (observe):
  1. Ignore hands smaller than MIN_BOX_AREA of the frame (people far in the background).
  2. Operator lock. Until someone has control, the operator is the LARGEST remaining hand. When one
     gesture has been held steadily (`agree` of the last `window` frames), that hand is LOCKED as the
     operator. From then on the operator is the hand nearest to where the operator's hand was last seen
     and closest to its size, within a search radius; every other hand is ignored, even a larger one.
     The radius grows (up to a cap) the longer the hand is missing, so a fast-moving hand is found again. If the
     operator's hand is not seen for `release_after` seconds the lock is released and anyone can take over.
  3. The operator's state is the gesture if its confidence reaches that gesture's threshold,
     UNCERTAIN if not, or NO_HAND if the operator's hand is not in the frame.
  4. STOP wins: a fist from ANY hand (operator or not) that reaches the fist threshold is noted.

Over time (command):
  5. A fist in the newest frame -> STOP at once. Stopping takes one frame, moving takes several.
  6. A gesture becomes a command only when at least `agree` of the last `window` frame states are that
     same gesture. A single wrong frame (e.g. Thumbs Up read as Call Sign) can't move the robot.
  7. Anything else -> STOP: not stable yet, NO_HAND, UNCERTAIN, mixed gestures, or no fresh result for
     `stale_after` seconds (camera froze or detection stalled).

The robot therefore only moves while the operator holds a clear gesture, and stops by itself in every
other case.
"""
import math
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
    det: object = None      # the operator's Detection (None when not seen)
    locked: bool = False    # an operator was locked when this frame was decided
    stop_det: object = None # a hand showing a clear fist (STOP wins), may be the operator's


@dataclass
class Decision:
    command: str            # one letter: F/B/L/R/S
    reason: str             # short human-readable reason (shown on screen and logged)
    votes: int = 0          # frames in the window agreeing with the leading state


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class CommandDecider:
    def __init__(self, window=C.DECISION_WINDOW, agree=C.DECISION_AGREE, thresholds=None,
                 stale_after=C.STALE_AFTER_S, min_area=C.MIN_BOX_AREA, letters=None,
                 release_after=C.LOCK_RELEASE_S, reach=C.LOCK_REACH, reach_per_s=C.LOCK_REACH_PER_S,
                 reach_max=C.LOCK_REACH_MAX, max_scale=C.LOCK_MAX_SCALE,
                 use_lock=True):
        if not 1 <= agree <= window:
            raise ValueError("need 1 <= agree <= window")
        self.window, self.agree = window, agree
        self.thresholds = dict(thresholds or C.GESTURE_THRESHOLDS)
        self.stale_after, self.min_area = stale_after, min_area
        self.letters = dict(letters or C.COMMAND_LETTERS)
        self.release_after, self.max_scale = release_after, max_scale
        self.reach, self.reach_per_s, self.reach_max = reach, reach_per_s, reach_max
        self.use_lock = use_lock
        self.history = deque(maxlen=window)
        self.lock_box = None        # last seen box of the locked operator's hand
        self.lock_seen = None       # time it was last seen

    def reset(self):
        self.history.clear()
        self.release()

    def release(self):
        self.lock_box, self.lock_seen = None, None

    @property
    def locked(self):
        return self.lock_box is not None

    # ------------------------------------------------------------------ per frame
    def candidates(self, dets, frame_shape):
        """Hands that are not too small."""
        h, w = frame_shape[:2]
        min_px = self.min_area * w * h
        return [d for d in dets if _area(d.box) >= min_px]

    def select_operator(self, dets, frame_shape):
        """Largest hand that is not too small, or None (used while nobody is locked)."""
        return max(self.candidates(dets, frame_shape), key=lambda d: _area(d.box), default=None)

    def match_lock(self, hands, t):
        """The hand continuing the locked operator's track, or None."""
        lx, ly = _center(self.lock_box)
        lw, lh = self.lock_box[2] - self.lock_box[0], self.lock_box[3] - self.lock_box[1]
        reach = min(self.reach + self.reach_per_s * (t - self.lock_seen), self.reach_max) * math.hypot(lw, lh)
        la = max(_area(self.lock_box), 1)
        diag = math.hypot(lw, lh)
        best, best_cost = None, None
        for d in hands:
            cx, cy = _center(d.box)
            dist = math.hypot(cx - lx, cy - ly)
            scale = max(_area(d.box), 1) / la
            if dist <= reach and 1 / self.max_scale <= scale <= self.max_scale:
                # nearest AND most similar in size: tells the operator's two hands apart when they are close
                cost = dist / diag + abs(math.log(scale))
                if best is None or cost < best_cost:
                    best, best_cost = d, cost
        return best

    def observe(self, dets, frame_shape, t):
        """Record one detection result (detections of one frame, captured at time t)."""
        hands = self.candidates(dets, frame_shape)

        if self.locked and t - self.lock_seen > self.release_after:
            self.release()                                   # operator gone too long: anyone may take over
        if self.locked:
            op = self.match_lock(hands, t)
            if op is not None:
                self.lock_box, self.lock_seen = op.box, t
        else:
            op = max(hands, key=lambda d: _area(d.box), default=None)

        if op is None:
            state = NO_HAND
        elif op.conf >= self.thresholds.get(op.label, 1.0):
            state = op.label
        else:
            state = UNCERTAIN

        fist_thr = self.thresholds.get("fist", 1.0)
        fists = [d for d in hands if d.label == "fist" and d.conf >= fist_thr]
        stop_det = max(fists, key=lambda d: d.conf, default=None)

        obs = Observation(t, state, op, self.locked, stop_det)
        self.history.append(obs)

        # Lock the operator once a gesture is held steadily by the hand we are following.
        if self.use_lock and not self.locked and op is not None and state in self.letters:
            if sum(o.state == state for o in self.history) >= self.agree:
                self.lock_box, self.lock_seen = op.box, t
                obs.locked = True
        return obs

    # ------------------------------------------------------------------ over time
    def command(self, now):
        """The command to send right now."""
        if not self.history:
            return Decision(C.STOP, "waiting for camera")
        last = self.history[-1]
        if now - last.t > self.stale_after:
            return Decision(C.STOP, "stale: no fresh detection")
        if last.stop_det is not None:
            who = "operator" if last.stop_det is last.det else "another hand"
            return Decision(C.STOP, f"fist from {who}: STOP wins")
        state, votes = Counter(o.state for o in self.history).most_common(1)[0]
        if state in self.letters and votes >= self.agree:
            return Decision(self.letters[state], f"{state} held ({votes}/{len(self.history)})", votes)
        if state == NO_HAND:
            return Decision(C.STOP, "operator's hand not seen" if self.locked else "no hand", votes)
        if state == UNCERTAIN:
            return Decision(C.STOP, "uncertain", votes)
        return Decision(C.STOP, f"not stable ({state} {votes}/{len(self.history)}, need {self.agree})", votes)
