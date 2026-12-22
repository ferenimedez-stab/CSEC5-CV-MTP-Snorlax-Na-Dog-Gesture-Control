"""Tests for the DECIDE step (src/control/decision.py). Run: python -m pytest tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from control.decision import NO_HAND, UNCERTAIN, CommandDecider  # noqa: E402
from vision.detector import Detection  # noqa: E402

FRAME = (480, 640, 3)
IDS = {"fist": 0, "like": 1, "palm": 2, "rock": 3, "call": 4}


def hand(label, conf=0.9, box=(200, 150, 360, 330)):
    return Detection(IDS[label], label, conf, box)


def feed(decider, frames, t0=0.0, dt=0.1):
    """Observe a list of per-frame detection lists, one every dt seconds. Returns the time of the last frame."""
    t = t0
    for dets in frames:
        decider.observe(dets, FRAME, t)
        t += dt
    return t - dt


def make(**kw):
    kw.setdefault("window", 5)
    kw.setdefault("agree", 4)
    kw.setdefault("thresholds", {c: 0.5 for c in IDS})
    kw.setdefault("stale_after", 0.5)
    kw.setdefault("min_area", 0.002)
    return CommandDecider(**kw)


def test_stops_before_any_frame():
    assert make().command(0.0).command == "S"


def test_held_gesture_moves():
    d = make()
    t = feed(d, [[hand("like")]] * 5)
    assert d.command(t).command == "F"


def test_needs_agreement_before_moving():
    d = make()
    t = feed(d, [[hand("like")]] * 3)          # only 3 of the needed 4
    assert d.command(t).command == "S"


def test_single_wrong_frame_does_not_change_command():
    d = make()
    t = feed(d, [[hand("like")]] * 4 + [[hand("call")]])   # one Thumbs Up misread as Call Sign
    assert d.command(t).command == "F"


def test_mixed_gestures_stop():
    d = make()
    t = feed(d, [[hand("like")], [hand("call")]] * 2 + [[hand("like")]])
    assert d.command(t).command == "S"


def test_hand_lost_stops():
    d = make()
    t = feed(d, [[hand("like")]] * 5 + [[]] * 2)    # 2 frames without a hand: only 3/5 left
    assert d.command(t).command == "S"


def test_low_confidence_is_uncertain_and_stops():
    d = make()
    t = feed(d, [[hand("like", conf=0.4)]] * 5)
    assert d.history[-1].state == UNCERTAIN
    assert d.command(t).command == "S"


def test_per_gesture_threshold():
    d = make(thresholds={"fist": 0.5, "like": 0.8, "palm": 0.5, "rock": 0.5, "call": 0.5})
    t = feed(d, [[hand("like", conf=0.7)]] * 5)     # fine for STOP, not enough for FORWARD
    assert d.command(t).command == "S"


def test_stale_result_stops():
    d = make()
    t = feed(d, [[hand("like")]] * 5)
    assert d.command(t + 0.2).command == "F"
    assert d.command(t + 0.6).command == "S"


def test_largest_hand_is_the_operator():
    d = make()
    near = hand("palm", box=(100, 100, 400, 420))
    far = hand("like", conf=0.95, box=(500, 50, 560, 120))
    obs = d.observe([far, near], FRAME, 0.0)          # detections come sorted by confidence
    assert obs.state == "palm"


def test_tiny_hand_is_ignored():
    d = make()
    obs = d.observe([hand("like", box=(10, 10, 20, 20))], FRAME, 0.0)
    assert obs.state == NO_HAND


def test_fist_maps_to_stop():
    d = make()
    t = feed(d, [[hand("fist")]] * 5)
    assert d.command(t).command == "S"


@pytest.mark.parametrize("label,letter", [("like", "F"), ("palm", "B"), ("rock", "L"), ("call", "R")])
def test_command_letters(label, letter):
    d = make()
    t = feed(d, [[hand(label)]] * 5)
    assert d.command(t).command == letter


# ---------------------------------------------------------------- STOP wins
OPERATOR = (100, 180, 160, 250)          # operator's hand (60x70 px, diagonal ~92 px), left half
BYSTANDER = (480, 150, 560, 240)         # another person's LARGER hand, ~4 operator-hand diagonals away


def test_fist_from_another_hand_stops_at_once():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    assert d.command(t).command == "F"
    d.observe([hand("like", box=OPERATOR), hand("fist", box=BYSTANDER)], FRAME, t + 0.1)
    dec = d.command(t + 0.1)
    assert dec.command == "S" and "another hand" in dec.reason


def test_operator_fist_stops_in_one_frame():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    d.observe([hand("fist", box=OPERATOR)], FRAME, t + 0.1)          # like still 4/5 in the window
    assert d.command(t + 0.1).command == "S"


def test_weak_or_tiny_fist_does_not_stop():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    d.observe([hand("like", box=OPERATOR), hand("fist", conf=0.3, box=BYSTANDER),
               hand("fist", box=(10, 10, 20, 20))], FRAME, t + 0.1)
    assert d.command(t + 0.1).command == "F"


# ---------------------------------------------------------------- operator lock
def test_lock_after_steady_gesture():
    d = make()
    feed(d, [[hand("like", box=OPERATOR)]] * 3)
    assert not d.locked
    feed(d, [[hand("like", box=OPERATOR)]], t0=0.3)
    assert d.locked and d.history[-1].locked


def test_locked_operator_beats_larger_hand():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    t = feed(d, [[hand("like", box=OPERATOR), hand("palm", box=BYSTANDER)]] * 5, t0=t + 0.1)
    assert d.history[-1].state == "like"
    assert d.command(t).command == "F"


def test_without_lock_largest_hand_wins():
    d = make(use_lock=False)
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    t = feed(d, [[hand("like", box=OPERATOR), hand("palm", box=BYSTANDER)]] * 5, t0=t + 0.1)
    assert d.command(t).command == "B"


def test_lock_follows_moving_hand():
    d = make()
    t = feed(d, [[hand("rock", box=OPERATOR)]] * 5)
    for i in range(1, 11):                                   # drift 25 px right per result
        x = OPERATOR[0] + 25 * i
        t += 0.1
        d.observe([hand("rock", box=(x, 180, x + 60, 250)), hand("palm", box=(20, 330, 120, 460))], FRAME, t)
    assert d.history[-1].state == "rock"
    assert d.command(t).command == "L"


def test_operator_gone_stops_and_ignores_others():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    t = feed(d, [[hand("palm", box=BYSTANDER)]] * 15, t0=t + 0.1)   # 1.5 s: only the bystander is visible
    assert d.history[-1].state == "NO_HAND"
    dec = d.command(t)
    assert dec.command == "S" and "operator" in dec.reason


def test_lock_released_after_timeout():
    d = make(release_after=2.0)
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    t = feed(d, [[hand("palm", box=BYSTANDER)]] * 25, t0=t + 0.1)  # 2.5 s without the operator
    assert d.command(t).command == "B"                               # the bystander took over
    assert d.locked


def test_reset_releases_lock():
    d = make()
    feed(d, [[hand("like", box=OPERATOR)]] * 5)
    d.reset()
    assert not d.locked and not d.history


def test_fast_hand_is_found_again():
    d = make()
    t = feed(d, [[hand("like", box=OPERATOR)]] * 5)
    jump = (OPERATOR[0] + 190, 180, OPERATOR[2] + 190, 250)          # ~2 diagonals in one step
    t = feed(d, [[], [hand("like", box=jump)], [hand("like", box=jump)]], t0=t + 0.1)
    assert d.history[-1].state == "like"
    assert d.history[-1].det.box == jump
