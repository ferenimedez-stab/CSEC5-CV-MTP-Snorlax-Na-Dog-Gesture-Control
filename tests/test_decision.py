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
