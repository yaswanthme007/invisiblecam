import time
import numpy as np

import config
from vision import hands as h


class _LM:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def _make_landmarks(finger_state):
    lm = [_LM(0.5, 0.5) for _ in range(21)]
    lm[5] = _LM(0.4, 0.5)
    lm[17] = _LM(0.6, 0.5)
    tip_pip = {"index": (8, 6), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}
    for name, (tip_idx, pip_idx) in tip_pip.items():
        if finger_state[name]:
            lm[pip_idx] = _LM(0.5, 0.5)
            lm[tip_idx] = _LM(0.5, 0.3)
        else:
            lm[pip_idx] = _LM(0.5, 0.3)
            lm[tip_idx] = _LM(0.5, 0.5)
    if finger_state["thumb"]:
        lm[2] = _LM(0.4, 0.5)
        lm[4] = _LM(0.6, 0.5)
    else:
        lm[2] = _LM(0.6, 0.5)
        lm[4] = _LM(0.4, 0.5)
    return lm


def test_open_palm_classified_correctly():
    lm = _make_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    assert h.classify_hand(lm) == h.OPEN_PALM


def test_fist_classified_correctly():
    lm = _make_landmarks({"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False})
    assert h.classify_hand(lm) == h.FIST


def test_peace_sign_classified_correctly():
    lm = _make_landmarks({"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False})
    assert h.classify_hand(lm) == h.PEACE_SIGN


def test_non_peace_two_finger_combo_is_none():
    lm = _make_landmarks({"thumb": False, "index": True, "middle": False, "ring": True, "pinky": False})
    assert h.classify_hand(lm) == h.NONE


def test_detector_no_hand_returns_no_action():
    gd = h.GestureDetector()
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    gesture, action = gd.process(blank)
    assert gesture == h.NONE and action is None
    gd.close()


class _FakeLandmarks:
    def __init__(self):
        self.landmark = [None] * 21


class _FakeResult:
    def __init__(self, has_hand):
        self.multi_hand_landmarks = [_FakeLandmarks()] if has_hand else None


def test_holding_same_gesture_past_cooldown_does_not_refire(monkeypatch):
    """Regression test: peace-sign recalibration used to fire twice because
    a blocking calibration call takes longer than the 1.5s cooldown, so if
    the user was still holding the pose when control returned, the old
    time-only cooldown check let it fire again immediately."""
    monkeypatch.setattr(config, "GESTURE_COOLDOWN_SECONDS", 0.05)
    monkeypatch.setattr(config, "GESTURE_DETECT_EVERY_N_FRAMES", 1)

    current = {"gesture": None}
    gd = h.GestureDetector()
    gd._hands.process = lambda rgb: _FakeResult(has_hand=(current["gesture"] != h.NONE))
    monkeypatch.setattr(h, "classify_hand", lambda landmarks: current["gesture"])

    blank = np.zeros((10, 10, 3), dtype=np.uint8)

    def step(gesture):
        current["gesture"] = gesture
        return gd.process(blank)

    gesture1, action1 = step(h.PEACE_SIGN)
    assert gesture1 == h.PEACE_SIGN and action1 == h.ACTION_RECALIBRATE

    time.sleep(0.1)  # simulate the blocking calibration outlasting the cooldown
    gesture2, action2 = step(h.PEACE_SIGN)
    assert gesture2 == h.PEACE_SIGN and action2 is None

    gesture3, action3 = step(h.NONE)
    assert gesture3 == h.NONE and action3 is None

    time.sleep(0.1)
    gesture4, action4 = step(h.PEACE_SIGN)
    assert gesture4 == h.PEACE_SIGN and action4 == h.ACTION_RECALIBRATE

    gd.close()
