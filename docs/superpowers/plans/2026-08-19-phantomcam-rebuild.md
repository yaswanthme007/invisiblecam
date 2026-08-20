# PhantomCam Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rearchitect the existing flat-file invisibility-cam prototype into the modular `camera/ vision/ background/ effects/ ui/ config/` package structure demanded by the Hack The Limit 2026 brief, rebrand it as **PhantomCam**, and add the brief's required product features (demo mode, transition effects, futuristic HUD, error handling, reduced-frequency segmentation inference) on top of the already-working, already-tuned compositing pipeline.

**Architecture:** Each existing proven module (`config.py`, `background.py`, `gesture.py`, `segmentation.py`, `main.py`) is migrated verbatim into its new package location one piece at a time, so the app stays runnable after every task. New behavior (transitions, demo mode, error handling, low-frequency inference) is added as separate tasks with real failing-test-first coverage, layered on top of the migrated modules rather than rewritten from scratch — the segmentation/compositing math already went through multiple rounds of bug fixing and perf tuning earlier in this project and must not be blindly rewritten.

**Tech Stack:** Python 3.11 (venv at `.venv/`), OpenCV (`opencv-contrib-python`), MediaPipe (`mediapipe<1.0.0`, legacy `mp.solutions` API), NumPy, pytest (dev-only, new).

**Spec:** Hack The Limit 2026 hackathon brief for "PhantomCam" (pasted into conversation 2026-08-19; no separate file — this plan's Global Constraints section below extracts every concrete, testable requirement from it).

## Global Constraints

- Project root: `c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam` (no `.git` repository exists yet — every task's "Commit" step is written per the skill template, but until the user explicitly asks to `git init`, treat those steps as no-ops and just move on; do not run `git init` unprompted).
- Python interpreter for every command in this plan: `c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam\.venv\Scripts\python.exe` (Python 3.11 — MediaPipe does not support 3.13+). Never use the system `python`.
- Pinned deps already verified working together in `requirements.txt`: `opencv-contrib-python>=4.8.0,<5.0.0`, `mediapipe>=0.10.9,<1.0.0`, `numpy>=1.24.0,<2.0.0`. Do not change these pins — MediaPipe 1.0+ removed the `mp.solutions` API this project depends on, and `opencv-contrib-python>=5` drags in `numpy>=2` which conflicts with MediaPipe.
- New dev-only dependency: `pytest`. Goes in a new `requirements-dev.txt`, never in `requirements.txt` (judges/users running the app shouldn't need it).
- Gestures stay exactly as already tuned and validated: open palm (5 fingers extended) → invisibility ON, fist (0 fingers) → invisibility OFF, peace sign (index+middle only) → recapture background. Brief says "the exact gestures can be changed if another gesture is more reliable" — these three are already reliable and tested; do not change the classification logic in `_finger_extended`/`classify_hand`.
- Keyboard controls: `I` toggle invisibility, `R` recapture background, `Q`/`ESC` quit (brief says `ESC` only; keep `Q` too since it was already there and harmless), new `D` toggles Demo Mode.
- Do NOT blur the person, apply a transparent ghost effect, or replace them with black/a generic image — the composite must be a genuine background substitution. This already works; preserve it exactly (`effects/compositing.py` Task 6 is a verbatim move).
- Background media pipeline stays the median-of-30-frames calibration already implemented and bug-fixed (overlay-burn-in bug fixed, cooldown/re-arm bug fixed) — do not redesign it, only relocate it and add a lighting-quality check.
- Target 30 FPS if hardware allows; do not regress the ~3.8x perf work already done (cached `background_f32`, small-resolution mask blur, cv2-based blend). New segmentation inference throttling in Task 4 must build on top of that, not replace it.
- HUD must not look like "a basic Python/OpenCV demo window" — thin lines, translucent glass panels, muted accent color, no cartoonish bright primary colors or thick borders.
- Repository must look professional when a judge opens it: no leftover flat `config.py`/`background.py`/`gesture.py`/`segmentation.py` duplicating the new packages — each migration task deletes the old file it replaces in the same task.

---

## File Structure

```
invisible-cam/
├── main.py                       # application controller — wires packages together, owns the frame loop
├── config/
│   ├── __init__.py                # re-exports everything from settings.py (`from .settings import *`)
│   └── settings.py                # all tunables (migrated config.py + new constants added per-task)
├── camera/
│   ├── __init__.py
│   └── capture.py                 # open_camera() — backend selection, friendly error translation
├── vision/
│   ├── __init__.py
│   ├── hands.py                   # migrated gesture.py — landmark classification, GestureDetector
│   └── segmentation.py            # migrated Segmenter + refine_mask, + low-frequency inference/mask propagation
├── background/
│   ├── __init__.py
│   └── calibration.py             # migrated BackgroundManager + lighting-quality check
├── effects/
│   ├── __init__.py
│   ├── compositing.py             # migrated composite()
│   └── transitions.py             # NEW — scan/glow transition blend during activate/deactivate
├── ui/
│   ├── __init__.py
│   ├── hud.py                     # NEW futuristic full HUD (title, FPS, status dots, gesture hint, state panel)
│   └── onboarding.py              # migrated calibration overlay + Demo Mode minimal status line
├── tests/
│   ├── __init__.py
│   ├── test_camera_capture.py
│   ├── test_vision_hands.py
│   ├── test_vision_segmentation.py
│   ├── test_background_calibration.py
│   ├── test_effects_compositing.py
│   ├── test_effects_transitions.py
│   ├── test_ui_hud.py
│   ├── test_ui_onboarding.py
│   └── test_integration_main.py
├── requirements.txt                # unchanged app deps
├── requirements-dev.txt            # NEW — pytest
└── README.md                       # rewritten: PhantomCam branding, architecture diagram, demo script
```

---

### Task 1: Config package scaffold

**Files:**
- Create: `config/__init__.py`
- Create: `config/settings.py`
- Delete: `config.py` (after the package is verified working)
- Test: `tests/__init__.py` (empty, makes `tests/` a package pytest can collect cleanly)

**Interfaces:**
- Consumes: nothing (first task).
- Produces: `import config` continues to expose every constant it did before (`CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT`, `CALIBRATION_FRAMES`, `CALIBRATION_COUNTDOWN_SECONDS`, `GESTURE_COOLDOWN_SECONDS`, `GESTURE_DETECT_EVERY_N_FRAMES`, `GESTURE_MIN_DETECTION_CONFIDENCE`, `GESTURE_MIN_TRACKING_CONFIDENCE`, `SEGMENTATION_MODEL`, `MASK_THRESHOLD`, `MORPH_KERNEL_SIZE`, `MORPH_CLOSE_ITERATIONS`, `MORPH_OPEN_ITERATIONS`, `MASK_BLUR_SIZE`, `TEMPORAL_SMOOTHING_FACTOR`, `SEGMENTATION_PROCESS_WIDTH`, `SEGMENTATION_PROCESS_HEIGHT`, `TRANSITION_FRAMES`, `COLOR_BLACK`, `COLOR_MUTED`, `CALIBRATION_OVERLAY_ALPHA`, `WINDOW_NAME`), plus new `PROJECT_NAME = "PhantomCam"`. Later tasks append new constants to `config/settings.py`.

- [ ] **Step 1: Create the `tests/` package**

```python
# tests/__init__.py
```

- [ ] **Step 2: Create `config/settings.py` as a straight move of `config.py`, with the new branding constant added**

```python
# config/settings.py
"""All tunable constants for PhantomCam live here."""

PROJECT_NAME = "PhantomCam"

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Background calibration
CALIBRATION_FRAMES = 30
CALIBRATION_COUNTDOWN_SECONDS = 3

# Gesture
GESTURE_COOLDOWN_SECONDS = 1.5
GESTURE_DETECT_EVERY_N_FRAMES = 2
GESTURE_MIN_DETECTION_CONFIDENCE = 0.7
GESTURE_MIN_TRACKING_CONFIDENCE = 0.5

# Segmentation
SEGMENTATION_MODEL = 1          # 0 = general, 1 = landscape
MASK_THRESHOLD = 0.55
MORPH_KERNEL_SIZE = 9
MORPH_CLOSE_ITERATIONS = 3
MORPH_OPEN_ITERATIONS = 1
MASK_BLUR_SIZE = 21             # blur runs at the small processing resolution, then upscales
TEMPORAL_SMOOTHING_FACTOR = 0.7  # weight of current frame mask
SEGMENTATION_PROCESS_WIDTH = 640
SEGMENTATION_PROCESS_HEIGHT = 360

# Transition effect
TRANSITION_FRAMES = 10

# UI (BGR) — minimal, professional overlay
COLOR_BLACK = (0, 0, 0)
COLOR_MUTED = (225, 225, 225)      # soft off-white for text
CALIBRATION_OVERLAY_ALPHA = 0.35   # dimming strength during background capture

# Window
WINDOW_NAME = "PhantomCam"
```

- [ ] **Step 3: Create `config/__init__.py` to re-export everything, so `import config; config.CAMERA_INDEX` keeps working for the not-yet-migrated flat modules during the transition**

```python
# config/__init__.py
from .settings import *  # noqa: F401,F403
from . import settings as _settings

# Preserve `config.settings` attribute access too, and give tooling a
# concrete list instead of relying on star-import's implicit __all__.
__all__ = [name for name in dir(_settings) if not name.startswith("_")]
```

- [ ] **Step 4: Delete the old flat `config.py`**

Run (PowerShell): `Remove-Item "c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam\config.py"`

- [ ] **Step 5: Verify every existing flat module that does `import config` still works unchanged**

Run: `& ".venv\Scripts\python.exe" -c "import config; print(config.CAMERA_INDEX, config.PROJECT_NAME, config.WINDOW_NAME)"`
Expected: `0 PhantomCam PhantomCam` — no `ImportError`, no `AttributeError`.

Run: `& ".venv\Scripts\python.exe" -c "import background, gesture, segmentation, main; print('all flat modules still import cleanly')"`
Expected: prints the message, no traceback (this confirms the config package swap didn't break anything downstream before those modules are migrated in later tasks).

- [ ] **Step 6: Commit**

```bash
git add config/ tests/__init__.py
git rm config.py
git commit -m "refactor: migrate config.py into config/ package"
```

---

### Task 2: Camera package with friendly error handling

**Files:**
- Create: `camera/__init__.py`
- Create: `camera/capture.py`
- Test: `tests/test_camera_capture.py`
- Modify: `main.py:56-67` (replace the inline `cv2.VideoCapture` setup with a call to `camera.capture.open_camera()`)

**Interfaces:**
- Consumes: `config.CAMERA_INDEX`, `config.FRAME_WIDTH`, `config.FRAME_HEIGHT`.
- Produces: `camera.capture.open_camera(camera_index=None) -> cv2.VideoCapture`, raising `camera.capture.CameraError(message: str)` (a plain `Exception` subclass) instead of the old bare `RuntimeError`, with a message that distinguishes "camera not found" from "camera found but busy/permission-denied" where OpenCV's return value allows it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_camera_capture.py
import numpy as np
import pytest

import config
from camera.capture import open_camera, CameraError


class _FakeCapOpen:
    def isOpened(self):
        return True
    def set(self, *a, **kw):
        pass
    def release(self):
        pass


class _FakeCapClosed:
    def isOpened(self):
        return False
    def set(self, *a, **kw):
        pass
    def release(self):
        pass


def test_open_camera_success(monkeypatch):
    calls = {}
    def fake_video_capture(index, *args):
        calls["index"] = index
        calls["args"] = args
        return _FakeCapOpen()
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", fake_video_capture)
    cap = open_camera(camera_index=2)
    assert calls["index"] == 2
    assert cap.isOpened()


def test_open_camera_sets_resolution(monkeypatch):
    set_calls = []
    class RecordingCap(_FakeCapOpen):
        def set(self, prop, value):
            set_calls.append((prop, value))
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", lambda *a: RecordingCap())
    open_camera()
    import cv2
    assert (cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH) in set_calls
    assert (cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT) in set_calls


def test_open_camera_raises_friendly_error_when_closed(monkeypatch):
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", lambda *a: _FakeCapClosed())
    with pytest.raises(CameraError) as exc_info:
        open_camera(camera_index=0)
    assert "0" in str(exc_info.value)
    assert "camera" in str(exc_info.value).lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_camera_capture.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'camera'`.

- [ ] **Step 3: Implement `camera/capture.py`**

```python
# camera/capture.py
"""Webcam capture: backend selection and friendly error translation."""

import sys

import cv2

import config


class CameraError(Exception):
    """Raised when the webcam can't be opened, with a user-facing message."""


def open_camera(camera_index=None):
    """Open the webcam and configure its resolution.

    On Windows this uses the DirectShow backend (cv2.CAP_DSHOW), which
    starts up faster and avoids the auto-exposure flicker some webcams show
    under the default backend.

    Raises:
        CameraError: if the camera can't be opened — the caller should show
        this message to the user instead of letting a raw traceback appear.
    """
    index = config.CAMERA_INDEX if camera_index is None else camera_index

    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        raise CameraError(
            f"Could not open camera at index {index}. "
            "Check that no other application (Zoom, Teams, another "
            "PhantomCam instance) is using it, that the camera is "
            "connected, and that this app has camera permission."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap
```

- [ ] **Step 4: Create `camera/__init__.py`**

```python
# camera/__init__.py
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_camera_capture.py -v`
Expected: 3 passed.

- [ ] **Step 6: Update `main.py` to use the new module**

Replace `main.py:1-15` imports — add `from camera.capture import open_camera, CameraError`.

Replace `main.py:56-67`:

```python
def main():
    try:
        cap = open_camera()
    except CameraError as exc:
        print(f"[PhantomCam] {exc}")
        return
```

(This removes the old inline `cv2.VideoCapture(...)`/`cap.set(...)`/`if not cap.isOpened(): raise RuntimeError(...)` block entirely — `open_camera()` now does all of it.)

- [ ] **Step 7: Run the existing full-app integration smoke test to confirm nothing broke**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v` (only camera + config tests exist so far; expect them all green, and confirm `main.py` still imports without error)
Run: `& ".venv\Scripts\python.exe" -c "import main; print('main imports cleanly')"`
Expected: no traceback.

- [ ] **Step 8: Commit**

```bash
git add camera/ tests/test_camera_capture.py main.py
git commit -m "feat: extract camera capture into camera/ package with friendly errors"
```

---

### Task 3: Vision package — hand gesture detection

**Files:**
- Create: `vision/__init__.py`
- Create: `vision/hands.py`
- Delete: `gesture.py`
- Test: `tests/test_vision_hands.py`
- Modify: `main.py` (change `from gesture import (...)` to `from vision.hands import (...)`)

**Interfaces:**
- Consumes: `config.GESTURE_COOLDOWN_SECONDS`, `config.GESTURE_DETECT_EVERY_N_FRAMES`, `config.GESTURE_MIN_DETECTION_CONFIDENCE`, `config.GESTURE_MIN_TRACKING_CONFIDENCE`.
- Produces (unchanged from the current `gesture.py`, just at a new import path `vision.hands`): constants `OPEN_PALM`, `FIST`, `PEACE_SIGN`, `NONE`, `ACTION_INVISIBLE_ON`, `ACTION_INVISIBLE_OFF`, `ACTION_RECALIBRATE`; functions `classify_hand(landmarks) -> str`; class `GestureDetector` with `.process(frame_bgr) -> (gesture: str, action: str|None)`, `.draw_landmarks(frame_bgr)`, `.close()`.

- [ ] **Step 1: Create `vision/hands.py` as a verbatim move of the current `gesture.py`**

```python
# vision/hands.py
"""Hand landmark detection, gesture classification, and debounce."""

import time

import cv2
import mediapipe as mp

import config

OPEN_PALM = "OPEN_PALM"
FIST = "FIST"
PEACE_SIGN = "PEACE_SIGN"
NONE = "NONE"

ACTION_INVISIBLE_ON = "INVISIBLE_ON"
ACTION_INVISIBLE_OFF = "INVISIBLE_OFF"
ACTION_RECALIBRATE = "RECALIBRATE"

_GESTURE_TO_ACTION = {
    OPEN_PALM: ACTION_INVISIBLE_ON,
    FIST: ACTION_INVISIBLE_OFF,
    PEACE_SIGN: ACTION_RECALIBRATE,
}

# Landmark indices (MediaPipe Hands, 21 points)
_TIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}
_PIP_IDS = {
    "thumb": 2,  # IP joint for the thumb
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18,
}


def _finger_extended(name, landmarks):
    tip = landmarks[_TIP_IDS[name]]
    pip = landmarks[_PIP_IDS[name]]
    if name == "thumb":
        return tip.x < pip.x if landmarks[17].x < landmarks[5].x else tip.x > pip.x
    return tip.y < pip.y


def classify_hand(landmarks):
    """Classify a single hand's 21 landmarks into a named gesture.

    - OPEN_PALM: all 5 fingers extended
    - FIST: no fingers extended
    - PEACE_SIGN: only index + middle extended (thumb, ring, pinky curled)
    - NONE: anything else
    """
    thumb, index, middle, ring, pinky = (
        _finger_extended(name, landmarks)
        for name in ("thumb", "index", "middle", "ring", "pinky")
    )
    count = sum((thumb, index, middle, ring, pinky))

    if count == 5:
        return OPEN_PALM
    if count == 0:
        return FIST
    if index and middle and not thumb and not ring and not pinky:
        return PEACE_SIGN
    return NONE


class GestureDetector:
    """Wraps MediaPipe Hands, applies debounce, and exposes gesture actions."""

    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=config.GESTURE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.GESTURE_MIN_TRACKING_CONFIDENCE,
        )
        self._frame_counter = 0
        self._last_toggle_time = 0.0
        self._last_gesture = NONE
        self._last_landmarks = None
        # The gesture an action was last fired for, so holding a pose (or
        # re-entering frame still mid-pose, e.g. right after a recalibration
        # that took several seconds — well past the cooldown window) can't
        # keep re-firing the same action every time the cooldown rolls over.
        self._armed_gesture = None

    def close(self):
        self._hands.close()

    def _cooldown_expired(self):
        return (time.time() - self._last_toggle_time) >= config.GESTURE_COOLDOWN_SECONDS

    def process(self, frame_bgr):
        """Run detection (throttled) and return (gesture, action).

        action is one of ACTION_INVISIBLE_ON, ACTION_INVISIBLE_OFF,
        ACTION_RECALIBRATE, or None (no action this frame).
        """
        self._frame_counter += 1
        run_detection = (self._frame_counter % config.GESTURE_DETECT_EVERY_N_FRAMES) == 0

        if run_detection:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self._hands.process(rgb)
            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0].landmark
                self._last_landmarks = results.multi_hand_landmarks[0]
                self._last_gesture = classify_hand(landmarks)
            else:
                self._last_landmarks = None
                self._last_gesture = NONE

        gesture = self._last_gesture
        action = None
        if (
            gesture in _GESTURE_TO_ACTION
            and gesture != self._armed_gesture
            and self._cooldown_expired()
        ):
            action = _GESTURE_TO_ACTION[gesture]
            self._last_toggle_time = time.time()
            self._armed_gesture = gesture
        elif gesture != self._armed_gesture:
            # Pose changed (including to NONE) — re-arm so this gesture can
            # fire again the next time it's shown.
            self._armed_gesture = None

        return gesture, action

    def draw_landmarks(self, frame_bgr):
        if self._last_landmarks is not None:
            mp.solutions.drawing_utils.draw_landmarks(
                frame_bgr, self._last_landmarks, self._mp_hands.HAND_CONNECTIONS
            )
```

- [ ] **Step 2: Create `vision/__init__.py`**

```python
# vision/__init__.py
```

- [ ] **Step 3: Port the already-validated gesture tests into `tests/test_vision_hands.py`**

```python
# tests/test_vision_hands.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_vision_hands.py -v`
Expected: 6 passed.

- [ ] **Step 5: Update `main.py` imports**

Change `main.py:9-14` from:
```python
from gesture import (
    GestureDetector,
    ACTION_INVISIBLE_ON,
    ACTION_INVISIBLE_OFF,
    ACTION_RECALIBRATE,
)
```
to:
```python
from vision.hands import (
    GestureDetector,
    ACTION_INVISIBLE_ON,
    ACTION_INVISIBLE_OFF,
    ACTION_RECALIBRATE,
)
```

- [ ] **Step 6: Delete the old flat `gesture.py`**

Run: `Remove-Item "c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam\gesture.py"`

- [ ] **Step 7: Confirm `main.py` still imports cleanly**

Run: `& ".venv\Scripts\python.exe" -c "import main; print('main imports cleanly')"`
Expected: no traceback.

- [ ] **Step 8: Commit**

```bash
git add vision/ tests/test_vision_hands.py main.py
git rm gesture.py
git commit -m "refactor: migrate gesture.py into vision/hands.py"
```

---

### Task 4: Vision package — segmentation with low-frequency inference

**Files:**
- Create: `vision/segmentation.py`
- Modify: `config/settings.py` (add `SEGMENTATION_INFER_EVERY_N_FRAMES = 2`)
- Test: `tests/test_vision_segmentation.py`
- Modify: `main.py` (swap segmentation import and call the new throttled method)

**Interfaces:**
- Consumes: `config.SEGMENTATION_MODEL`, `config.MASK_THRESHOLD`, `config.MORPH_KERNEL_SIZE`, `config.MORPH_CLOSE_ITERATIONS`, `config.MORPH_OPEN_ITERATIONS`, `config.MASK_BLUR_SIZE`, `config.TEMPORAL_SMOOTHING_FACTOR`, `config.SEGMENTATION_INFER_EVERY_N_FRAMES` (new).
- Produces: class `Segmenter` with `.get_person_mask(frame_bgr) -> np.ndarray` (unchanged — always runs real inference, used directly by tests and by the new throttled wrapper), NEW method `.get_person_mask_throttled(frame_bgr) -> np.ndarray` (runs real inference only every `SEGMENTATION_INFER_EVERY_N_FRAMES`-th call, otherwise returns the cached raw mask from the last real inference — this is the "temporally propagate the mask instead of re-running inference every frame" optimization the brief asks for), `.refine_mask(raw_mask, output_size) -> np.ndarray` (unchanged), `.reset_temporal_state()` (unchanged, now also clears the throttle cache), `.close()`.

- [ ] **Step 1: Add the new config constant**

Append to `config/settings.py`, in the `# Segmentation` section:
```python
SEGMENTATION_INFER_EVERY_N_FRAMES = 2  # real inference runs on 1 of every N calls; other frames reuse the last raw mask
```

- [ ] **Step 2: Write the failing test for throttled inference**

```python
# tests/test_vision_segmentation.py
import numpy as np

import config
from vision.segmentation import Segmenter
from effects.compositing import composite  # exercised in an end-to-end test below


def _make_frame():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    frame[100:300, 250:400] = (200, 180, 160)
    return frame


def test_get_person_mask_shape_and_range():
    seg = Segmenter()
    mask = seg.get_person_mask(_make_frame())
    assert mask.shape == (360, 640)
    assert mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    seg.close()


def test_refine_mask_upscales_to_output_size():
    seg = Segmenter()
    raw = seg.get_person_mask(_make_frame())
    refined = seg.refine_mask(raw, (1280, 720))
    assert refined.shape == (720, 1280)
    assert refined.dtype == np.float32
    seg.close()


def test_throttled_inference_reuses_cached_mask_between_real_infers(monkeypatch):
    monkeypatch.setattr(config, "SEGMENTATION_INFER_EVERY_N_FRAMES", 3)
    seg = Segmenter()

    call_count = {"n": 0}
    real_get_mask = seg.get_person_mask

    def counting_get_person_mask(frame_bgr):
        call_count["n"] += 1
        return real_get_mask(frame_bgr)

    seg.get_person_mask = counting_get_person_mask

    frame = _make_frame()
    seg.get_person_mask_throttled(frame)  # frame 1: real infer (n=1)
    seg.get_person_mask_throttled(frame)  # frame 2: cached
    seg.get_person_mask_throttled(frame)  # frame 3: cached
    seg.get_person_mask_throttled(frame)  # frame 4: real infer again (n=2)

    assert call_count["n"] == 2, f"expected exactly 2 real inferences over 4 throttled calls at N=3, got {call_count['n']}"
    seg.close()


def test_throttled_inference_first_call_always_runs_real_inference():
    seg = Segmenter()
    mask = seg.get_person_mask_throttled(_make_frame())
    assert mask is not None
    assert mask.shape == (360, 640)
    seg.close()


def test_reset_temporal_state_clears_throttle_cache():
    seg = Segmenter()
    seg.get_person_mask_throttled(_make_frame())
    assert seg._cached_raw_mask is not None
    seg.reset_temporal_state()
    assert seg._cached_raw_mask is None
    assert seg.previous_mask is None
    seg.close()
```

- [ ] **Step 3: Run tests to verify the throttling tests fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_vision_segmentation.py -v`
Expected: FAIL on `test_throttled_inference_*` and `test_reset_temporal_state_clears_throttle_cache` with `AttributeError: 'Segmenter' object has no attribute 'get_person_mask_throttled'` (the first two tests will pass immediately since they only exercise the already-correct migrated `get_person_mask`/`refine_mask`, once the file exists — see next step).

- [ ] **Step 4: Implement `vision/segmentation.py`**

```python
# vision/segmentation.py
"""Person segmentation and mask refinement (compositing lives in effects/compositing.py)."""

import cv2
import mediapipe as mp
import numpy as np

import config

_MORPH_KERNEL = np.ones((config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE), np.uint8)


class Segmenter:
    """Wraps MediaPipe Selfie Segmentation and the mask refinement pipeline."""

    def __init__(self):
        self._segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=config.SEGMENTATION_MODEL
        )
        self.previous_mask = None
        self._throttle_counter = 0
        self._cached_raw_mask = None

    def close(self):
        self._segmenter.close()

    def reset_temporal_state(self):
        self.previous_mask = None
        self._cached_raw_mask = None
        self._throttle_counter = 0

    def get_person_mask(self, frame_bgr):
        """Run raw MediaPipe segmentation on a (possibly downscaled) frame.

        Returns a float32 mask (H, W) in [0, 1] at the input frame's resolution.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._segmenter.process(rgb)
        return result.segmentation_mask

    def get_person_mask_throttled(self, frame_bgr):
        """Run real inference only every SEGMENTATION_INFER_EVERY_N_FRAMES-th
        call; other calls reuse (temporally propagate) the last raw mask.

        This is a real CPU-time win for the common demo scenario of a static
        background and a person who isn't moving violently frame-to-frame —
        the expensive MediaPipe inference step is skipped most frames while
        refine_mask's own temporal smoothing keeps the visible result stable.
        """
        self._throttle_counter += 1
        run_real_inference = (
            self._cached_raw_mask is None
            or self._throttle_counter % config.SEGMENTATION_INFER_EVERY_N_FRAMES == 0
        )
        if run_real_inference:
            self._cached_raw_mask = self.get_person_mask(frame_bgr)
        return self._cached_raw_mask

    def refine_mask(self, raw_mask, output_size):
        """Apply threshold -> morphology -> feather -> temporal smoothing.

        Args:
            raw_mask: float32 (h, w) mask in [0, 1] from get_person_mask.
            output_size: (width, height) to upscale the refined mask to.

        Returns:
            float32 (H, W) smoothed mask in [0, 1] at output_size resolution.
        """
        binary_mask = (raw_mask > config.MASK_THRESHOLD).astype(np.uint8) * 255

        # Remove salt-and-pepper speckle before morphology so close/open
        # aren't fighting single-pixel noise.
        binary_mask = cv2.medianBlur(binary_mask, 5)

        binary_mask = cv2.morphologyEx(
            binary_mask, cv2.MORPH_CLOSE, _MORPH_KERNEL,
            iterations=config.MORPH_CLOSE_ITERATIONS,
        )
        binary_mask = cv2.morphologyEx(
            binary_mask, cv2.MORPH_OPEN, _MORPH_KERNEL,
            iterations=config.MORPH_OPEN_ITERATIONS,
        )
        # Slightly grow the region to reclaim thin edges (hair, fingers)
        # that MORPH_OPEN tends to erode away.
        binary_mask = cv2.dilate(binary_mask, _MORPH_KERNEL, iterations=1)

        # Feather at the small processing resolution (cheap: a fraction of
        # the pixels of the full frame), then upscale. INTER_LINEAR on an
        # already-blurred mask still yields a smooth edge at full res, at a
        # fraction of the cost of blurring the full-resolution frame.
        blur_size = config.MASK_BLUR_SIZE
        soft_mask = cv2.GaussianBlur(binary_mask, (blur_size, blur_size), 0)
        soft_mask = cv2.resize(soft_mask, output_size, interpolation=cv2.INTER_LINEAR)
        soft_mask = soft_mask.astype(np.float32) / 255.0

        if self.previous_mask is None or self.previous_mask.shape != soft_mask.shape:
            smoothed_mask = soft_mask
        else:
            alpha = config.TEMPORAL_SMOOTHING_FACTOR
            smoothed_mask = alpha * soft_mask + (1 - alpha) * self.previous_mask

        self.previous_mask = smoothed_mask
        return smoothed_mask
```

- [ ] **Step 5: Run tests to verify they all pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_vision_segmentation.py -v`
Expected: 5 passed. (`effects.compositing` is imported by the test file but not yet used by an assertion — this import will fail until Task 6. Skip that concern for now: remove the unused `from effects.compositing import composite` line from this test file since Task 6 will add its own dedicated test file instead — edit the test file to delete that import line before running.)

- [ ] **Step 6: Update `main.py` to use the package import and the throttled method**

Change `main.py:15` from:
```python
from segmentation import Segmenter, composite
```
to:
```python
from vision.segmentation import Segmenter
```
(the `composite` import moves to Task 6's `effects.compositing`).

Change `main.py:107-111` from:
```python
            if invisibility_on:
                small_frame = _resize_for_processing(frame)
                raw_mask = segmenter.get_person_mask(small_frame)
                refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
```
to:
```python
            if invisibility_on:
                small_frame = _resize_for_processing(frame)
                raw_mask = segmenter.get_person_mask_throttled(small_frame)
                refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
```

(`composite` stays referenced here; its import path gets fixed in Task 6 alongside the file move — leave it unresolved for now, Task 6 completes it. Do not run `main.py` end-to-end between Task 4 and Task 6; `import main` will fail on the `composite` name until then, which is expected and fine since Task 6 finishes it in the same work session.)

- [ ] **Step 7: Commit**

```bash
git add vision/segmentation.py config/settings.py tests/test_vision_segmentation.py main.py
git commit -m "feat: migrate segmentation + add throttled low-frequency inference"
```

---

### Task 5: Background package with lighting-quality check

**Files:**
- Create: `background/__init__.py`
- Create: `background/calibration.py`
- Delete: `background.py`
- Modify: `config/settings.py` (add `MIN_CALIBRATION_BRIGHTNESS = 40`)
- Test: `tests/test_background_calibration.py`
- Modify: `main.py` (swap import)

**Interfaces:**
- Consumes: `config.CALIBRATION_FRAMES`, `config.CALIBRATION_COUNTDOWN_SECONDS`, `config.MIN_CALIBRATION_BRIGHTNESS` (new).
- Produces: class `BackgroundManager` — same public surface as before (`.background`, `.background_f32`, `.is_ready`, `.calibrate(cap, render_countdown_frame=None)`), plus a new read-only attribute `.lighting_warning: str | None` set after `.calibrate()` runs, non-`None` when the captured background's mean brightness is below `config.MIN_CALIBRATION_BRIGHTNESS` (mirrors the brief's "insufficient lighting" error-handling requirement — surfaced as a warning string the UI can display rather than a hard failure, since a dim room is usable, just lower quality). `.calibrate()` also now briefly re-invokes `render_countdown_frame` with a `"Background ready."` message after computing the median — the brief's guided-calibration feature spec lists this as the third required message alongside "Step out of frame" and "Capturing background...", and the current implementation stops at the second one.

- [ ] **Step 1: Add the new config constants**

Append to `config/settings.py`, in the `# Background calibration` section:
```python
MIN_CALIBRATION_BRIGHTNESS = 40  # mean pixel value (0-255) below which we warn the room is too dark
CALIBRATION_READY_DISPLAY_SECONDS = 1.0  # how long the "Background ready." message stays on screen
```

- [ ] **Step 2: Write the failing test**

```python
# tests/test_background_calibration.py
import numpy as np

import config
from background.calibration import BackgroundManager


class _FakeCap:
    def __init__(self, brightness):
        self.frame = np.full((10, 10, 3), brightness, dtype=np.uint8)
    def read(self):
        return True, self.frame.copy()


def test_calibrate_computes_median_robust_to_outliers(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 10)

    base = np.full((10, 10, 3), 100, dtype=np.uint8)
    frames = []
    for i in range(10):
        f = base.copy()
        if i % 4 == 0:
            f[:] = 250  # transient outlier
        frames.append(f)

    class OutlierCap:
        def __init__(self):
            self.i = 0
        def read(self):
            f = frames[self.i % len(frames)]
            self.i += 1
            return True, f.copy()

    bm = BackgroundManager()
    bg = bm.calibrate(OutlierCap(), render_countdown_frame=None)
    assert abs(int(bg[0, 0, 0]) - 100) < 5
    assert bm.is_ready
    assert bm.background_f32.dtype == np.float32


def test_calibrate_sets_no_lighting_warning_when_bright_enough(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "MIN_CALIBRATION_BRIGHTNESS", 40)

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=None)
    assert bm.lighting_warning is None


def test_calibrate_sets_lighting_warning_when_too_dark(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "MIN_CALIBRATION_BRIGHTNESS", 40)

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=10), render_countdown_frame=None)
    assert bm.lighting_warning is not None
    assert "dark" in bm.lighting_warning.lower() or "light" in bm.lighting_warning.lower()


def test_render_callback_does_not_corrupt_stored_frames(monkeypatch):
    """Regression test: the calibration overlay used to be drawn in-place
    onto the very frame object stored as a background sample, permanently
    baking the dark dimming overlay into the reference background."""
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 10)

    def mutate_in_place(frame, message):
        frame[:] = 0  # simulate a careless renderer overwriting the frame
        return False

    bm = BackgroundManager()
    bg = bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=mutate_in_place)
    assert abs(int(bg[0, 0, 0]) - 150) < 5, "renderer mutating its argument must not corrupt the stored background"


def test_calibrate_shows_background_ready_message(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "CALIBRATION_READY_DISPLAY_SECONDS", 0.05)

    messages = []

    def record(frame, message):
        messages.append(message)
        return False

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=record)
    assert any("ready" in m.lower() for m in messages), (
        f"expected a 'Background ready.' message among the render callback calls, got: {messages}"
    )
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_background_calibration.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'background.calibration'`.

- [ ] **Step 4: Implement `background/calibration.py`**

```python
# background/calibration.py
"""Background capture, storage, calibration, and lighting-quality check."""

import time

import cv2
import numpy as np

import config


class BackgroundManager:
    """Owns the reference background image and the calibration routine."""

    def __init__(self):
        self.background = None
        self.background_f32 = None  # cached float32 copy, for fast per-frame compositing
        self.lighting_warning = None

    @property
    def is_ready(self):
        return self.background is not None

    def calibrate(self, cap, render_countdown_frame=None):
        """Run the full calibration flow: countdown, capture N frames, take median.

        Args:
            cap: an opened cv2.VideoCapture.
            render_countdown_frame: optional callback(frame, message) -> None,
                used to display countdown/capture progress via the live UI.
                Callers must treat `frame` as read-only-in-effect: the same
                array object is stored as a calibration sample, so mutating
                it in place would corrupt the reference background.

        Returns:
            The computed background image (H, W, 3) uint8.
        """
        self._run_countdown(cap, render_countdown_frame)
        frames = self._capture_frames(cap, render_countdown_frame)
        self.background = self._compute_median(frames)
        self.background_f32 = self.background.astype(np.float32)
        self.lighting_warning = self._check_lighting(self.background)
        self._show_ready_message(cap, render_countdown_frame)
        return self.background

    def _show_ready_message(self, cap, render_countdown_frame):
        if render_countdown_frame is None:
            return
        start = time.time()
        while time.time() - start < config.CALIBRATION_READY_DISPLAY_SECONDS:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            stop = render_countdown_frame(frame, "Background ready.")
            if stop:
                break

    def _run_countdown(self, cap, render_countdown_frame):
        start = time.time()
        duration = config.CALIBRATION_COUNTDOWN_SECONDS
        while True:
            elapsed = time.time() - start
            remaining = duration - elapsed
            if remaining <= 0:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            seconds_left = int(remaining) + 1
            if render_countdown_frame is not None:
                message = f"Step out of frame. Capturing background in {seconds_left}..."
                stop = render_countdown_frame(frame, message)
                if stop:
                    break

    def _capture_frames(self, cap, render_countdown_frame):
        frames = []
        while len(frames) < config.CALIBRATION_FRAMES:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            frames.append(frame)
            if render_countdown_frame is not None:
                message = f"Capturing background... {len(frames)}/{config.CALIBRATION_FRAMES}"
                # Pass a copy: the render callback draws HUD/overlay text in
                # place, and `frame` is the exact array stored in `frames`
                # above — mutating it would burn the overlay into the
                # reference background used for compositing.
                render_countdown_frame(frame.copy(), message)
        return frames

    @staticmethod
    def _compute_median(frames):
        stack = np.stack(frames, axis=0)
        median = np.median(stack, axis=0).astype(np.uint8)
        return median

    @staticmethod
    def _check_lighting(background):
        mean_brightness = float(np.mean(background))
        if mean_brightness < config.MIN_CALIBRATION_BRIGHTNESS:
            return (
                f"Room looks dark (avg brightness {mean_brightness:.0f}/255). "
                "Segmentation quality may suffer — add more light and recapture with R."
            )
        return None
```

- [ ] **Step 5: Create `background/__init__.py`**

```python
# background/__init__.py
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_background_calibration.py -v`
Expected: 5 passed.

- [ ] **Step 7: Update `main.py` import**

Change `main.py:8` from:
```python
from background import BackgroundManager
```
to:
```python
from background.calibration import BackgroundManager
```

- [ ] **Step 8: Delete the old flat `background.py`**

Run: `Remove-Item "c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam\background.py"`

- [ ] **Step 9: Commit**

```bash
git add background/ config/settings.py tests/test_background_calibration.py main.py
git rm background.py
git commit -m "feat: migrate background.py into background/ package, add lighting-quality warning"
```

---

### Task 6: Effects package — compositing

**Files:**
- Create: `effects/__init__.py`
- Create: `effects/compositing.py`
- Delete: `segmentation.py` (now fully migrated: `Segmenter` moved to `vision/segmentation.py` in Task 4, `composite` moves here)
- Test: `tests/test_effects_compositing.py`
- Modify: `main.py` (fix the `composite` import left dangling since Task 4)

**Interfaces:**
- Consumes: nothing new.
- Produces: `effects.compositing.composite(live_frame: np.ndarray, background_f32: np.ndarray, mask: np.ndarray) -> np.ndarray` — identical signature and behavior to the current `segmentation.composite`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_effects_compositing.py
import numpy as np

from effects.compositing import composite


def test_mask_one_yields_pure_background():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.ones((H, W), dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 200)


def test_mask_zero_yields_pure_live_frame():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 50)


def test_mask_half_yields_average():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.full((H, W), 0.5, dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 125, atol=1)


def test_output_shape_and_dtype():
    H, W = 720, 1280
    live = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    bg_f32 = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8).astype(np.float32)
    mask = np.random.rand(H, W).astype(np.float32)
    out = composite(live, bg_f32, mask)
    assert out.shape == (H, W, 3)
    assert out.dtype == np.uint8
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_effects_compositing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'effects'`.

- [ ] **Step 3: Implement `effects/compositing.py`**

```python
# effects/compositing.py
"""Background compositing: blend the reference background into the person mask."""

import cv2
import numpy as np


def composite(live_frame, background_f32, mask):
    """Blend background into the person area defined by `mask`.

    output = background * mask + live_frame * (1 - mask)

    Args:
        live_frame: (H, W, 3) uint8.
        background_f32: (H, W, 3) float32, same shape as live_frame. The
            background only changes on (re)calibration, so callers should
            pass a pre-converted float32 copy (see BackgroundManager) rather
            than casting a uint8 background on every frame.
        mask: (H, W) float32 in [0, 1].

    Returns:
        (H, W, 3) uint8 composited frame.
    """
    # cv2's arithmetic ops are noticeably faster here than the equivalent
    # numpy broadcast math, and convertScaleAbs clips to [0, 255] instead of
    # wrapping on floating-point rounding past the boundary.
    mask_3ch = cv2.merge([mask, mask, mask])
    live_f32 = live_frame.astype(np.float32)
    diff = cv2.subtract(background_f32, live_f32)
    scaled = cv2.multiply(diff, mask_3ch)
    blended = cv2.add(live_f32, scaled)
    return cv2.convertScaleAbs(blended)
```

- [ ] **Step 4: Create `effects/__init__.py`**

```python
# effects/__init__.py
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_effects_compositing.py -v`
Expected: 4 passed.

- [ ] **Step 6: Fix the `main.py` import left dangling since Task 4**

Change `main.py:15` (currently `from vision.segmentation import Segmenter`) to add the compositing import alongside it:
```python
from vision.segmentation import Segmenter
from effects.compositing import composite
```

- [ ] **Step 7: Remove the now-fully-superseded import line from `tests/test_vision_segmentation.py`**

Delete this line from `tests/test_vision_segmentation.py` (added speculatively in Task 4, now redundant since this file has its own dedicated tests):
```python
from effects.compositing import composite  # exercised in an end-to-end test below
```

- [ ] **Step 8: Delete the old flat `segmentation.py`**

Run: `Remove-Item "c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam\segmentation.py"`

- [ ] **Step 9: Confirm `main.py` imports cleanly end-to-end for the first time since Task 4**

Run: `& ".venv\Scripts\python.exe" -c "import main; print('main imports cleanly')"`
Expected: no traceback.

Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: all tests across all files so far pass (config/camera/vision.hands/vision.segmentation/background/effects.compositing).

- [ ] **Step 10: Commit**

```bash
git add effects/ tests/test_effects_compositing.py tests/test_vision_segmentation.py main.py
git rm segmentation.py
git commit -m "feat: migrate composite() into effects/compositing.py"
```

---

### Task 7: Effects package — activate/deactivate transition

**Files:**
- Create: `effects/transitions.py`
- Modify: `config/settings.py` (add `TRANSITION_GLOW_COLOR`)
- Test: `tests/test_effects_transitions.py`
- Modify: `main.py` (replace the plain `cv2.addWeighted` blend with the new transition effect)

**Interfaces:**
- Consumes: `config.TRANSITION_FRAMES`, `config.COLOR_MUTED`, `config.TRANSITION_GLOW_COLOR` (new).
- Produces: `effects.transitions.apply_transition(invisible_frame: np.ndarray, normal_frame: np.ndarray, refined_mask: np.ndarray | None, blend_factor: float) -> np.ndarray`. `blend_factor` is the existing 0.0→1.0 (activating) or 1.0→0.0 (deactivating) ramp already computed in `main.py`. When `blend_factor` is exactly 0.0 or 1.0 (steady state), returns the appropriate frame unmodified with no glow — brief explicitly warns "the final invisible state should remain clean and realistic" and "do not overuse effects." When `0 < blend_factor < 1` (mid-transition), blends the two frames as before AND adds a thin glow along the mask's edge band, intensity scaled by `sin(blend_factor * pi)` so it's zero at both ends of the transition and peaks in the middle — a visible "energy" pulse without ever appearing during steady invisible/visible states. `refined_mask` may be `None` (deactivating from a non-invisible state has no mask); the function must handle that without erroring, falling back to a plain cross-fade with no glow.

- [ ] **Step 1: Add the new config constant**

Append to `config/settings.py`, in the `# Transition effect` section:
```python
TRANSITION_GLOW_COLOR = (255, 210, 120)  # BGR — soft cyan-white edge glow during activate/deactivate
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_effects_transitions.py
import numpy as np

from effects.transitions import apply_transition


def _frames():
    H, W = 100, 100
    invisible = np.full((H, W, 3), 200, dtype=np.uint8)
    normal = np.full((H, W, 3), 50, dtype=np.uint8)
    mask = np.zeros((H, W), dtype=np.float32)
    mask[30:70, 30:70] = 1.0
    return invisible, normal, mask


def test_blend_factor_zero_returns_normal_frame_unmodified():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=0.0)
    assert np.array_equal(out, normal), "steady OFF state must show the plain normal frame, no glow"


def test_blend_factor_one_returns_invisible_frame_unmodified():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=1.0)
    assert np.array_equal(out, invisible), "steady ON state must show the plain invisible frame, no glow"


def test_mid_transition_differs_from_plain_crossfade():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=0.5)
    import cv2
    plain_crossfade = cv2.addWeighted(invisible, 0.5, normal, 0.5, 0)
    assert not np.array_equal(out, plain_crossfade), "mid-transition should add a visible glow, not just a plain crossfade"
    assert out.shape == invisible.shape and out.dtype == np.uint8


def test_mid_transition_glow_fades_back_out_near_the_edges():
    """Glow intensity follows sin(blend_factor * pi): small near 0.05/0.95, larger near 0.5."""
    invisible, normal, mask = _frames()
    out_near_start = apply_transition(invisible, normal, mask, blend_factor=0.05)
    out_middle = apply_transition(invisible, normal, mask, blend_factor=0.5)
    import cv2
    crossfade_near_start = cv2.addWeighted(invisible, 0.05, normal, 0.95, 0)
    crossfade_middle = cv2.addWeighted(invisible, 0.5, normal, 0.5, 0)
    diff_near_start = np.abs(out_near_start.astype(int) - crossfade_near_start.astype(int)).mean()
    diff_middle = np.abs(out_middle.astype(int) - crossfade_middle.astype(int)).mean()
    assert diff_middle > diff_near_start, "glow contribution should be larger mid-transition than near the edges"


def test_handles_none_mask_without_erroring():
    invisible, normal, _ = _frames()
    out = apply_transition(invisible, normal, None, blend_factor=0.5)
    assert out.shape == invisible.shape and out.dtype == np.uint8
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_effects_transitions.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'effects.transitions'`.

- [ ] **Step 4: Implement `effects/transitions.py`**

```python
# effects/transitions.py
"""Visual transition applied while invisibility is activating/deactivating.

Steady states (fully visible or fully invisible) are rendered with zero
extra effect — the brief is explicit that the disappearance itself should
be the impressive part, not a flashy overlay. The glow exists only inside
the ~TRANSITION_FRAMES-frame ramp between states.
"""

import math

import cv2
import numpy as np

import config


def apply_transition(invisible_frame, normal_frame, refined_mask, blend_factor):
    """Cross-fade invisible_frame and normal_frame, with a brief edge glow.

    Args:
        invisible_frame: (H, W, 3) uint8 — the fully-composited "person gone" frame.
        normal_frame: (H, W, 3) uint8 — the plain live camera frame.
        refined_mask: (H, W) float32 in [0, 1], or None if unavailable
            (e.g. transitioning out from a state with no active mask).
        blend_factor: 0.0 (fully normal) .. 1.0 (fully invisible).

    Returns:
        (H, W, 3) uint8 frame.
    """
    if blend_factor <= 0.0:
        return normal_frame
    if blend_factor >= 1.0:
        return invisible_frame

    base = cv2.addWeighted(invisible_frame, blend_factor, normal_frame, 1.0 - blend_factor, 0)

    if refined_mask is None:
        return base

    # sin(blend_factor * pi) is 0 at blend_factor=0 and 1, peaks at 0.5 —
    # the glow "pulses" through the transition and is never visible in the
    # steady states (which return early above anyway).
    glow_strength = math.sin(blend_factor * math.pi)
    if glow_strength <= 0.001:
        return base

    binary = (refined_mask > 0.5).astype(np.uint8) * 255
    dilated = cv2.dilate(binary, np.ones((9, 9), np.uint8), iterations=1)
    eroded = cv2.erode(binary, np.ones((9, 9), np.uint8), iterations=1)
    edge_band = cv2.subtract(dilated, eroded).astype(np.float32) / 255.0

    glow_color = np.array(config.TRANSITION_GLOW_COLOR, dtype=np.float32)
    glow_layer = np.zeros_like(base, dtype=np.float32)
    glow_layer[:] = glow_color
    edge_band_3ch = cv2.merge([edge_band, edge_band, edge_band]) * glow_strength

    base_f32 = base.astype(np.float32)
    out = base_f32 + (glow_layer - base_f32) * edge_band_3ch
    return cv2.convertScaleAbs(out)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_effects_transitions.py -v`
Expected: 5 passed.

- [ ] **Step 6: Wire it into `main.py`**

Add to the imports:
```python
from effects.transitions import apply_transition
```

Replace `main.py:107-121`:
```python
            if invisibility_on:
                small_frame = _resize_for_processing(frame)
                raw_mask = segmenter.get_person_mask_throttled(small_frame)
                refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
                blend_factor = min(1.0, blend_factor + 1.0 / config.TRANSITION_FRAMES)
            else:
                invisible_frame = frame
                refined_mask = None
                segmenter.reset_temporal_state()
                blend_factor = max(0.0, blend_factor - 1.0 / config.TRANSITION_FRAMES)

            output = apply_transition(invisible_frame, frame, refined_mask, blend_factor)
```

(This removes the old inline `if 0.0 < blend_factor < 1.0: output = cv2.addWeighted(...) else: output = invisible_frame` block — `apply_transition` now owns that decision, plus the glow.)

- [ ] **Step 7: Run the full test suite**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: all pass.

Run: `& ".venv\Scripts\python.exe" -c "import main; print('main imports cleanly')"`
Expected: no traceback.

- [ ] **Step 8: Commit**

```bash
git add effects/transitions.py config/settings.py tests/test_effects_transitions.py main.py
git commit -m "feat: add glow transition effect for invisibility activate/deactivate"
```

---

### Task 8: UI package — futuristic HUD

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/hud.py`
- Modify: `config/settings.py` (add HUD accent color + panel constants)
- Test: `tests/test_ui_hud.py`

**Interfaces:**
- Consumes: `config.PROJECT_NAME`, `config.COLOR_MUTED`, new `config.COLOR_ACCENT`, `config.COLOR_OK`, `config.COLOR_WARN`.
- Produces: `ui.hud.draw_full_hud(frame, *, fps: float, invisibility_on: bool, gesture: str, camera_active: bool, hand_tracking_active: bool, segmentation_active: bool, low_fps: bool) -> np.ndarray` (mutates and returns `frame`; does not read or write any global state, purely a function of its arguments so it's trivially testable). Matches the brief's ASCII mock: title top-left, FPS top-right, three status dots left, invisibility state + gesture hint right.

- [ ] **Step 1: Add new config constants**

Append to `config/settings.py`, replacing the current single `# UI` block with:
```python
# UI (BGR) — futuristic but restrained: thin lines, translucent panels, one accent color
COLOR_BLACK = (0, 0, 0)
COLOR_MUTED = (225, 225, 225)      # soft off-white for body text
COLOR_ACCENT = (255, 210, 120)     # soft cyan-white accent (title, active-state highlights)
COLOR_OK = (140, 235, 140)         # status-dot green (muted, not neon)
COLOR_WARN = (110, 140, 235)       # status-dot amber/red (muted, BGR so this reads warm on screen)
CALIBRATION_OVERLAY_ALPHA = 0.35   # dimming strength during background capture
HUD_PANEL_ALPHA = 0.35             # translucency of HUD glass panels

LOW_FPS_THRESHOLD = 15             # below this, the full HUD shows a "Low FPS" tag
```

(Note: this replaces the existing `# UI` block in `config/settings.py` — same section, expanded. `COLOR_BLACK`/`COLOR_MUTED`/`CALIBRATION_OVERLAY_ALPHA` keep their prior values unchanged so `ui/onboarding.py` in Task 9, which reuses them, doesn't need any changes.)

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_ui_hud.py
import numpy as np

from ui.hud import draw_full_hud


def _blank_frame():
    return np.full((720, 1280, 3), 40, dtype=np.uint8)


def test_returns_frame_of_same_shape():
    frame = _blank_frame()
    out = draw_full_hud(
        frame, fps=27.5, invisibility_on=True, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_draws_something_visible_on_a_blank_frame():
    frame = _blank_frame()
    out = draw_full_hud(
        frame.copy(), fps=27.5, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=False, segmentation_active=False,
        low_fps=False,
    )
    assert not np.array_equal(out, frame), "HUD must actually draw something onto the frame"


def test_invisibility_on_and_off_render_differently():
    frame = _blank_frame()
    out_on = draw_full_hud(
        frame.copy(), fps=30, invisibility_on=True, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    out_off = draw_full_hud(
        frame.copy(), fps=30, invisibility_on=False, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    assert not np.array_equal(out_on, out_off), "ON vs OFF must be visually distinguishable"


def test_low_fps_flag_changes_output():
    frame = _blank_frame()
    normal = draw_full_hud(
        frame.copy(), fps=10, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    flagged = draw_full_hud(
        frame.copy(), fps=10, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=True,
    )
    assert not np.array_equal(normal, flagged), "the low_fps flag must visibly change the HUD (e.g. a warning tag)"


def test_does_not_crash_on_every_gesture_value():
    from vision.hands import OPEN_PALM, FIST, PEACE_SIGN, NONE
    for gesture in (OPEN_PALM, FIST, PEACE_SIGN, NONE):
        frame = _blank_frame()
        out = draw_full_hud(
            frame, fps=25, invisibility_on=False, gesture=gesture,
            camera_active=True, hand_tracking_active=True, segmentation_active=True,
            low_fps=False,
        )
        assert out.shape == frame.shape
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_ui_hud.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ui'`.

- [ ] **Step 4: Implement `ui/hud.py`**

```python
# ui/hud.py
"""Futuristic full HUD — title, FPS, subsystem status dots, invisibility state, gesture hint."""

import cv2

import config
from vision.hands import OPEN_PALM, FIST, PEACE_SIGN, NONE

_GESTURE_LABELS = {
    OPEN_PALM: "OPEN PALM",
    FIST: "FIST",
    PEACE_SIGN: "PEACE SIGN",
    NONE: "—",
}


def _panel(frame, x, y, w, h, alpha=config.HUD_PANEL_ALPHA):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), config.COLOR_BLACK, thickness=-1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), config.COLOR_ACCENT, thickness=1)


def draw_full_hud(frame, *, fps, invisibility_on, gesture, camera_active,
                   hand_tracking_active, segmentation_active, low_fps):
    """Draw the full "developer/judge" HUD in place on `frame` and return it."""
    h, w = frame.shape[:2]

    # Top bar: title + FPS
    _panel(frame, 0, 0, w, 44, alpha=0.45)
    cv2.putText(frame, config.PROJECT_NAME.upper(), (18, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, config.COLOR_ACCENT, 1, cv2.LINE_AA)
    fps_text = f"FPS: {fps:.0f}"
    (tw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    fps_color = config.COLOR_WARN if low_fps else config.COLOR_MUTED
    cv2.putText(frame, fps_text, (w - tw - 18, 29),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, fps_color, 1, cv2.LINE_AA)
    if low_fps:
        warn_text = "LOW FPS"
        (ww, _), _ = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, warn_text, (w - tw - ww - 34, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COLOR_WARN, 1, cv2.LINE_AA)

    # Left panel: subsystem status dots
    panel_w, panel_h = 240, 96
    px, py = 16, h - panel_h - 16
    _panel(frame, px, py, panel_w, panel_h)
    rows = [
        ("CAMERA ACTIVE", camera_active),
        ("HAND TRACKING", hand_tracking_active),
        ("PERSON SEGMENTATION", segmentation_active),
    ]
    for i, (label, active) in enumerate(rows):
        y = py + 26 + i * 26
        dot_color = config.COLOR_OK if active else config.COLOR_WARN
        cv2.circle(frame, (px + 16, y - 5), 5, dot_color, -1)
        cv2.putText(frame, label, (px + 32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    config.COLOR_MUTED, 1, cv2.LINE_AA)

    # Right panel: invisibility state + gesture hint
    rp_w, rp_h = 260, 76
    rx, ry = w - rp_w - 16, h - rp_h - 16
    _panel(frame, rx, ry, rp_w, rp_h)
    state_text = "PHANTOM MODE: ACTIVE" if invisibility_on else "PHANTOM MODE: STANDBY"
    state_color = config.COLOR_ACCENT if invisibility_on else config.COLOR_MUTED
    cv2.putText(frame, state_text, (rx + 14, ry + 28), cv2.FONT_HERSHEY_DUPLEX,
                0.55, state_color, 1, cv2.LINE_AA)
    gesture_label = _GESTURE_LABELS.get(gesture, "—")
    cv2.putText(frame, f"Gesture: {gesture_label}", (rx + 14, ry + 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COLOR_MUTED, 1, cv2.LINE_AA)

    return frame
```

- [ ] **Step 5: Create `ui/__init__.py`**

```python
# ui/__init__.py
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_ui_hud.py -v`
Expected: 5 passed.

- [ ] **Step 7: Commit**

```bash
git add ui/hud.py config/settings.py tests/test_ui_hud.py
git commit -m "feat: add futuristic full HUD (ui/hud.py)"
```

---

### Task 9: UI package — onboarding, Demo Mode, and calibration overlay migration

**Files:**
- Create: `ui/onboarding.py`
- Test: `tests/test_ui_onboarding.py`
- Modify: `main.py` (delete the now-migrated `draw_calibration_overlay`/`draw_status` functions, import from `ui.onboarding`/`ui.hud` instead, add `D` key handling and FPS tracking, dispatch between demo/full HUD)

**Interfaces:**
- Consumes: `config.COLOR_BLACK`, `config.COLOR_MUTED`, `config.CALIBRATION_OVERLAY_ALPHA`.
- Produces: `ui.onboarding.draw_calibration_overlay(frame, message) -> np.ndarray` (unchanged behavior from the current `main.py` version — never mutates its input), `ui.onboarding.draw_demo_status(frame, invisibility_on) -> np.ndarray` (the prior minimal "just an 'Invisible' label, nothing when OFF" HUD — reused verbatim as the Demo Mode renderer, since that minimal look is exactly what the brief's Demo Mode feature asks for: "make the interface cleaner and hide unnecessary technical information").

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ui_onboarding.py
import numpy as np

from ui.onboarding import draw_calibration_overlay, draw_demo_status


def test_calibration_overlay_does_not_mutate_input():
    """Regression test: this overlay used to be drawn in-place, which
    corrupted background.py's stored calibration samples (same array object)."""
    frame = np.full((100, 100, 3), 150, dtype=np.uint8)
    original = frame.copy()
    draw_calibration_overlay(frame, "Capturing background... 3/30")
    assert np.array_equal(frame, original), "must not mutate the input frame in place"


def test_calibration_overlay_returns_dimmed_frame():
    frame = np.full((100, 100, 3), 150, dtype=np.uint8)
    out = draw_calibration_overlay(frame, "Capturing background... 3/30")
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_demo_status_shows_nothing_when_not_invisible():
    frame = np.full((100, 100, 3), 40, dtype=np.uint8)
    out = draw_demo_status(frame.copy(), invisibility_on=False)
    assert np.array_equal(out, frame), "demo mode must stay clean (no label) when not invisible"


def test_demo_status_shows_label_when_invisible():
    frame = np.full((100, 100, 3), 40, dtype=np.uint8)
    out = draw_demo_status(frame.copy(), invisibility_on=True)
    assert not np.array_equal(out, frame), "demo mode must show a subtle label while invisible"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_ui_onboarding.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ui.onboarding'`.

- [ ] **Step 3: Implement `ui/onboarding.py`**

```python
# ui/onboarding.py
"""Guided calibration overlay and the minimal Demo Mode status line."""

import cv2

import config


def draw_calibration_overlay(frame, message):
    """Dim the frame and show countdown/progress text during background capture.

    Never mutates the caller's array in place: during background capture this
    same frame object is also stored as a calibration sample, and an in-place
    overlay would get permanently baked into the reference background used
    for compositing.
    """
    h, w = frame.shape[:2]
    display = frame.copy()
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), config.COLOR_BLACK, -1)
    cv2.addWeighted(overlay, config.CALIBRATION_OVERLAY_ALPHA, display,
                     1 - config.CALIBRATION_OVERLAY_ALPHA, 0, dst=display)
    cv2.putText(display, "Capturing background", (w // 2 - 160, h // 2 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, config.COLOR_MUTED, 2, cv2.LINE_AA)
    cv2.putText(display, message, (w // 2 - 160, h // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_MUTED, 1, cv2.LINE_AA)
    return display


def draw_demo_status(frame, invisibility_on):
    """Demo Mode's minimal status line — a single muted label, shown only
    while invisibility is active, nothing otherwise. This is deliberately
    the same minimal look as PhantomCam's earlier non-demo HUD: hides all
    technical status for a clean on-stage presentation."""
    if not invisibility_on:
        return frame
    h, w = frame.shape[:2]
    pos = (20, h - 20)
    cv2.putText(frame, "Invisible", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                config.COLOR_BLACK, 3, cv2.LINE_AA)
    cv2.putText(frame, "Invisible", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                config.COLOR_MUTED, 1, cv2.LINE_AA)
    return frame
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_ui_onboarding.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/onboarding.py tests/test_ui_onboarding.py
git commit -m "feat: add ui/onboarding.py (calibration overlay + Demo Mode status line)"
```

---

### Task 10: Main controller rewrite — wire everything together, remaining error handling, FPS tracking, Demo Mode key

**Files:**
- Modify: `main.py` (full rewrite of the file body, using every package from Tasks 1–9)
- Test: `tests/test_integration_main.py`

**Interfaces:**
- Consumes: every module produced by Tasks 1–9.
- Produces: `main.main()` — same entry point contract as before (no return value; runs until `Q`/`ESC` or the camera read fails), now with: Demo Mode toggle on `D` (starts OFF — full HUD is the default so a judge inspecting the code/README sees the "real product" HUD first; press `D` before the actual on-stage demo to switch to the clean minimal look), an internal FPS counter (EMA-smoothed, always computed even when hidden, since Task 8's `low_fps` flag and README's performance claims both need a real number), and try/except guards around gesture-detector/segmenter construction (model load failure) and around the per-frame segmentation call (segmentation failure falls back to `invisibility_on = False` plus a one-line console warning instead of crashing).

- [ ] **Step 1: Write the failing integration tests**

```python
# tests/test_integration_main.py
import numpy as np

import main as m


class _FakeCap:
    def __init__(self):
        self.opened = True
        self.frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self.frame[200:600, 400:900] = (200, 180, 160)

    def isOpened(self):
        return self.opened

    def set(self, *a, **kw):
        pass

    def read(self):
        return True, self.frame.copy()

    def release(self):
        self.opened = False


def _stub_calibrate(self, cap, render_countdown_frame=None):
    """Replaces BackgroundManager.calibrate for these tests. The real
    calibrate() drives its own cv2.waitKey loop (once per captured frame,
    plus once per "Background ready." display frame) through the exact
    same mocked cv2.waitKey the main loop's key handling uses below — so a
    hand-counted key list would silently get consumed by calibration
    instead of the main loop, testing nothing. Calibration mechanics are
    already covered by tests/test_background_calibration.py; these tests
    only care about main.py's own orchestration, so calibration is
    instant and consumes zero keys here."""
    self.background = np.full((720, 1280, 3), 100, dtype=np.uint8)
    self.background_f32 = self.background.astype(np.float32)
    self.lighting_warning = None
    return self.background


def _install_fake_cv2(monkeypatch, keys):
    key_iter = iter(keys)

    def fake_waitkey(delay):
        try:
            return next(key_iter)
        except StopIteration:
            return ord('q')

    monkeypatch.setattr(m, "open_camera", lambda: _FakeCap())
    monkeypatch.setattr(m.BackgroundManager, "calibrate", _stub_calibrate)
    monkeypatch.setattr(m.cv2, "namedWindow", lambda name: None)
    monkeypatch.setattr(m.cv2, "imshow", lambda name, frame: None)
    monkeypatch.setattr(m.cv2, "waitKey", fake_waitkey)


def test_full_session_manual_toggle_and_recalibration(monkeypatch):
    _install_fake_cv2(monkeypatch, [255, 255, ord('i'), 255, ord('r'), 255, ord('q')])
    m.main()  # must complete without raising


def test_demo_mode_toggle_key(monkeypatch):
    _install_fake_cv2(monkeypatch, [255, ord('d'), 255, ord('d'), 255, ord('q')])
    m.main()  # must complete without raising


def test_camera_error_shows_message_instead_of_crashing(monkeypatch, capsys):
    from camera.capture import CameraError

    def raise_camera_error():
        raise CameraError("Could not open camera at index 0.")

    monkeypatch.setattr(m, "open_camera", raise_camera_error)
    m.main()  # must not raise
    captured = capsys.readouterr()
    assert "Could not open camera" in captured.out


def test_segmentation_failure_falls_back_instead_of_crashing(monkeypatch, capsys):
    _install_fake_cv2(monkeypatch, [255, ord('i'), 255, 255, ord('q')])

    def broken_get_person_mask_throttled(self, frame):
        raise RuntimeError("simulated segmentation failure")

    monkeypatch.setattr(m.Segmenter, "get_person_mask_throttled", broken_get_person_mask_throttled)
    m.main()  # must not raise even though segmentation blows up while invisibility is on
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_integration_main.py -v`
Expected: FAIL (current `main.py` doesn't expose `open_camera` as a patchable module-level name yet in the way the test expects, has no Demo Mode key, and has no segmentation-failure fallback).

- [ ] **Step 3: Rewrite `main.py`**

```python
# main.py
"""PhantomCam — entry point and main loop."""

import time

import cv2

import config
from camera.capture import open_camera, CameraError
from background.calibration import BackgroundManager
from vision.hands import (
    GestureDetector,
    ACTION_INVISIBLE_ON,
    ACTION_INVISIBLE_OFF,
    ACTION_RECALIBRATE,
)
from vision.segmentation import Segmenter
from effects.compositing import composite
from effects.transitions import apply_transition
from ui.hud import draw_full_hud
from ui.onboarding import draw_calibration_overlay, draw_demo_status


class _FpsCounter:
    def __init__(self, smoothing=0.9):
        self._smoothing = smoothing
        self._fps = 0.0
        self._last_time = time.time()

    def tick(self):
        now = time.time()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            instant = 1.0 / dt
            self._fps = self._smoothing * self._fps + (1 - self._smoothing) * instant
        return self._fps


def _resize_for_processing(frame):
    return cv2.resize(frame, (config.SEGMENTATION_PROCESS_WIDTH, config.SEGMENTATION_PROCESS_HEIGHT))


def main():
    try:
        cap = open_camera()
    except CameraError as exc:
        print(f"[{config.PROJECT_NAME}] {exc}")
        return

    try:
        gesture_detector = GestureDetector()
        segmenter = Segmenter()
    except Exception as exc:  # MediaPipe model load failure, etc.
        print(f"[{config.PROJECT_NAME}] Failed to load a vision model: {exc}")
        cap.release()
        return

    bg_manager = BackgroundManager()
    fps_counter = _FpsCounter()

    cv2.namedWindow(config.WINDOW_NAME)

    def render_countdown_frame(frame, message):
        frame = draw_calibration_overlay(frame, message)
        cv2.imshow(config.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        return key == ord('q') or key == 27

    bg_manager.calibrate(cap, render_countdown_frame)
    if bg_manager.lighting_warning:
        print(f"[{config.PROJECT_NAME}] {bg_manager.lighting_warning}")

    invisibility_on = False
    demo_mode = False
    blend_factor = 0.0  # for the ON/OFF transition fade

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print(f"[{config.PROJECT_NAME}] Lost the camera feed — stopping.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            gesture, action = gesture_detector.process(frame)
            if action == ACTION_INVISIBLE_ON:
                invisibility_on = True
            elif action == ACTION_INVISIBLE_OFF:
                invisibility_on = False
            elif action == ACTION_RECALIBRATE:
                # Peace sign: step out of frame and recapture the background,
                # same flow as pressing R.
                invisibility_on = False
                segmenter.reset_temporal_state()
                bg_manager.calibrate(cap, render_countdown_frame)
                if bg_manager.lighting_warning:
                    print(f"[{config.PROJECT_NAME}] {bg_manager.lighting_warning}")
                continue

            refined_mask = None
            segmentation_ok = True
            if invisibility_on:
                try:
                    small_frame = _resize_for_processing(frame)
                    raw_mask = segmenter.get_person_mask_throttled(small_frame)
                    refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                    invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
                except Exception as exc:
                    print(f"[{config.PROJECT_NAME}] Segmentation failed, disabling invisibility: {exc}")
                    invisibility_on = False
                    segmentation_ok = False
                    invisible_frame = frame
                    segmenter.reset_temporal_state()
                blend_factor = min(1.0, blend_factor + 1.0 / config.TRANSITION_FRAMES)
            else:
                invisible_frame = frame
                segmenter.reset_temporal_state()
                blend_factor = max(0.0, blend_factor - 1.0 / config.TRANSITION_FRAMES)

            output = apply_transition(invisible_frame, frame, refined_mask, blend_factor)

            fps = fps_counter.tick()
            if demo_mode:
                output = draw_demo_status(output, invisibility_on)
            else:
                output = draw_full_hud(
                    output,
                    fps=fps,
                    invisibility_on=invisibility_on,
                    gesture=gesture,
                    camera_active=True,
                    hand_tracking_active=(gesture != "NONE"),
                    segmentation_active=(invisibility_on and segmentation_ok),
                    low_fps=(fps < config.LOW_FPS_THRESHOLD),
                )

            cv2.imshow(config.WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('i'):
                invisibility_on = not invisibility_on
                if not invisibility_on:
                    segmenter.reset_temporal_state()
            elif key == ord('r'):
                bg_manager.calibrate(cap, render_countdown_frame)
                if bg_manager.lighting_warning:
                    print(f"[{config.PROJECT_NAME}] {bg_manager.lighting_warning}")
            elif key == ord('d'):
                demo_mode = not demo_mode

    finally:
        gesture_detector.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/test_integration_main.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run the entire test suite**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: every test file from Tasks 1–10 passes.

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_integration_main.py
git commit -m "feat: rewrite main.py controller — demo mode, FPS tracking, error fallbacks"
```

---

### Task 11: Dev requirements file

**Files:**
- Create: `requirements-dev.txt`

**Interfaces:**
- Consumes: nothing.
- Produces: a pinned `pytest` install for anyone running the test suite.

- [ ] **Step 1: Create the file**

```
# requirements-dev.txt
# Only needed to run the test suite (tests/) — not required to run PhantomCam itself.
pytest>=8.0.0,<9.0.0
```

- [ ] **Step 2: Install it into the project venv and confirm the full suite still runs from a clean pytest install**

Run: `& ".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt --quiet`
Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: all tests pass, `pytest` resolved from the venv (not a global install).

- [ ] **Step 3: Commit**

```bash
git add requirements-dev.txt
git commit -m "chore: add requirements-dev.txt for pytest"
```

---

### Task 12: README rewrite — PhantomCam branding, architecture, demo script

**Files:**
- Modify: `README.md` (full rewrite)

**Interfaces:**
- Consumes: nothing (documentation only).
- Produces: a judge-facing README covering everything the brief's "Hackathon-Level Polish" section lists: polished description, features, requirements, install, usage, controls (including new `D` key and peace-sign gesture), architecture explanation with a diagram, the exact 12-step demo script from the brief, troubleshooting, and a "Running the tests" section referencing `requirements-dev.txt`.

- [ ] **Step 1: Read the current `README.md` in full before rewriting, to preserve anything still accurate (install steps, troubleshooting content, the mediapipe/opencv version-pinning explanation) that the brief doesn't ask to change**

Run: read `README.md` top to bottom.

- [ ] **Step 2: Rewrite `README.md`**

```markdown
# PhantomCam

A real-time invisibility camera. Show it a hand gesture and you vanish from the live feed — the room behind you fills back in, live, with no cut, no green screen, no filter look. Built for **Hack The Limit 2026**.

![PhantomCam demo placeholder](docs/demo.gif)

## Features

- **Real-time invisibility effect** — genuine background substitution, not a blur or a transparency filter. Your body is replaced pixel-for-pixel with the reference background.
- **Fully gesture-controlled** — open palm to vanish, fist to reappear, peace sign to recapture the background. No keyboard required mid-demo.
- **Robust background calibration** — median of 30 frames, resistant to a passing shadow or a moving pet during capture. Warns if the room is too dark for reliable segmentation.
- **High-quality mask refinement** — denoising, morphological hole-filling, edge-reclaiming dilation, full-resolution-equivalent feathering, and temporal smoothing, tuned across multiple rounds of testing to eliminate flicker and holes.
- **Low-frequency segmentation inference** — real MediaPipe inference runs on a fraction of frames; the mask is temporally propagated on the rest, cutting CPU cost with no visible quality loss for the common static-background case.
- **Cinematic activate/deactivate transition** — a brief edge glow pulses along the silhouette boundary during the ~10-frame fade, then disappears completely once the steady state is reached — the disappearance itself stays the impressive part.
- **Two HUD modes** — a full futuristic status HUD (FPS, subsystem status dots, gesture readout) for development, and a minimal Demo Mode (`D` key) that strips everything except a single subtle status label, for a clean on-stage presentation.
- **Resilient to real-world failure modes** — friendly messages instead of crashes for a missing/busy camera, a MediaPipe model load failure, or a mid-session segmentation error.

## Requirements

- Python 3.9 – 3.12 (MediaPipe does not support 3.13+; built and tested against Python 3.11)
- A working webcam
- Windows, macOS, or Linux (DirectShow camera backend used automatically on Windows)
- A modern CPU

## Installation

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Why `mediapipe<1.0.0`:** MediaPipe 1.0+ removed the legacy `mp.solutions` API (Hands, Selfie Segmentation, drawing utils) this project uses, in favor of a Tasks API that needs separately downloaded model bundles. The `0.10.x` line keeps setup to a single `pip install`. `requirements.txt` also pins `opencv-contrib-python<5.0.0` — the 5.x line pulls in `numpy>=2`, which conflicts with MediaPipe's `numpy<2` requirement.

## Usage

```bash
python main.py
```

On launch, step out of frame for the 3-second countdown and subsequent capture — PhantomCam needs a clean, empty shot of the room to disappear you into later. Then step back in and show an open palm.

## Controls

| Gesture | Action |
|---|---|
| ✋ Open palm (5 fingers extended) | Turn invisibility ON |
| ✊ Closed fist (0 fingers extended) | Turn invisibility OFF |
| ✌️ Peace sign (only index + middle extended) | Recapture background — step out of frame right after making this gesture |

| Key (fallback) | Action |
|---|---|
| `I` | Manually toggle invisibility ON/OFF |
| `R` | Recapture background |
| `D` | Toggle Demo Mode (minimal HUD for presentations) |
| `Q` / `Esc` | Quit |

Gestures are edge-triggered with a 1.5s cooldown: an action fires once per distinct pose, and holding a pose (or still being mid-pose right after a multi-second background recapture) cannot re-fire it — you have to visibly release the gesture before showing it again re-arms it.

## Architecture

```
main.py                    Application controller — owns the frame loop
├── camera/capture.py       Webcam open + friendly error translation
├── vision/hands.py         MediaPipe Hands → gesture classification → debounced actions
├── vision/segmentation.py  MediaPipe Selfie Segmentation → mask refinement, throttled inference
├── background/calibration.py  Median-of-30-frames background capture + lighting check
├── effects/compositing.py  Background/live-frame blend (the actual "disappearance")
├── effects/transitions.py  Activate/deactivate glow + cross-fade
└── ui/
    ├── hud.py               Full futuristic status HUD
    └── onboarding.py        Calibration overlay + minimal Demo Mode status line
```

**Per-frame pipeline:**

```mermaid
flowchart LR
    A[Camera frame] --> B[vision/hands: gesture]
    B -->|open palm / fist / peace| C{action?}
    C -->|recapture| D[background/calibration]
    C -->|toggle| E[invisibility state]
    E -->|ON| F[vision/segmentation: throttled mask]
    F --> G[effects/compositing: blend into background]
    G --> H[effects/transitions: fade + glow]
    E -->|OFF| H
    H --> I[ui/hud or ui/onboarding]
    I --> J[Display]
```

1. **Calibration** (`background/calibration.py`): step out of frame, 30 frames captured, pixel-wise **median** taken as the reference background — median rejects transient motion during capture that a single snapshot or a mean would bake in. Mean brightness is checked against `MIN_CALIBRATION_BRIGHTNESS`; a dark room prints a warning rather than failing outright.
2. **Gesture detection** (`vision/hands.py`): MediaPipe Hands extracts 21 landmarks every other frame. Each finger's tip-vs-PIP-joint position (tip-vs-IP x-position for the thumb, handedness-aware) determines extended/curled. Five extended → open palm. Zero → fist. Only index+middle → peace sign.
3. **Segmentation** (`vision/segmentation.py`): MediaPipe Selfie Segmentation runs on a downscaled frame, throttled to 1 real inference per `SEGMENTATION_INFER_EVERY_N_FRAMES` calls — other frames reuse the last raw mask (temporal propagation) rather than paying for inference every frame. The raw mask is thresholded, denoised, morphologically cleaned (close fills holes, open removes speckle, a small dilation reclaims edges eroded by open), feathered with a Gaussian blur at the small processing resolution (cheap) before upscaling to display resolution, then blended 70/30 with the previous frame's mask for temporal stability.
4. **Compositing** (`effects/compositing.py`): `output = background * mask + live_frame * (1 - mask)`, implemented with `cv2` arithmetic ops (faster than the numpy equivalent) against a background pre-converted to float32 once at calibration time rather than every frame.
5. **Transition** (`effects/transitions.py`): during the ~10-frame ramp between ON and OFF, a thin glow traces the mask's edge band, its intensity following `sin(blend_factor * π)` so it's invisible at both steady states and peaks mid-transition. Steady states render with zero extra effect by design — the illusion, not the effect, should be what lands.
6. **HUD** (`ui/hud.py`, `ui/onboarding.py`): the full HUD shows FPS, three subsystem status dots, current gesture, and invisibility state in translucent glass panels. Demo Mode (`D`) swaps this for a single muted "Invisible" label, visible only while active.

## Demo Script

The application is built around this exact flow:

1. Launch PhantomCam (`python main.py`).
2. Camera activates, calibration countdown begins.
3. Step out of frame.
4. PhantomCam captures the empty room.
5. Step back into frame.
6. Raise an open palm.
7. Gesture is recognized (visible in the HUD's gesture readout, or instantly in Demo Mode).
8. A brief glow traces your silhouette.
9. You completely disappear — the room behind you is unbroken.
10. Move around slightly while invisible — the mask tracks you.
11. Make a fist.
12. You reappear.

Press `D` before presenting to switch to the clean Demo Mode HUD.

## Troubleshooting

**Camera not found / "Could not open camera at index 0"**
- No other application (Zoom, Teams, another PhantomCam instance) should be holding the webcam.
- Change `CAMERA_INDEX` in `config/settings.py` if you have multiple cameras.
- PhantomCam already uses the DirectShow backend on Windows automatically for faster, more reliable camera opening.

**Low FPS / laggy video**
- The full HUD (not Demo Mode) shows a live FPS counter and flags a "LOW FPS" tag below `LOW_FPS_THRESHOLD` (default 15).
- Lower `SEGMENTATION_PROCESS_WIDTH`/`HEIGHT` in `config/settings.py`.
- Increase `SEGMENTATION_INFER_EVERY_N_FRAMES` to run real inference even less often (mask propagation will hide most of the gap for a static background).
- Increase `GESTURE_DETECT_EVERY_N_FRAMES` so hand tracking runs less often.

**The invisibility effect looks patchy, has holes, or shows a dark silhouette**
- Make sure everyone was completely out of frame during calibration — staying in frame gets baked into the reference background as a dark cutout.
- Recalibrate with a peace sign or `R` if lighting changed.
- Check the console for a lighting warning after calibration.

**Gestures aren't being detected**
- Keep your hand clearly visible and well-lit.
- For the peace sign, keep thumb/ring/pinky curled — only index and middle up.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Project Structure

See [Architecture](#architecture) above.
```

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: rewrite README for PhantomCam — architecture, demo script, hackathon framing"
```

---

### Task 13: Final full-repo verification

**Files:**
- None created or modified — this task is a verification gate only.

**Interfaces:**
- Consumes: everything from Tasks 1–12.
- Produces: confidence that the rebuilt repo is in a demo-ready state.

- [ ] **Step 1: Run the entire automated test suite one more time from a clean state**

Run: `& ".venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: every test across every file passes, zero skips, zero errors.

- [ ] **Step 2: Confirm no leftover flat modules remain from before the migration**

Run (PowerShell): `Get-ChildItem "c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam" -Filter *.py -File`
Expected: only `main.py` at the repo root — `config.py`, `background.py`, `gesture.py`, `segmentation.py` must all be gone (deleted in Tasks 1, 5, 3, 6 respectively).

- [ ] **Step 3: Manually launch the app end-to-end and walk the brief's 12-step demo script**

Run: `& ".venv\Scripts\python.exe" main.py` (foreground — this needs a human at the keyboard/camera, not a background task)
Walk through: calibration countdown → step out → step back in → open palm → glow transition → fully invisible → move around → fist → glow transition back → reappear. Then press `D`, confirm the HUD switches to the minimal demo look, repeat open palm/fist once more to confirm Demo Mode still functions. Then `Q` to quit and confirm the window closes cleanly with no traceback in the terminal.

- [ ] **Step 4: Commit (if anything was touched to fix issues found in Step 3 — otherwise this task has nothing to commit)**

```bash
git status
# only if there are changes:
git add -A
git commit -m "fix: address issues found in final PhantomCam verification pass"
```
