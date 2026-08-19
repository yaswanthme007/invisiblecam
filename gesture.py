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
