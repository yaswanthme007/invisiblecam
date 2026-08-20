"""Futuristic full HUD — title, FPS, subsystem status dots, invisibility state, gesture hint."""

import cv2
import numpy as np

import config
from vision.hands import OPEN_PALM, FIST, PEACE_SIGN, NONE

_GESTURE_LABELS = {
    OPEN_PALM: "OPEN PALM",
    FIST: "FIST",
    PEACE_SIGN: "PEACE SIGN",
    NONE: "--",
}


def _panel(frame, x, y, w, h, alpha=config.HUD_PANEL_ALPHA):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    roi = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1 - alpha, 0, dst=roi)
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
    gesture_label = _GESTURE_LABELS.get(gesture, "--")
    cv2.putText(frame, f"Gesture: {gesture_label}", (rx + 14, ry + 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COLOR_MUTED, 1, cv2.LINE_AA)

    return frame
