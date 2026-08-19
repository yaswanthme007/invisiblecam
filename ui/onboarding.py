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
