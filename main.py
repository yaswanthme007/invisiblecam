"""Invisibility Cam — entry point and main loop."""

import sys

import cv2

import config
from background import BackgroundManager
from gesture import (
    GestureDetector,
    ACTION_INVISIBLE_ON,
    ACTION_INVISIBLE_OFF,
    ACTION_RECALIBRATE,
)
from segmentation import Segmenter, composite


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


def draw_status(frame, invisibility_on):
    """A single small, muted status line — shown only while invisibility is active."""
    if not invisibility_on:
        return frame
    h, w = frame.shape[:2]
    pos = (20, h - 20)
    cv2.putText(frame, "Invisible", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                config.COLOR_BLACK, 3, cv2.LINE_AA)
    cv2.putText(frame, "Invisible", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                config.COLOR_MUTED, 1, cv2.LINE_AA)
    return frame


def _resize_for_processing(frame):
    return cv2.resize(frame, (config.SEGMENTATION_PROCESS_WIDTH, config.SEGMENTATION_PROCESS_HEIGHT))


def main():
    # DirectShow starts up faster and avoids the auto-exposure flicker some
    # webcams show under the default backend on Windows.
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {config.CAMERA_INDEX}")

    bg_manager = BackgroundManager()
    gesture_detector = GestureDetector()
    segmenter = Segmenter()

    cv2.namedWindow(config.WINDOW_NAME)

    def render_countdown_frame(frame, message):
        frame = draw_calibration_overlay(frame, message)
        cv2.imshow(config.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        return key == ord('q') or key == 27

    bg_manager.calibrate(cap, render_countdown_frame)

    invisibility_on = False
    blend_factor = 0.0  # for the ON/OFF transition fade

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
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
                continue

            if invisibility_on:
                small_frame = _resize_for_processing(frame)
                raw_mask = segmenter.get_person_mask(small_frame)
                refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
                blend_factor = min(1.0, blend_factor + 1.0 / config.TRANSITION_FRAMES)
            else:
                invisible_frame = frame
                segmenter.reset_temporal_state()
                blend_factor = max(0.0, blend_factor - 1.0 / config.TRANSITION_FRAMES)

            if 0.0 < blend_factor < 1.0:
                output = cv2.addWeighted(invisible_frame, blend_factor, frame, 1 - blend_factor, 0)
            else:
                output = invisible_frame

            draw_status(output, invisibility_on)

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

    finally:
        gesture_detector.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
