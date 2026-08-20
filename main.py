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
    NONE,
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

    def reset(self):
        """Re-anchor the timer without touching the smoothed value.

        Call this right after any blocking, multi-second operation (e.g.
        background calibration) so the next tick() doesn't measure that
        operation's wall-clock time as a single, near-zero-FPS frame.
        """
        self._last_time = time.time()


def _resize_for_processing(frame):
    return cv2.resize(frame, (config.SEGMENTATION_PROCESS_WIDTH, config.SEGMENTATION_PROCESS_HEIGHT))


def _warn_if_dark(bg_manager):
    if bg_manager.lighting_warning:
        print(f"[{config.PROJECT_NAME}] {bg_manager.lighting_warning}")


def main():
    try:
        cap = open_camera()
    except CameraError as exc:
        print(f"[{config.PROJECT_NAME}] {exc}")
        return

    gesture_detector = None
    try:
        gesture_detector = GestureDetector()
        segmenter = Segmenter()
    except Exception as exc:  # MediaPipe model load failure, etc.
        print(f"[{config.PROJECT_NAME}] Failed to load a vision model: {exc}")
        if gesture_detector is not None:
            gesture_detector.close()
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
    _warn_if_dark(bg_manager)
    fps_counter.reset()

    invisibility_on = False
    demo_mode = False
    blend_factor = 0.0  # for the ON/OFF transition fade
    last_mask = None  # most recent refined_mask computed while invisibility was ON,
                       # kept alive through the deactivate ramp so the fade-out has
                       # something to fade from instead of cross-fading a frame with itself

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
                _warn_if_dark(bg_manager)
                fps_counter.reset()
                continue

            refined_mask = None
            if invisibility_on:
                try:
                    small_frame = _resize_for_processing(frame)
                    raw_mask = segmenter.get_person_mask_throttled(small_frame)
                    refined_mask = segmenter.refine_mask(raw_mask, (w, h))
                    invisible_frame = composite(frame, bg_manager.background_f32, refined_mask)
                    last_mask = refined_mask
                except Exception as exc:
                    print(f"[{config.PROJECT_NAME}] Segmentation failed, disabling invisibility: {exc}")
                    invisibility_on = False
                    invisible_frame = frame
                    segmenter.reset_temporal_state()
                blend_factor = min(1.0, blend_factor + 1.0 / config.TRANSITION_FRAMES)
            else:
                if blend_factor > 0.0 and last_mask is not None and bg_manager.is_ready:
                    # Still fading out — keep compositing with the last-known mask
                    # instead of switching to the raw frame, so the 10-frame ramp
                    # actually cross-fades something instead of frame == frame.
                    refined_mask = last_mask
                    invisible_frame = composite(frame, bg_manager.background_f32, last_mask)
                else:
                    invisible_frame = frame
                    segmenter.reset_temporal_state()  # ramp has reached 0 — safe to reset now
                    last_mask = None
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
                    hand_tracking_active=(gesture != NONE),
                    segmentation_active=invisibility_on,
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
                _warn_if_dark(bg_manager)
                fps_counter.reset()
            elif key == ord('d'):
                demo_mode = not demo_mode

    finally:
        gesture_detector.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
