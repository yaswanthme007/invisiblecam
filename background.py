"""Background capture, storage, and calibration."""

import time

import cv2
import numpy as np

import config


class BackgroundManager:
    """Owns the reference background image and the calibration routine."""

    def __init__(self):
        self.background = None
        self.background_f32 = None  # cached float32 copy, for fast per-frame compositing

    @property
    def is_ready(self):
        return self.background is not None

    def calibrate(self, cap, render_countdown_frame=None):
        """Run the full calibration flow: countdown, capture N frames, take median.

        Args:
            cap: an opened cv2.VideoCapture.
            render_countdown_frame: optional callback(frame, message) -> None,
                used to display countdown/capture progress via the live UI.
                If omitted, calibration runs headlessly (useful for tests).

        Returns:
            The computed background image (H, W, 3) uint8.
        """
        self._run_countdown(cap, render_countdown_frame)
        frames = self._capture_frames(cap, render_countdown_frame)
        self.background = self._compute_median(frames)
        self.background_f32 = self.background.astype(np.float32)
        return self.background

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
