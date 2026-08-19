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
