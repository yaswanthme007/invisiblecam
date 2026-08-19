"""Person segmentation, mask refinement, and background compositing."""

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

    def close(self):
        self._segmenter.close()

    def reset_temporal_state(self):
        self.previous_mask = None

    def get_person_mask(self, frame_bgr):
        """Run raw MediaPipe segmentation on a (possibly downscaled) frame.

        Returns a float32 mask (H, W) in [0, 1] at the input frame's resolution.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._segmenter.process(rgb)
        return result.segmentation_mask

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
