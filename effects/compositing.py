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
