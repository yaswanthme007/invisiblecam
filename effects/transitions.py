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

_glow_img_cache = {}  # frame shape -> full-frame uint8 image filled with TRANSITION_GLOW_COLOR


def _glow_img_for(base):
    """Lazily build (and cache) a full-frame image filled with the glow color,
    matching base's shape — avoids rebuilding it every call."""
    key = base.shape
    glow_img = _glow_img_cache.get(key)
    if glow_img is None:
        glow_img = np.empty(base.shape, dtype=np.uint8)
        glow_img[:] = config.TRANSITION_GLOW_COLOR
        _glow_img_cache[key] = glow_img
    return glow_img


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

    kernel = np.ones((config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE), np.uint8)
    binary = (refined_mask > 0.5).astype(np.uint8) * 255
    dilated = cv2.dilate(binary, kernel, iterations=1)
    eroded = cv2.erode(binary, kernel, iterations=1)
    band = cv2.subtract(dilated, eroded)  # uint8 0/255, no float conversion

    glow_img = _glow_img_for(base)
    glowed = cv2.addWeighted(base, 1.0 - glow_strength, glow_img, glow_strength, 0)
    cv2.copyTo(glowed, band, base)  # blend only inside the edge band
    return base
