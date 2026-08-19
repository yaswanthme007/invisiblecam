import numpy as np

from effects.transitions import apply_transition


def _frames():
    H, W = 100, 100
    invisible = np.full((H, W, 3), 200, dtype=np.uint8)
    normal = np.full((H, W, 3), 50, dtype=np.uint8)
    mask = np.zeros((H, W), dtype=np.float32)
    mask[30:70, 30:70] = 1.0
    return invisible, normal, mask


def test_blend_factor_zero_returns_normal_frame_unmodified():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=0.0)
    assert np.array_equal(out, normal), "steady OFF state must show the plain normal frame, no glow"


def test_blend_factor_one_returns_invisible_frame_unmodified():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=1.0)
    assert np.array_equal(out, invisible), "steady ON state must show the plain invisible frame, no glow"


def test_mid_transition_differs_from_plain_crossfade():
    invisible, normal, mask = _frames()
    out = apply_transition(invisible, normal, mask, blend_factor=0.5)
    import cv2
    plain_crossfade = cv2.addWeighted(invisible, 0.5, normal, 0.5, 0)
    assert not np.array_equal(out, plain_crossfade), "mid-transition should add a visible glow, not just a plain crossfade"
    assert out.shape == invisible.shape and out.dtype == np.uint8


def test_mid_transition_glow_fades_back_out_near_the_edges():
    """Glow intensity follows sin(blend_factor * pi): small near 0.05/0.95, larger near 0.5."""
    invisible, normal, mask = _frames()
    out_near_start = apply_transition(invisible, normal, mask, blend_factor=0.05)
    out_middle = apply_transition(invisible, normal, mask, blend_factor=0.5)
    import cv2
    crossfade_near_start = cv2.addWeighted(invisible, 0.05, normal, 0.95, 0)
    crossfade_middle = cv2.addWeighted(invisible, 0.5, normal, 0.5, 0)
    diff_near_start = np.abs(out_near_start.astype(int) - crossfade_near_start.astype(int)).mean()
    diff_middle = np.abs(out_middle.astype(int) - crossfade_middle.astype(int)).mean()
    assert diff_middle > diff_near_start, "glow contribution should be larger mid-transition than near the edges"


def test_handles_none_mask_without_erroring():
    invisible, normal, _ = _frames()
    out = apply_transition(invisible, normal, None, blend_factor=0.5)
    assert out.shape == invisible.shape and out.dtype == np.uint8
