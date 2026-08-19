import numpy as np

from ui.hud import draw_full_hud


def _blank_frame():
    return np.full((720, 1280, 3), 40, dtype=np.uint8)


def test_returns_frame_of_same_shape():
    frame = _blank_frame()
    out = draw_full_hud(
        frame, fps=27.5, invisibility_on=True, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_draws_something_visible_on_a_blank_frame():
    frame = _blank_frame()
    out = draw_full_hud(
        frame.copy(), fps=27.5, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=False, segmentation_active=False,
        low_fps=False,
    )
    assert not np.array_equal(out, frame), "HUD must actually draw something onto the frame"


def test_invisibility_on_and_off_render_differently():
    frame = _blank_frame()
    out_on = draw_full_hud(
        frame.copy(), fps=30, invisibility_on=True, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    out_off = draw_full_hud(
        frame.copy(), fps=30, invisibility_on=False, gesture="OPEN_PALM",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    assert not np.array_equal(out_on, out_off), "ON vs OFF must be visually distinguishable"


def test_low_fps_flag_changes_output():
    frame = _blank_frame()
    normal = draw_full_hud(
        frame.copy(), fps=10, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=False,
    )
    flagged = draw_full_hud(
        frame.copy(), fps=10, invisibility_on=False, gesture="NONE",
        camera_active=True, hand_tracking_active=True, segmentation_active=True,
        low_fps=True,
    )
    assert not np.array_equal(normal, flagged), "the low_fps flag must visibly change the HUD (e.g. a warning tag)"


def test_does_not_crash_on_every_gesture_value():
    from vision.hands import OPEN_PALM, FIST, PEACE_SIGN, NONE
    for gesture in (OPEN_PALM, FIST, PEACE_SIGN, NONE):
        frame = _blank_frame()
        out = draw_full_hud(
            frame, fps=25, invisibility_on=False, gesture=gesture,
            camera_active=True, hand_tracking_active=True, segmentation_active=True,
            low_fps=False,
        )
        assert out.shape == frame.shape
