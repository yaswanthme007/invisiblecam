import numpy as np

from ui.onboarding import draw_calibration_overlay, draw_demo_status


def test_calibration_overlay_does_not_mutate_input():
    """Regression test: this overlay used to be drawn in-place, which
    corrupted background.py's stored calibration samples (same array object)."""
    frame = np.full((100, 100, 3), 150, dtype=np.uint8)
    original = frame.copy()
    draw_calibration_overlay(frame, "Capturing background... 3/30")
    assert np.array_equal(frame, original), "must not mutate the input frame in place"


def test_calibration_overlay_returns_dimmed_frame():
    frame = np.full((100, 100, 3), 150, dtype=np.uint8)
    out = draw_calibration_overlay(frame, "Capturing background... 3/30")
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_demo_status_shows_nothing_when_not_invisible():
    frame = np.full((100, 100, 3), 40, dtype=np.uint8)
    out = draw_demo_status(frame.copy(), invisibility_on=False)
    assert np.array_equal(out, frame), "demo mode must stay clean (no label) when not invisible"


def test_demo_status_shows_label_when_invisible():
    frame = np.full((100, 100, 3), 40, dtype=np.uint8)
    out = draw_demo_status(frame.copy(), invisibility_on=True)
    assert not np.array_equal(out, frame), "demo mode must show a subtle label while invisible"
