import numpy as np

import config
from background.calibration import BackgroundManager


class _FakeCap:
    def __init__(self, brightness):
        self.frame = np.full((10, 10, 3), brightness, dtype=np.uint8)
    def read(self):
        return True, self.frame.copy()


def test_calibrate_computes_median_robust_to_outliers(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 10)

    base = np.full((10, 10, 3), 100, dtype=np.uint8)
    frames = []
    for i in range(10):
        f = base.copy()
        if i % 4 == 0:
            f[:] = 250  # transient outlier
        frames.append(f)

    class OutlierCap:
        def __init__(self):
            self.i = 0
        def read(self):
            f = frames[self.i % len(frames)]
            self.i += 1
            return True, f.copy()

    bm = BackgroundManager()
    bg = bm.calibrate(OutlierCap(), render_countdown_frame=None)
    assert abs(int(bg[0, 0, 0]) - 100) < 5
    assert bm.is_ready
    assert bm.background_f32.dtype == np.float32


def test_calibrate_sets_no_lighting_warning_when_bright_enough(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "MIN_CALIBRATION_BRIGHTNESS", 40)

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=None)
    assert bm.lighting_warning is None


def test_calibrate_sets_lighting_warning_when_too_dark(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "MIN_CALIBRATION_BRIGHTNESS", 40)

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=10), render_countdown_frame=None)
    assert bm.lighting_warning is not None
    assert "dark" in bm.lighting_warning.lower() or "light" in bm.lighting_warning.lower()


def test_render_callback_does_not_corrupt_stored_frames(monkeypatch):
    """Regression test: the calibration overlay used to be drawn in-place
    onto the very frame object stored as a background sample, permanently
    baking the dark dimming overlay into the reference background."""
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 10)

    def mutate_in_place(frame, message):
        frame[:] = 0  # simulate a careless renderer overwriting the frame
        return False

    bm = BackgroundManager()
    bg = bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=mutate_in_place)
    assert abs(int(bg[0, 0, 0]) - 150) < 5, "renderer mutating its argument must not corrupt the stored background"


def test_calibrate_shows_background_ready_message(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(config, "CALIBRATION_FRAMES", 5)
    monkeypatch.setattr(config, "CALIBRATION_READY_DISPLAY_SECONDS", 0.05)

    messages = []

    def record(frame, message):
        messages.append(message)
        return False

    bm = BackgroundManager()
    bm.calibrate(_FakeCap(brightness=150), render_countdown_frame=record)
    assert any("ready" in m.lower() for m in messages), (
        f"expected a 'Background ready.' message among the render callback calls, got: {messages}"
    )
