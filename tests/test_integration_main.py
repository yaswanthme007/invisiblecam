# tests/test_integration_main.py
import numpy as np

import main as m


class _FakeCap:
    def __init__(self):
        self.opened = True
        self.frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self.frame[200:600, 400:900] = (200, 180, 160)

    def isOpened(self):
        return self.opened

    def set(self, *a, **kw):
        pass

    def read(self):
        return True, self.frame.copy()

    def release(self):
        self.opened = False


def _stub_calibrate(self, cap, render_countdown_frame=None):
    """Replaces BackgroundManager.calibrate for these tests. The real
    calibrate() drives its own cv2.waitKey loop (once per captured frame,
    plus once per "Background ready." display frame) through the exact
    same mocked cv2.waitKey the main loop's key handling uses below — so a
    hand-counted key list would silently get consumed by calibration
    instead of the main loop, testing nothing. Calibration mechanics are
    already covered by tests/test_background_calibration.py; these tests
    only care about main.py's own orchestration, so calibration is
    instant and consumes zero keys here."""
    self.background = np.full((720, 1280, 3), 100, dtype=np.uint8)
    self.background_f32 = self.background.astype(np.float32)
    self.lighting_warning = None
    return self.background


def _install_fake_cv2(monkeypatch, keys):
    key_iter = iter(keys)

    def fake_waitkey(delay):
        try:
            return next(key_iter)
        except StopIteration:
            return ord('q')

    monkeypatch.setattr(m, "open_camera", lambda: _FakeCap())
    monkeypatch.setattr(m.BackgroundManager, "calibrate", _stub_calibrate)
    monkeypatch.setattr(m.cv2, "namedWindow", lambda name: None)
    monkeypatch.setattr(m.cv2, "imshow", lambda name, frame: None)
    monkeypatch.setattr(m.cv2, "waitKey", fake_waitkey)


def test_full_session_manual_toggle_and_recalibration(monkeypatch):
    _install_fake_cv2(monkeypatch, [255, 255, ord('i'), 255, ord('r'), 255, ord('q')])
    m.main()  # must complete without raising


def test_demo_mode_toggle_key(monkeypatch):
    _install_fake_cv2(monkeypatch, [255, ord('d'), 255, ord('d'), 255, ord('q')])
    m.main()  # must complete without raising


def test_camera_error_shows_message_instead_of_crashing(monkeypatch, capsys):
    from camera.capture import CameraError

    def raise_camera_error():
        raise CameraError("Could not open camera at index 0.")

    monkeypatch.setattr(m, "open_camera", raise_camera_error)
    m.main()  # must not raise
    captured = capsys.readouterr()
    assert "Could not open camera" in captured.out


def test_segmentation_failure_falls_back_instead_of_crashing(monkeypatch, capsys):
    _install_fake_cv2(monkeypatch, [255, ord('i'), 255, 255, ord('q')])

    def broken_get_person_mask_throttled(self, frame):
        raise RuntimeError("simulated segmentation failure")

    monkeypatch.setattr(m.Segmenter, "get_person_mask_throttled", broken_get_person_mask_throttled)
    m.main()  # must not raise even though segmentation blows up while invisibility is on
