# tests/test_integration_main.py
import numpy as np

import config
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


def test_partial_vision_model_failure_closes_gesture_detector(monkeypatch, capsys):
    """If GestureDetector() succeeds but Segmenter() then raises, main() must
    not leak the already-open GestureDetector (a live MediaPipe Hands
    session) or the camera handle — both close()/release() should still run
    even though the loop's own `finally` block is never reached."""
    fake_cap = _FakeCap()
    monkeypatch.setattr(m, "open_camera", lambda: fake_cap)

    close_calls = []
    original_close = m.GestureDetector.close

    def tracking_close(self):
        close_calls.append(True)
        original_close(self)

    monkeypatch.setattr(m.GestureDetector, "close", tracking_close)

    def raise_on_init(self):
        raise RuntimeError("simulated segmenter load failure")

    monkeypatch.setattr(m.Segmenter, "__init__", raise_on_init)

    m.main()  # must not raise

    captured = capsys.readouterr()
    assert "Failed to load a vision model" in captured.out
    assert close_calls == [True]
    assert fake_cap.opened is False


def test_fps_counter_reset_prevents_false_low_fps_after_blocking_call(monkeypatch):
    """Regression for a false 'LOW FPS' flash: without reset(), a multi-second
    gap since the last tick() — such as the one left behind by a blocking
    calibration call — gets measured as a single near-zero-FPS frame and
    baked into the EMA. Compares a counter that calls reset() right after
    the "blocking calibration" against an identical one that doesn't."""
    times_with_reset = iter([100.0, 100.033, 103.5, 103.533])
    monkeypatch.setattr(m.time, "time", lambda: next(times_with_reset))
    counter = m._FpsCounter()          # consumes 100.0
    counter.tick()                     # consumes 100.033 -> dt=0.033s -> ~30 fps
    counter.reset()                    # consumes 103.5 -> re-anchors after the "blocking calibration" gap
    fps_with_reset = counter.tick()    # consumes 103.533 -> dt=0.033s again, not 3.467s

    times_without_reset = iter([100.0, 100.033, 103.533])
    monkeypatch.setattr(m.time, "time", lambda: next(times_without_reset))
    counter_no_reset = m._FpsCounter()   # consumes 100.0
    counter_no_reset.tick()              # consumes 100.033 -> dt=0.033s -> ~30 fps
    fps_without_reset = counter_no_reset.tick()  # consumes 103.533, no reset() -> dt=3.5s -> near-zero instant fps

    assert fps_without_reset < config.LOW_FPS_THRESHOLD  # sanity: reproduces the bug being fixed
    assert fps_with_reset > fps_without_reset


def test_calibration_call_sites_reset_the_fps_counter(monkeypatch):
    """Confirms _FpsCounter.reset() is actually wired into main()'s
    calibration call sites, not just defined and unused. Two of the three
    sites are reachable from a scripted key sequence: the initial
    calibration (always runs) and the R-key recalibration."""
    reset_calls = []
    original_reset = m._FpsCounter.reset

    def tracking_reset(self):
        reset_calls.append(True)
        original_reset(self)

    monkeypatch.setattr(m._FpsCounter, "reset", tracking_reset)
    _install_fake_cv2(monkeypatch, [255, 255, ord('r'), 255, ord('q')])
    m.main()

    assert len(reset_calls) == 2  # initial calibration + R-key recalibration
