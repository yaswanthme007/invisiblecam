import sys
import numpy as np
import pytest

sys.path.insert(0, r"c:\Users\kbyas\OneDrive\Desktop\fun projects\invisible-cam")

import config
from camera.capture import open_camera, CameraError


class _FakeCapOpen:
    def isOpened(self):
        return True
    def set(self, *a, **kw):
        pass
    def release(self):
        pass


class _FakeCapClosed:
    def isOpened(self):
        return False
    def set(self, *a, **kw):
        pass
    def release(self):
        pass


def test_open_camera_success(monkeypatch):
    calls = {}
    def fake_video_capture(index, *args):
        calls["index"] = index
        calls["args"] = args
        return _FakeCapOpen()
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", fake_video_capture)
    cap = open_camera(camera_index=2)
    assert calls["index"] == 2
    assert cap.isOpened()


def test_open_camera_sets_resolution(monkeypatch):
    set_calls = []
    class RecordingCap(_FakeCapOpen):
        def set(self, prop, value):
            set_calls.append((prop, value))
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", lambda *a: RecordingCap())
    open_camera()
    import cv2
    assert (cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH) in set_calls
    assert (cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT) in set_calls


def test_open_camera_raises_friendly_error_when_closed(monkeypatch):
    monkeypatch.setattr("camera.capture.cv2.VideoCapture", lambda *a: _FakeCapClosed())
    with pytest.raises(CameraError) as exc_info:
        open_camera(camera_index=0)
    assert "0" in str(exc_info.value)
    assert "camera" in str(exc_info.value).lower()
