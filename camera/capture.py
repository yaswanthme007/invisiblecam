"""Webcam capture: backend selection and friendly error translation."""

import sys

import cv2

import config


class CameraError(Exception):
    """Raised when the webcam can't be opened, with a user-facing message."""


def open_camera(camera_index=None):
    """Open the webcam and configure its resolution.

    On Windows this uses the DirectShow backend (cv2.CAP_DSHOW), which
    starts up faster and avoids the auto-exposure flicker some webcams show
    under the default backend.

    Raises:
        CameraError: if the camera can't be opened — the caller should show
        this message to the user instead of letting a raw traceback appear.
    """
    index = config.CAMERA_INDEX if camera_index is None else camera_index

    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        raise CameraError(
            f"Could not open camera at index {index}. "
            "Check that no other application (Zoom, Teams, another "
            "PhantomCam instance) is using it, that the camera is "
            "connected, and that this app has camera permission."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap
