"""All tunable constants for Invisibility Cam live here."""

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Background calibration
CALIBRATION_FRAMES = 30
CALIBRATION_COUNTDOWN_SECONDS = 3

# Gesture
GESTURE_COOLDOWN_SECONDS = 1.5
GESTURE_DETECT_EVERY_N_FRAMES = 2
GESTURE_MIN_DETECTION_CONFIDENCE = 0.7
GESTURE_MIN_TRACKING_CONFIDENCE = 0.5

# Segmentation
SEGMENTATION_MODEL = 1          # 0 = general, 1 = landscape
MASK_THRESHOLD = 0.55
MORPH_KERNEL_SIZE = 9
MORPH_CLOSE_ITERATIONS = 3
MORPH_OPEN_ITERATIONS = 1
MASK_BLUR_SIZE = 21             # blur runs at the small processing resolution, then upscales
TEMPORAL_SMOOTHING_FACTOR = 0.7  # weight of current frame mask
SEGMENTATION_PROCESS_WIDTH = 640
SEGMENTATION_PROCESS_HEIGHT = 360

# Transition effect
TRANSITION_FRAMES = 10

# UI (BGR) — minimal, professional overlay: no FPS counter, no boxed panels
COLOR_BLACK = (0, 0, 0)
COLOR_MUTED = (225, 225, 225)      # soft off-white for the status line / calibration text
CALIBRATION_OVERLAY_ALPHA = 0.35   # dimming strength during background capture

# Window
WINDOW_NAME = "Invisibility Cam"
