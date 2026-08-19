"""All tunable constants for PhantomCam live here."""

PROJECT_NAME = "PhantomCam"

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Background calibration
CALIBRATION_FRAMES = 30
CALIBRATION_COUNTDOWN_SECONDS = 3
MIN_CALIBRATION_BRIGHTNESS = 40  # mean pixel value (0-255) below which we warn the room is too dark
CALIBRATION_READY_DISPLAY_SECONDS = 1.0  # how long the "Background ready." message stays on screen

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
SEGMENTATION_INFER_EVERY_N_FRAMES = 2  # real inference runs on 1 of every N calls; other frames reuse the last raw mask
SEGMENTATION_PROCESS_WIDTH = 640
SEGMENTATION_PROCESS_HEIGHT = 360

# Transition effect
TRANSITION_FRAMES = 10
TRANSITION_GLOW_COLOR = (255, 210, 120)  # BGR — soft cyan-white edge glow during activate/deactivate

# UI (BGR) — futuristic but restrained: thin lines, translucent panels, one accent color
COLOR_BLACK = (0, 0, 0)
COLOR_MUTED = (225, 225, 225)      # soft off-white for body text
COLOR_ACCENT = (255, 210, 120)     # soft cyan-white accent (title, active-state highlights)
COLOR_OK = (140, 235, 140)         # status-dot green (muted, not neon)
COLOR_WARN = (110, 140, 235)       # status-dot amber/red (muted, BGR so this reads warm on screen)
CALIBRATION_OVERLAY_ALPHA = 0.35   # dimming strength during background capture
HUD_PANEL_ALPHA = 0.35             # translucency of HUD glass panels

LOW_FPS_THRESHOLD = 15             # below this, the full HUD shows a "Low FPS" tag

# Window
WINDOW_NAME = "PhantomCam"
