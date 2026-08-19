# Invisibility Cam — Project Brief for Implementation

## What We're Building

A real-time webcam application that makes a person disappear like Harry Potter's invisibility cloak. When the user shows a specific hand gesture, their body is replaced with the background behind them, creating a convincing invisibility effect. Another gesture brings them back.

---

## Tech Stack

- **Python 3.10+**
- **OpenCV** — webcam capture, image processing, compositing
- **MediaPipe Hands** — hand landmark detection for gesture recognition
- **MediaPipe Selfie Segmentation** — person mask generation
- **NumPy** — array operations for mask manipulation
- **Tkinter or PyQt5** — for the GUI window (or just OpenCV `imshow` with overlaid HUD if simpler)

Install everything via a single `requirements.txt`.

---

## Architecture — 4 Modules

```
invisibility_cam/
├── main.py                  # Entry point, main loop, GUI
├── background.py            # Background capture, storage, calibration
├── gesture.py               # Hand detection, gesture classification, debounce
├── segmentation.py          # Person segmentation, mask refinement, compositing
├── config.py                # All tunable constants in one place
├── requirements.txt
└── README.md
```

---

## How It Works (Pipeline Per Frame)

```
Webcam Frame
    │
    ├──► gesture.py — Detect hand landmarks → classify gesture → toggle invisibility state
    │
    ├──► segmentation.py — Generate person mask (only when invisibility is ON)
    │         │
    │         ├── Raw mask from MediaPipe Selfie Segmentation
    │         ├── Apply threshold (e.g., > 0.6 confidence)
    │         ├── Morphological close + open (remove noise, fill holes)
    │         ├── Gaussian blur on mask edges (feathering for smooth blend)
    │         └── Temporal smoothing: blend current mask with previous mask (e.g., 70/30)
    │
    └──► Compositing (when invisibility ON):
              output = background * mask + live_frame * (1 - mask)
              This replaces person pixels with stored background pixels.

    Final frame → Render with HUD overlay → Display
```

---

## Background Calibration

### On startup:
1. Show a message: "Step out of frame. Capturing background in 3... 2... 1..."
2. Countdown 3 seconds, then capture **30 frames**.
3. Compute the **median** of those 30 frames (median removes transient noise better than mean).
4. Store this as the reference background image.
5. Then switch to normal live mode.

### Re-capture anytime:
- Press `R` to restart background calibration.
- Same process: 3-second countdown → capture 30 frames → median.

### Why median:
If something briefly moves during calibration (a shadow, a pet), median ignores it. It's more robust than a single snapshot or a mean.

---

## Gesture Detection

### Use MediaPipe Hands:
- Process every frame (or every 2nd frame for performance).
- Extract 21 hand landmarks.

### Gesture definitions:
- **Open palm (all 5 fingers extended)** → Toggle invisibility ON
- **Closed fist (all fingers curled)** → Toggle invisibility OFF
- Any other hand position → Ignore (no action)

### Finger detection logic:
For each finger, compare the tip landmark's y-position to the PIP joint's y-position:
- If `tip.y < pip.y` → finger is extended (for index, middle, ring, pinky)
- For thumb: compare `tip.x` vs `ip.x` (accounts for left/right hand)

If 5 fingers extended → open palm.
If 0 fingers extended → fist.

### Debounce:
- After a gesture toggles the state, ignore all gesture inputs for **1.5 seconds**.
- This prevents rapid flickering if the hand is transitioning between poses.
- Track with a simple timestamp: `if time.time() - last_toggle_time < COOLDOWN: skip`.

---

## Person Segmentation & Mask Refinement

### MediaPipe Selfie Segmentation:
- Use `model_selection=1` (landscape model, better for full body).
- Returns a float mask (0.0 to 1.0) for each pixel.

### Mask processing pipeline:
```python
# 1. Threshold
binary_mask = (raw_mask > 0.6).astype(np.uint8) * 255

# 2. Morphological operations (remove noise, fill gaps)
kernel = np.ones((7, 7), np.uint8)
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)

# 3. Edge feathering (soft blend at person boundary)
soft_mask = cv2.GaussianBlur(binary_mask, (21, 21), 0)
soft_mask = soft_mask.astype(np.float32) / 255.0

# 4. Temporal smoothing (reduce flickering between frames)
smoothed_mask = 0.7 * soft_mask + 0.3 * previous_mask
previous_mask = smoothed_mask
```

### Compositing:
```python
# mask shape: (H, W), values 0.0–1.0
# Expand to 3 channels
mask_3ch = np.stack([smoothed_mask] * 3, axis=-1)

# Blend: person area shows background, rest shows live frame
output = (background * mask_3ch + live_frame * (1.0 - mask_3ch)).astype(np.uint8)
```

---

## UI / HUD Overlay

Don't use a separate GUI framework. Render everything as an **OpenCV overlay on the video frame** for simplicity and zero extra latency.

### Layout:
```
┌──────────────────────────────────────────────────┐
│  ● INVISIBILITY CAM            FPS: 28           │  ← Top bar
│                                                  │
│                                                  │
│              [Live Video Feed]                   │
│                                                  │
│                                                  │
│  ┌─────────────────────┐                         │
│  │ Camera: Connected   │    ✋ Gesture: Open Palm │  ← Bottom panel
│  │ Tracking: Active    │    🔵 Invisibility: ON  │
│  │ Segmentation: Active│                         │
│  └─────────────────────┘                         │
└──────────────────────────────────────────────────┘
```

### Style:
- Dark semi-transparent overlay panels (use `cv2.addWeighted` for transparency)
- Cyan/teal accent color for active states: `(0, 255, 200)` in BGR
- Red for inactive/error states
- Use `cv2.putText` with `FONT_HERSHEY_SIMPLEX`
- Rounded rectangle backgrounds for status panels (draw with `cv2.rectangle` or custom rounded rect function)

### Elements:
- **Top-left**: App title "INVISIBILITY CAM" with a small colored dot (green = running)
- **Top-right**: FPS counter (calculate from frame timestamps)
- **Bottom-left**: Status panel with Camera / Hand Tracking / Segmentation status
- **Bottom-right**: Current invisibility state (ON/OFF) with color indicator
- **Center** (during calibration only): "CALIBRATING... Step out of frame" message with countdown

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `I` | Manually toggle invisibility ON/OFF |
| `R` | Recapture background (restart calibration) |
| `Q` or `ESC` | Quit application |

---

## Config (config.py)

Put all magic numbers here so they're easy to tune:

```python
# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Background calibration
CALIBRATION_FRAMES = 30
CALIBRATION_COUNTDOWN_SECONDS = 3

# Gesture
GESTURE_COOLDOWN_SECONDS = 1.5

# Segmentation
SEGMENTATION_MODEL = 1          # 0 = general, 1 = landscape
MASK_THRESHOLD = 0.6
MORPH_KERNEL_SIZE = 7
MORPH_CLOSE_ITERATIONS = 2
MORPH_OPEN_ITERATIONS = 1
MASK_BLUR_SIZE = 21
TEMPORAL_SMOOTHING_FACTOR = 0.7  # weight of current frame mask

# UI Colors (BGR)
COLOR_CYAN = (200, 255, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
OVERLAY_ALPHA = 0.4

# FPS
FPS_SMOOTHING = 0.9  # exponential moving average factor
```

---

## Main Loop (main.py pseudocode)

```
initialize camera
initialize mediapipe hands
initialize mediapipe selfie segmentation
run background calibration

previous_mask = None
invisibility_on = False

while True:
    read frame from camera
    flip frame horizontally (mirror mode)
    
    # Gesture detection
    gesture = detect_gesture(frame)
    if gesture == "OPEN_PALM" and cooldown_expired():
        invisibility_on = True
        reset_cooldown()
    elif gesture == "FIST" and cooldown_expired():
        invisibility_on = False
        reset_cooldown()
    
    # Apply invisibility effect
    if invisibility_on:
        mask = get_person_mask(frame)
        refined_mask = refine_mask(mask, previous_mask)
        output = composite(frame, background, refined_mask)
        previous_mask = refined_mask
    else:
        output = frame
        previous_mask = None  # reset temporal smoothing
    
    # Draw HUD
    draw_hud(output, fps, invisibility_on, gesture)
    
    # Display
    cv2.imshow("Invisibility Cam", output)
    
    # Handle keyboard
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27: break
    if key == ord('i'): invisibility_on = not invisibility_on
    if key == ord('r'): run_background_calibration()

cleanup and release camera
```

---

## Performance Tips

1. **Downscale for processing**: Run segmentation and hand detection on a smaller frame (e.g., 640x360), then upscale the mask to full resolution for compositing.
2. **Skip hand detection frames**: Only run gesture detection every 2–3 frames; hands don't move that fast for gesture purposes.
3. **Reuse MediaPipe instances**: Create `mp.solutions.hands.Hands()` and `mp.solutions.selfie_segmentation.SelfieSegmentation()` once, not per frame.
4. **NumPy vectorization**: All mask operations should be vectorized NumPy — no Python for-loops over pixels.
5. **Target**: 25+ FPS on a modern laptop CPU.

---

## Transition Effect (Nice to Have)

When invisibility toggles ON/OFF, don't switch instantly. Fade over ~10 frames:
- Maintain a `blend_factor` that goes from 0.0 to 1.0 over 10 frames.
- `output = blend_factor * invisible_frame + (1 - blend_factor) * normal_frame`
- This creates a smooth "appearing/disappearing" effect.

---

## README.md Should Include

1. Project title + one-line description
2. Screenshot/GIF placeholder
3. Features list
4. Requirements (Python version, OS)
5. Installation: `pip install -r requirements.txt`
6. Usage: `python main.py`
7. Controls (keyboard shortcuts)
8. How it works (brief technical explanation)
9. Troubleshooting (camera not found, low FPS tips)

---

## Requirements.txt

```
opencv-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
```

---

## Summary

The key insight: this is NOT a complex ML project. It's a **compositing trick** — store a clean background, detect when to activate, mask out the person, paste the background where the person was. The magic is in the **mask quality** (morphology + blur + temporal smoothing) and the **polish** (HUD, transitions, calibration UX). Build it module by module, test each piece, make it look professional.
