# Invisibility Cam

Make yourself disappear on webcam like Harry Potter's invisibility cloak — show an open palm to vanish, make a fist to reappear, a peace sign to recapture the background. Fully gesture-driven, minimal on-screen UI.

![Invisibility Cam demo placeholder](docs/demo.gif)

## Features

- **Real-time invisibility effect** — your body is replaced with the background behind you, live.
- **Fully gesture-controlled** — open palm toggles invisibility ON, closed fist toggles it OFF, a peace sign recaptures the background. No keyboard needed mid-session.
- **Robust background calibration** — captures 30 frames and takes the pixel-wise median, so a passing shadow or pet doesn't ruin the reference background.
- **High-quality mask refinement** — thresholding, denoising, morphological close/open + edge dilation, full-resolution Gaussian feathering, and temporal smoothing combine to produce a clean, non-flickery cutout with minimal holes.
- **Smooth fade transitions** — invisibility fades in/out over ~10 frames instead of popping instantly.
- **Minimal, professional overlay** — no FPS counter, no boxes or colored dots. Just a single small status label that appears while invisible, and nothing otherwise.
- **Keyboard fallback** — manual toggle, background recalibration, and quit are also available from the keyboard if you'd rather not use gestures.

## Requirements

- Python 3.9 – 3.12 (MediaPipe does not yet support 3.13+/3.14; this project was built and tested against Python 3.11)
- A working webcam
- Windows, macOS, or Linux
- A modern CPU (25+ FPS target on a typical laptop)

## Installation

```bash
# From the project directory
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** `requirements.txt` pins `mediapipe<1.0.0` deliberately. MediaPipe 1.0+ removed the legacy `mp.solutions` API (Hands, Selfie Segmentation, drawing utils) that this project relies on, in favor of a new Tasks API that requires separately downloaded model bundles. Sticking to the `0.10.x` line keeps the simple, dependency-free setup described here.

## Usage

```bash
python main.py
```

On startup you'll see a 3-second countdown asking you to step out of frame — stay out of the shot until it finishes capturing. Then step back in, show an open palm, and disappear.

## Controls

| Gesture | Action |
|---------|--------|
| ✋ Open palm (5 fingers extended) | Turn invisibility ON |
| ✊ Closed fist (0 fingers extended) | Turn invisibility OFF |
| ✌️ Peace sign (only index + middle extended) | Recapture background — step out of frame right after making this gesture |

| Key (fallback) | Action |
|-----|--------|
| `I` | Manually toggle invisibility ON/OFF |
| `R` | Recapture background (restart calibration) |
| `Q` / `Esc` | Quit application |

Gestures are debounced with a 1.5-second cooldown after each action, so briefly transitioning between poses won't cause flickering or repeated triggers.

## How It Works

This is not a complex ML project — it's a **compositing trick**:

1. **Calibration**: On startup (and whenever you make a peace sign or press `R`), the app asks you to step out of frame, then captures 30 frames and takes their pixel-wise **median** as the reference background. Median is used instead of mean/single-frame because it's robust to transient motion during capture. It's critical that you actually leave the shot — if you (or anyone) stays in frame during capture, the median will treat that person as part of the "background," and they'll show up as a dark cutout later instead of vanishing cleanly.
2. **Gesture detection** (`gesture.py`): MediaPipe Hands extracts 21 hand landmarks per frame (throttled to every 2nd frame for performance). For each finger, the tip landmark's position is compared to its PIP joint to determine if it's extended. Five extended fingers → open palm → invisibility ON. Zero extended → fist → invisibility OFF. Only index + middle extended → peace sign → recapture background.
3. **Segmentation** (`segmentation.py`): When invisibility is ON, MediaPipe Selfie Segmentation produces a per-pixel confidence mask of "person vs. background" on a downscaled frame (for speed). The raw mask is then:
   - Thresholded to binary (`> 0.55` confidence)
   - Denoised with a median blur, then cleaned up with morphological close (fills holes) and open (removes noise specks), then dilated slightly to reclaim thin edges like hair and fingers
   - Upscaled to full display resolution, *then* feathered with a Gaussian blur — feathering after upscaling (not before) avoids blocky, stair-stepped edges
   - Temporally smoothed by blending 70% of the current mask with 30% of the previous frame's mask, to reduce flicker
4. **Compositing**: The final frame is computed pixel-wise as `output = background * mask + live_frame * (1 - mask)` — background pixels show through wherever the mask says "person," live pixels show through everywhere else.
5. **Overlay**: Deliberately minimal — no FPS counter, no boxed status panels. A single small, muted-color "Invisible" label appears in the corner only while the effect is active, and calibration shows a brief dimmed countdown. Everything else is the raw video feed.

## Troubleshooting

**Camera not found / `Could not open camera at index 0`**
- Make sure no other application (Zoom, Teams, another Python process) is holding the webcam.
- Try changing `CAMERA_INDEX` in `config.py` to `1`, `2`, etc. if you have multiple cameras.
- On Windows, some webcams work more reliably with `cv2.VideoCapture(index, cv2.CAP_DSHOW)` — you can adjust `main.py` if needed.

**Low FPS / laggy video**
- Lower `SEGMENTATION_PROCESS_WIDTH` / `SEGMENTATION_PROCESS_HEIGHT` in `config.py` (e.g. `480x270`) — segmentation runs on a downscaled frame and is the most expensive step.
- Increase `GESTURE_DETECT_EVERY_N_FRAMES` in `config.py` so hand tracking runs less often.
- Lower `FRAME_WIDTH` / `FRAME_HEIGHT` for the camera capture itself.
- Close other CPU-heavy applications.
- On Windows, the camera opens via the DirectShow backend (`cv2.CAP_DSHOW`) automatically, which is generally faster to start and less prone to auto-exposure flicker than the default backend.
- The mask pipeline (`segmentation.py`) is tuned to feather and blend at reduced resolution rather than full frame resolution, and caches the background as a pre-converted float array so it isn't reconverted every frame — both were measured to give a ~3-4x speedup over a naive implementation.

**The invisibility effect looks patchy, has holes, or shows a dark silhouette**
- Make sure you (and anyone else) were **completely out of the camera's view** during the "Capturing background" countdown — staying in frame gets your body baked into the reference background as a dark cutout.
- Recalibrate with a peace sign or `R` — lighting may have changed since the last calibration.
- Make sure the background doesn't change after calibration (no moving curtains, changing screens, etc. in frame).
- Try tuning `MASK_THRESHOLD`, `MORPH_KERNEL_SIZE`, or `MASK_BLUR_SIZE` in `config.py`.

**Gestures aren't being detected**
- Make sure your hand is clearly visible and well-lit within frame.
- Hold the pose for a moment — detection is throttled to every other frame.
- For the peace sign specifically, keep the thumb, ring, and pinky fingers curled — only index and middle should be up.

**`mediapipe` fails to install / `ImportError`**
- Confirm you're running Python 3.9–3.12 (`python --version`). MediaPipe wheels aren't published for 3.13+ at time of writing.
- Make sure you don't have both `opencv-python` and `opencv-contrib-python` installed at the same time — that can corrupt the `cv2` module. `requirements.txt` only installs `opencv-contrib-python`, which is a superset of `opencv-python`.

## Project Structure

```
invisible-cam/
├── main.py            # Entry point, main loop, HUD rendering
├── background.py      # Background capture, storage, median calibration
├── gesture.py          # Hand landmark detection, gesture classification, debounce
├── segmentation.py    # Person segmentation, mask refinement, compositing
├── config.py           # All tunable constants
├── requirements.txt
└── README.md
```
