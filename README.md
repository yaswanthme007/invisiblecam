# PhantomCam

**A real-time invisibility camera.** Show it a hand gesture and you vanish from the live feed — the room behind you fills back in, live, with no cut, no green screen, no filter look.

Built for **Hack The Limit 2026**.

[![Python](https://img.shields.io/badge/python-3.9%20--%203.12-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-contrib--python-5C3EE8.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.x-00A67E.svg)](https://developers.google.com/mediapipe)
[![Tests](https://img.shields.io/badge/tests-45%20passing-brightgreen.svg)](#running-the-tests)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](#license)

---

## Table of Contents

- [What it does](#what-it-does)
- [Features](#features)
- [Demo Script](#demo-script)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Controls](#controls)
- [Architecture](#architecture)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [Running the Tests](#running-the-tests)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [License](#license)

---

## What it does

PhantomCam is not a filter and not a green screen. It's a real-time compositing pipeline: it learns what an empty room looks like, watches your hand for a gesture, and — when you show it an open palm — replaces every pixel of *you* with the corresponding pixel of the *room behind you*, live, at webcam framerate. Show it a fist and you reappear. No markers, no green fabric, no post-processing — just a webcam and MediaPipe.

## Features

- **Real-time invisibility effect** — genuine background substitution, not a blur or a transparency filter. Your body is replaced pixel-for-pixel with the reference background.
- **Fully gesture-controlled** — open palm to vanish, fist to reappear, peace sign to recapture the background. No keyboard required mid-demo.
- **Robust background calibration** — median of 30 frames, resistant to a passing shadow or a moving pet during capture. Warns if the room is too dark for reliable segmentation.
- **High-quality mask refinement** — denoising, morphological hole-filling, edge-reclaiming dilation, full-resolution-equivalent feathering, and temporal smoothing, tuned across multiple rounds of testing to eliminate flicker and holes.
- **Low-frequency segmentation inference** — real MediaPipe inference runs on a fraction of frames; the mask is temporally propagated on the rest, cutting CPU cost with no visible quality loss for the common static-background case.
- **Cinematic activate/deactivate transition** — a brief edge glow pulses along the silhouette boundary during the fade, then disappears completely once the steady state is reached — the disappearance itself stays the impressive part.
- **Two HUD modes** — a full futuristic status HUD (FPS, subsystem status dots, gesture readout) for development, and a minimal Demo Mode (`D` key) that strips everything except a single subtle status label, for a clean on-stage presentation.
- **Resilient to real-world failure modes** — friendly messages instead of crashes for a missing/busy camera, a MediaPipe model load failure, or a mid-session segmentation error.

## Demo Script

The application is built around this exact flow:

1. Launch PhantomCam (`python main.py`).
2. Camera activates, calibration countdown begins.
3. Step out of frame.
4. PhantomCam captures the empty room.
5. Step back into frame.
6. Raise an open palm.
7. Gesture is recognized (visible in the HUD's gesture readout, or instantly in Demo Mode).
8. A brief glow traces your silhouette.
9. You completely disappear — the room behind you is unbroken.
10. Move around slightly while invisible — the mask tracks you.
11. Make a fist.
12. You reappear, with the same glow transition fading you back in.

Press `D` before presenting to switch to the clean Demo Mode HUD.

## Requirements

- Python 3.9 – 3.12 (MediaPipe does not support 3.13+; built and tested against Python 3.11)
- A working webcam
- Windows, macOS, or Linux (DirectShow camera backend used automatically on Windows)
- A modern CPU (no GPU required)

## Installation

```bash
git clone https://github.com/yaswanthme007/invisiblecam.git
cd invisiblecam

python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Why `mediapipe<1.0.0`:** MediaPipe 1.0+ removed the legacy `mp.solutions` API (Hands, Selfie Segmentation, drawing utils) this project uses, in favor of a Tasks API that needs separately downloaded model bundles. The `0.10.x` line keeps setup to a single `pip install`. `requirements.txt` also pins `opencv-contrib-python<5.0.0` — the 5.x line pulls in `numpy>=2`, which conflicts with MediaPipe's `numpy<2` requirement.

## Usage

```bash
python main.py
```

On launch, step out of frame for the 3-second countdown and subsequent capture — PhantomCam needs a clean, empty shot of the room to disappear you into later. Then step back in and show an open palm.

## Controls

| Gesture | Action |
|---|---|
| ✋ Open palm (5 fingers extended) | Turn invisibility ON |
| ✊ Closed fist (0 fingers extended) | Turn invisibility OFF |
| ✌️ Peace sign (only index + middle extended) | Recapture background — step out of frame right after making this gesture |

| Key (fallback) | Action |
|---|---|
| `I` | Manually toggle invisibility ON/OFF |
| `R` | Recapture background |
| `D` | Toggle Demo Mode (minimal HUD for presentations) |
| `Q` / `Esc` | Quit |

Gestures are edge-triggered with a 1.5s cooldown: an action fires once per distinct pose, and holding a pose (or still being mid-pose right after a multi-second background recapture) cannot re-fire it — you have to visibly release the gesture before showing it again re-arms it.

## Architecture

```
main.py                        Application controller — owns the frame loop
├── camera/capture.py          Webcam open + friendly error translation
├── vision/hands.py            MediaPipe Hands → gesture classification → debounced actions
├── vision/segmentation.py     MediaPipe Selfie Segmentation → mask refinement, throttled inference
├── background/calibration.py  Median-of-30-frames background capture + lighting check
├── effects/compositing.py     Background/live-frame blend (the actual "disappearance")
├── effects/transitions.py     Activate/deactivate glow + cross-fade
├── config/settings.py         Every tunable constant, in one place
└── ui/
    ├── hud.py                 Full futuristic status HUD
    └── onboarding.py          Calibration overlay + minimal Demo Mode status line
```

**Per-frame pipeline:**

```mermaid
flowchart LR
    A[Camera frame] --> B[vision/hands: gesture]
    B -->|open palm / fist / peace| C{action?}
    C -->|recapture| D[background/calibration]
    C -->|toggle| E[invisibility state]
    E -->|ON| F[vision/segmentation: throttled mask]
    F --> G[effects/compositing: blend into background]
    G --> H[effects/transitions: fade + glow]
    E -->|OFF| H
    H --> I[ui/hud or ui/onboarding]
    I --> J[Display]
```

1. **Calibration** (`background/calibration.py`) — step out of frame, 30 frames captured, pixel-wise **median** taken as the reference background. Median rejects transient motion during capture that a single snapshot or a mean would bake in. Mean brightness is checked against `MIN_CALIBRATION_BRIGHTNESS`; a dark room prints a warning rather than failing outright.
2. **Gesture detection** (`vision/hands.py`) — MediaPipe Hands extracts 21 landmarks every other frame. Each finger's tip-vs-PIP-joint position (tip-vs-IP x-position for the thumb, handedness-aware) determines extended/curled. Five extended → open palm. Zero → fist. Only index+middle → peace sign.
3. **Segmentation** (`vision/segmentation.py`) — MediaPipe Selfie Segmentation runs on a downscaled frame, throttled to 1 real inference per `SEGMENTATION_INFER_EVERY_N_FRAMES` calls — other frames reuse the last raw mask (temporal propagation) rather than paying for inference every frame. The raw mask is thresholded, denoised, morphologically cleaned (close fills holes, open removes speckle, a small dilation reclaims edges eroded by open), feathered with a Gaussian blur at the small processing resolution before upscaling to display resolution, then blended 70/30 with the previous frame's mask for temporal stability.
4. **Compositing** (`effects/compositing.py`) — `output = background * mask + live_frame * (1 - mask)`, implemented with `cv2` arithmetic ops against a background pre-converted to float32 once at calibration time rather than every frame.
5. **Transition** (`effects/transitions.py`) — during the activate/deactivate ramp, a thin glow traces the mask's edge band, its intensity following `sin(blend_factor * π)` so it's invisible at both steady states and peaks mid-transition. Steady states render with zero extra effect by design — the illusion, not the effect, should be what lands.
6. **HUD** (`ui/hud.py`, `ui/onboarding.py`) — the full HUD shows FPS, three subsystem status dots, current gesture, and invisibility state in translucent glass panels. Demo Mode (`D`) swaps this for a single muted status label, visible only while active.

## Performance

PhantomCam targets **30 FPS** on a modern laptop CPU with no GPU involved. The pipeline is deliberately built around a few concrete optimizations rather than brute-forcing every frame through every model:

- Segmentation inference runs on a downscaled frame and is throttled (`SEGMENTATION_INFER_EVERY_N_FRAMES`) — most frames reuse the last mask instead of paying for a fresh MediaPipe pass.
- Hand-gesture detection runs every other frame (`GESTURE_DETECT_EVERY_N_FRAMES`) — hands don't move fast enough to need per-frame tracking.
- The reference background is pre-cast to `float32` once at calibration time, not on every composited frame.
- HUD panels and the transition glow are drawn with ROI-scoped, `uint8` OpenCV operations rather than full-frame float conversions.

The full HUD shows a live, EMA-smoothed FPS counter and flags a **LOW FPS** warning below `config.LOW_FPS_THRESHOLD`.

## Troubleshooting

**Camera not found / "Could not open camera at index 0"**
- No other application (Zoom, Teams, another PhantomCam instance) should be holding the webcam.
- Change `CAMERA_INDEX` in `config/settings.py` if you have multiple cameras.
- PhantomCam already uses the DirectShow backend on Windows automatically for faster, more reliable camera opening.

**Low FPS / laggy video**
- The full HUD (not Demo Mode) shows a live FPS counter and flags a "LOW FPS" tag below `LOW_FPS_THRESHOLD` (default 15).
- Lower `SEGMENTATION_PROCESS_WIDTH`/`HEIGHT` in `config/settings.py`.
- Increase `SEGMENTATION_INFER_EVERY_N_FRAMES` to run real inference even less often (mask propagation will hide most of the gap for a static background).
- Increase `GESTURE_DETECT_EVERY_N_FRAMES` so hand tracking runs less often.

**The invisibility effect looks patchy, has holes, or shows a dark silhouette**
- Make sure everyone was completely out of frame during calibration — staying in frame gets baked into the reference background as a dark cutout.
- Recalibrate with a peace sign or `R` if lighting changed.
- Check the console for a lighting warning after calibration.

**Gestures aren't being detected**
- Keep your hand clearly visible and well-lit.
- For the peace sign, keep thumb/ring/pinky curled — only index and middle up.

## Running the Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

45 tests cover gesture classification, mask refinement, compositing math, transitions, HUD rendering, background calibration, camera error handling, and full end-to-end session orchestration (manual toggle, recalibration, Demo Mode, camera/model/segmentation failure fallbacks) — all against real behavior, not mocks, wherever the dependency (a real webcam) allows it.

## Project Structure

See [Architecture](#architecture) above for the full breakdown; `tests/` mirrors the package layout one test file per module.

## Roadmap

Ideas that didn't make the cut for this build, kept here rather than half-implemented:

- Multi-person segmentation (currently tuned for a single subject)
- Configurable background source (video loop instead of a static calibrated frame)
- On-screen gesture-training mode for custom poses

## License

[MIT](LICENSE) — do whatever you'd like with this, credit is appreciated but not required.
