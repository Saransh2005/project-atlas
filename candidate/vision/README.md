# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Independent high-FPS Computer Vision pipeline inside `candidate/vision/` that pairs **asynchronous plain-English VLM/LLM grounding** with a **fast CPU local segmentation & morphological mask tracker**.

---

## Architecture

1. **[`grounder.py`](./grounder.py)** — `AsyncVisionGrounder` runs VLM/LLM grounding in a background worker thread so the frame loop never blocks:
   - Reads `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL` (and optional `VISION_API_FORMAT=auto|openai|gemini`) from environment variables or `candidate/vision/.env`.
   - Supports **OpenAI-compatible Chat Completions Vision** and **Google Gemini REST `generateContent`** with zero extra HTTP packages (uses Python stdlib `urllib`).
   - Includes `MockVisionGrounder` (offline cue + JSON override mode) when no API key is set.
2. **[`segmenter_tracker.py`](./segmenter_tracker.py)** — `VisionPipeline.process_frame(frame, timestamp_ms, description)` runs on CPU at high FPS:
   - Fits a foreground-vs-background HSV + CIE Lab appearance model from the grounded region.
   - Segments a motion-predicted ROI per frame, applies morphological open/close denoising and connected-component filtering (`clean_binary_mask`), and rejects teleport/noise spikes.
   - Extracts centroid (px & normalized), tight AABB, oriented bounding box (`cv2.minAreaRect`), principal-axis orientation angle (via image moments), area, and velocity directly from the binary mask (`extract_mask_geometry`).
   - Reports `TRACKING`, `REACQUIRING`, or `LOST` (`area_px = 0` with empty mask when absent).
3. **[`runner.py`](./runner.py)** — Unified CLI supporting both complete video files (`--video`) and live streams (`--live` webcam index, frame directory, or HTTP stream URL), emitting `tracks.jsonl` and `annotated.mp4`.

---

## Setup (< 1 Minute)

Requires Python 3.10+ with `opencv-python` and `numpy`:

```bash
pip install -r candidate/vision/requirements.txt
```

---

## Plugging in a Live API Key (Zero Code Edits)

Copy `.env.example` to `.env` (never commit real keys) or export environment variables:

```bash
# OpenAI-compatible example
export VISION_API_URL="https://api.openai.com/v1/chat/completions"
export VISION_API_KEY="sk-..."
export VISION_MODEL="gpt-4o-mini"

# Or Google Gemini REST example
export VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
export VISION_API_KEY="AIza..."
export VISION_MODEL="gemini-2.5-flash"
```

Run in **1 command** on your live webcam (defaults to `"person"`, loads `.env` or prompts for Gemini/OpenAI key):

```bash
python3 candidate/vision/live_camera.py
# Or with a custom prompt:
python3 candidate/vision/live_camera.py "the silver wrench"
```

Or run `runner.py` directly on a video file or live stream:

```bash
# Default live webcam (source=0, prompt="person", preview enabled)
python3 candidate/vision/runner.py

# Complete video file
python3 candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4

# Live webcam (index 0) with live window preview
python3 candidate/vision/runner.py --prompt "the silver wrench" --live 0 --preview

# Live sequential frame directory or HTTP MJPEG stream
python3 candidate/vision/runner.py --prompt "the person holding a backpack" --live path/to/frames_dir
```

Outputs are saved to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.

---

## Offline Verification & CPU FPS Benchmark

```bash
python candidate/vision/test_and_benchmark.py
```

This verifies:
- Synthetic rotated-shape mask geometry (centroid, area, principal-axis angle),
- Non-blocking behavior under simulated 140 ms VLM latency,
- Full `TRACKING → LOST → REACQUIRING → TRACKING` transitions on both `--video` and `--live` frame directory modes,
- Sustained CPU sampling rate ($\ge 15\text{ FPS}$ at $640\times 480$).
