#!/opt/homebrew/bin/python3
"""
One-command live webcam launcher for Level 3 (Gemini VLM + High-FPS Local Segmentation).

Usage:
    python3 candidate/vision/live_camera.py
    python3 candidate/vision/live_camera.py "the red coffee mug"
"""

from __future__ import annotations

import getpass
import json
import os
import sys
from pathlib import Path

# If launched via macOS /usr/bin/python3 (which lacks cv2/numpy), seamlessly re-exec with Homebrew python3
try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    hb_py = "/opt/homebrew/bin/python3"
    if os.path.exists(hb_py) and os.path.realpath(sys.executable) != os.path.realpath(hb_py):
        os.execv(hb_py, [hb_py, *sys.argv])
    raise

from grounder import load_dotenv_file
from runner import run_pipeline

DEFAULT_PROMPT = "person"


def main() -> None:
    if "--check" in sys.argv:
        print(f"OK python={sys.executable} cv2={cv2.__version__}")
        return

    load_dotenv_file()

    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:]).strip()
    elif sys.stdin.isatty():
        typed = input(f"What should the camera detect? [Enter for '{DEFAULT_PROMPT}']: ").strip()
        prompt = typed or DEFAULT_PROMPT
    else:
        prompt = DEFAULT_PROMPT

    has_key = bool(
        os.environ.get("VISION_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )

    if not has_key and sys.stdin.isatty():
        entered = getpass.getpass(
            "Enter Gemini/OpenAI API key (or press Enter for offline mode): "
        ).strip()
        if entered:
            os.environ["VISION_API_KEY"] = entered
            has_key = True

    out_dir = str(Path(__file__).resolve().parent / "out" / "live_camera")
    mode_label = "live VLM (auto-detected Gemini/OpenAI)" if has_key else "offline color/salience mode"
    print(f"[ATLAS Level 3] Starting webcam (source=0) | prompt={prompt!r} | mode={mode_label}")
    print("[ATLAS Level 3] Press 'q' inside the preview window to stop and save outputs.")

    summary = run_pipeline(
        prompt=prompt,
        live_source="0",
        output_dir=out_dir,
        grounder_mode="auto",
        preview=True,
        keyframe_interval=25,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
