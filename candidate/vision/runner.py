"""
CLI & Stream Runner for Level 3 Live Prompt-Driven Object Segmentation & Localization.

Supports:
  - Complete video file: `--video path/to/video.mp4`
  - Live frame-by-frame stream: `--live 0` (webcam), `--live path/to/frame_dir`,
    or `--live http://host:port/stream`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

from grounder import AsyncVisionGrounder
from segmenter_tracker import VisionPipeline, render_overlay


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def iter_video_frames(video_path: str) -> Iterator[Tuple[np.ndarray, float, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1e-3:
        fps = 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (idx / fps) * 1000.0
            yield frame, ts_ms, fps
            idx += 1
    finally:
        cap.release()


def iter_live_frames(source: str, max_frames: int = 0) -> Iterator[Tuple[np.ndarray, float, float]]:
    p = Path(source)
    if p.exists() and p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise RuntimeError(f"No image frames found in directory: {source}")
        t0 = time.perf_counter()
        for idx, fp in enumerate(files):
            if max_frames > 0 and idx >= max_frames:
                break
            img = cv2.imread(str(fp))
            if img is None:
                continue
            ts_ms = (time.perf_counter() - t0) * 1000.0
            yield img, ts_ms, 30.0
        return

    cam_or_url: object = int(source) if source.isdigit() else source
    if isinstance(cam_or_url, int) and hasattr(cv2, "CAP_AVFOUNDATION"):
        cap = cv2.VideoCapture(cam_or_url, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_or_url)
    else:
        cap = cv2.VideoCapture(cam_or_url)  # type: ignore[arg-type]
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live stream source: {source}")
    if isinstance(cam_or_url, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    t0 = time.perf_counter()
    idx = 0
    warmup_failures = 0
    try:
        while True:
            if max_frames > 0 and idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                # macOS/USB webcams often drop the first few frames while sensor initializes
                if isinstance(cam_or_url, int) and idx == 0 and warmup_failures < 40:
                    warmup_failures += 1
                    time.sleep(0.05)
                    continue
                break
            ts_ms = (time.perf_counter() - t0) * 1000.0
            yield frame, ts_ms, 30.0
            idx += 1
    finally:
        cap.release()


def run_pipeline(
    prompt: str,
    video_path: str | None = None,
    live_source: str | None = None,
    output_dir: str = "candidate/vision/out",
    grounder_mode: str = "auto",
    preview: bool = False,
    max_frames: int = 0,
    json_override: dict | None = None,
    keyframe_interval: int = 45,
) -> dict:
    if bool(video_path) == bool(live_source):
        raise ValueError("Provide exactly one of --video or --live.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    grounder = AsyncVisionGrounder(mode=grounder_mode, json_override=json_override)
    pipeline = VisionPipeline(grounder=grounder, keyframe_interval_frames=keyframe_interval)

    frames_iter = (
        iter_video_frames(video_path)
        if video_path
        else iter_live_frames(live_source or "0", max_frames=max_frames)
    )

    writer = None
    latencies_ms: list[float] = []
    status_counts: dict[str, int] = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}

    try:
        with tracks_path.open("w", encoding="utf-8") as tf:
            for frame, ts_ms, src_fps in frames_iter:
                t0 = time.perf_counter()
                record, mask = pipeline.process_frame(frame, ts_ms, prompt)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1

                tf.write(json.dumps(record) + "\n")

                if writer is None:
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_path), fourcc, min(30.0, max(10.0, src_fps)), (w, h))

                vis = render_overlay(frame, mask, record, prompt)
                writer.write(vis)

                if preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
        pipeline.close()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    sustained_fps = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0

    return {
        "prompt": prompt,
        "grounder_backend": grounder.backend_name,
        "frames_processed": len(latencies_ms),
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": sustained_fps,
        "status_counts": status_counts,
        "tracks_jsonl": str(tracks_path),
        "annotated_mp4": str(video_out_path),
    }


def main() -> None:
    default_out = str(Path(__file__).resolve().parent / "out")
    parser = argparse.ArgumentParser(description="Level 3 Live Prompt-Driven Object Segmentation & Localization")
    parser.add_argument("--prompt", default="person", help="Plain-English target object description (default: person)")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Live source: webcam index (0), frame directory, or stream URL")
    parser.add_argument("--output-dir", default=default_out, help="Directory for tracks.jsonl and annotated.mp4")
    parser.add_argument("--grounder", default="auto", choices=["auto", "live", "mock"], help="Grounding backend")
    parser.add_argument("--grounding-json", default=None, help="Optional JSON string for manual/offline grounding override")
    parser.add_argument("--keyframe-interval", type=int, default=45, help="Frames between async VLM refresh calls")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for live stream testing")
    parser.add_argument("--preview", action="store_true", help="Display live OpenCV preview window")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview window when auto-launching webcam")
    args = parser.parse_args()

    live_source = args.live
    preview = args.preview
    if not args.video and not live_source:
        live_source = "0"
        if not args.no_preview:
            preview = True

    override = json.loads(args.grounding_json) if args.grounding_json else None
    summary = run_pipeline(
        prompt=args.prompt,
        video_path=args.video,
        live_source=live_source,
        output_dir=args.output_dir,
        grounder_mode=args.grounder,
        preview=preview,
        max_frames=args.max_frames,
        json_override=override,
        keyframe_interval=args.keyframe_interval,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
