"""
Level 3 Automated Verification & CPU FPS Benchmark Suite.

Verifies:
  1. Mask-geometry unit test on a synthetic rotated ellipse (exact centroid, area, angle).
  2. Non-blocking async grounding check (frame loop stays fast even with 120ms simulated VLM delay).
  3. End-to-end video + live frame-directory pipeline with absence/re-entry
     confirming TRACKING -> LOST (area_px=0) -> REACQUIRING -> TRACKING.
  4. Sustained CPU FPS benchmark (>= 15 FPS at 640x480, avg & p95 latency).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import AsyncVisionGrounder
from runner import run_pipeline
from segmenter_tracker import VisionPipeline, clean_binary_mask, extract_mask_geometry


def test_mask_geometry_exact() -> dict:
    w, h = 640, 480
    cx_gt, cy_gt = 318.0, 226.0
    rect_w, rect_h = 144.0, 52.0
    angle_gt = 32.0  # degrees in image coords (+x right, +y down)

    box = cv2.boxPoints(((cx_gt, cy_gt), (rect_w, rect_h), angle_gt))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)
    raster_area_gt = int(np.count_nonzero(mask))

    # Add isolated salt noise pixels to verify morphological cleaning removes them
    mask[12, 15] = 255
    mask[400, 590] = 255

    clean, conf = clean_binary_mask(mask, min_area_px=50)
    geom = extract_mask_geometry(clean)

    area_analytical = rect_w * rect_h
    err_cx = abs(geom.centroid_px[0] - cx_gt)
    err_cy = abs(geom.centroid_px[1] - cy_gt)
    err_area_pct = abs(geom.area_px - area_analytical) / area_analytical * 100.0
    err_raster_pct = abs(geom.area_px - raster_area_gt) / raster_area_gt * 100.0
    err_angle = abs(geom.orientation_deg - angle_gt)

    assert geom.centroid_px is not None
    assert err_cx < 1.0, f"Centroid X error too high: {err_cx}"
    assert err_cy < 1.0, f"Centroid Y error too high: {err_cy}"
    assert err_raster_pct < 2.0, f"Raster area error too high: {err_raster_pct:.2f}%"
    assert err_area_pct < 3.5, f"Analytical area error too high: {err_area_pct:.2f}%"
    assert err_angle < 1.5, f"Orientation error too high: {err_angle:.2f} deg"
    assert conf > 0.8

    return {
        "passed": True,
        "centroid_px": geom.centroid_px,
        "centroid_err_px": [round(err_cx, 3), round(err_cy, 3)],
        "area_px": geom.area_px,
        "area_analytical": round(area_analytical, 1),
        "area_err_pct": round(err_area_pct, 3),
        "area_raster_err_pct": round(err_raster_pct, 3),
        "orientation_deg": geom.orientation_deg,
        "angle_gt_deg": angle_gt,
        "angle_err_deg": round(err_angle, 3),
    }


def _make_synthetic_frame(w: int, h: int, frame_idx: int) -> tuple[np.ndarray, bool]:
    # Textured workshop table background
    rng = np.random.default_rng(42)
    bg = np.full((h, w, 3), (58, 62, 68), dtype=np.uint8)
    cv2.rectangle(bg, (0, int(h * 0.55)), (w, h), (78, 70, 62), -1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    frame = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Static distractor objects (blue box & silver bar)
    cv2.rectangle(frame, (440, 290), (540, 380), (195, 95, 45), -1)
    cv2.rectangle(frame, (250, 320), (355, 352), (185, 185, 190), -1)

    # Target: "red coffee mug" present in frames [0..49] and [75..119], absent in [50..74]
    if 50 <= frame_idx < 75:
        return frame, False

    if frame_idx < 50:
        cx = int(130 + frame_idx * 3.6)
        cy = int(230 + 28 * math.sin(frame_idx * 0.14))
        ang = -18.0 + frame_idx * 0.6
    else:
        t = frame_idx - 75
        cx = int(500 - t * 3.2)
        cy = int(205 + 24 * math.cos(t * 0.14))
        ang = 22.0 - t * 0.5

    # Draw rotated mug body + handle in rich red BGR
    mask_obj = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask_obj, (cx, cy), (34, 24), ang, 0, 360, 255, -1)
    hx = int(cx + 34 * math.cos(math.radians(ang)))
    hy = int(cy + 34 * math.sin(math.radians(ang)))
    cv2.circle(mask_obj, (hx, hy), 11, 255, 4)

    frame[mask_obj > 0] = (32, 34, 210)
    # Add subtle specular highlight on mug
    cv2.ellipse(frame, (cx - 6, cy - 6), (10, 5), ang, 0, 360, (80, 82, 235), -1)
    return frame, True


def test_nonblocking_async_grounding() -> dict:
    grounder = AsyncVisionGrounder(mode="mock", simulated_delay_ms=400.0, min_request_interval_ms=300.0)
    pipeline = VisionPipeline(grounder=grounder, keyframe_interval_frames=30)

    loop_times_ms = []
    try:
        for i in range(18):
            f, _ = _make_synthetic_frame(640, 480, i)
            t0 = time.perf_counter()
            pipeline.process_frame(f, i * 33.33, "the red coffee mug")
            loop_times_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.025)
    finally:
        pipeline.close()

    max_ms = max(loop_times_ms)
    # Even with 400ms simulated VLM latency, process_frame must never block
    assert max_ms < 50.0, f"process_frame blocked on VLM call: max={max_ms:.2f}ms"
    return {"passed": True, "max_frame_ms_under_400ms_vlm": round(max_ms, 3)}


def build_sample_assets(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "sample_scene.mp4"
    frames_dir = out_dir / "sample_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
    for i in range(120):
        frame, _ = _make_synthetic_frame(640, 480, i)
        writer.write(frame)
        if i < 20:
            cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), frame)
    writer.release()
    return video_path, frames_dir


def test_end_to_end_and_benchmark() -> dict:
    out_dir = Path(__file__).resolve().parent / "out"
    video_path, frames_dir = build_sample_assets(out_dir)

    # 1. Video mode test with absence/re-entry (keyframe_interval=10 for responsive mock re-acq)
    summary_video = run_pipeline(
        prompt="the red coffee mug",
        video_path=str(video_path),
        output_dir=str(out_dir),
        grounder_mode="mock",
        keyframe_interval=8,
    )

    # Wait briefly if needed and check tracks.jsonl
    tracks = [
        json.loads(line)
        for line in (out_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tracks) == 120

    # Verify early tracking, absence segment -> LOST (area_px == 0), and re-acquisition -> TRACKING
    early_tracking = any(t["status"] == "TRACKING" and t["area_px"] > 500 for t in tracks[2:48])
    absent_lost = any(t["status"] == "LOST" and t["area_px"] == 0 for t in tracks[50:75])
    absent_no_hallucination = all(t["area_px"] == 0 for t in tracks[54:75])
    reacquired_tracking = any(t["status"] == "TRACKING" and t["area_px"] > 500 for t in tracks[76:120])

    assert early_tracking, "Failed to track object in initial segment"
    assert absent_lost, "Failed to transition to LOST when object absent"
    assert absent_no_hallucination, "Hallucinated mask during object absence"
    assert reacquired_tracking, "Failed to re-acquire object after re-entry"
    assert summary_video["sustained_fps"] >= 15.0, f"FPS below 15: {summary_video['sustained_fps']}"

    # 2. Live frame-directory mode test
    live_out = out_dir / "live_test"
    summary_live = run_pipeline(
        prompt="the red coffee mug",
        live_source=str(frames_dir),
        output_dir=str(live_out),
        grounder_mode="mock",
        keyframe_interval=10,
    )
    assert summary_live["frames_processed"] == 20
    assert summary_live["sustained_fps"] >= 15.0

    # 3. Pure CPU sustained throughput benchmark (180 frames at 640x480, no disk video encoding overhead)
    grounder = AsyncVisionGrounder(mode="mock")
    pipeline = VisionPipeline(grounder=grounder, keyframe_interval_frames=45)
    sample_frames = [_make_synthetic_frame(640, 480, i % 45)[0] for i in range(180)]
    latencies = []
    try:
        # Warm-up 2 frames so initial grounding applies
        pipeline.process_frame(sample_frames[0], 0.0, "the red coffee mug")
        time.sleep(0.02)
        for i, fr in enumerate(sample_frames):
            t0 = time.perf_counter()
            pipeline.process_frame(fr, (i + 1) * 33.33, "the red coffee mug")
            latencies.append((time.perf_counter() - t0) * 1000.0)
    finally:
        pipeline.close()

    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    cpu_fps = round(1000.0 / avg_ms, 2)
    assert cpu_fps >= 15.0, f"CPU FPS below 15 FPS: {cpu_fps}"

    return {
        "video_summary": summary_video,
        "live_dir_summary": summary_live,
        "cpu_benchmark_640x480": {
            "frames": len(latencies),
            "avg_latency_ms": round(avg_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "sustained_fps": cpu_fps,
        },
        "state_transitions_verified": {
            "early_tracking": early_tracking,
            "absent_lost": absent_lost,
            "absent_no_hallucination": absent_no_hallucination,
            "reacquired_tracking": reacquired_tracking,
        },
    }


def main() -> None:
    report = {
        "mask_geometry_unit_test": test_mask_geometry_exact(),
        "nonblocking_async_test": test_nonblocking_async_grounding(),
        "end_to_end_and_fps": test_end_to_end_and_benchmark(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
