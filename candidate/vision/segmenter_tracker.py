"""
High-FPS Local Segmentation, Morphological Mask Cleaning, and Spatial Geometry Pipeline.

Exposes:
  - `clean_binary_mask(raw_mask, ...)`: morphological open/close + connected-component selection
  - `extract_mask_geometry(mask, ...)`: exact centroid, AABB, OBB, orientation angle, area, velocity
  - `VisionPipeline`: non-blocking hybrid VLM grounder + fast CPU local mask tracker with
    `process_frame(frame, timestamp_ms, description) -> result`
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from grounder import AsyncVisionGrounder, GroundingResult


@dataclass
class MaskGeometry:
    area_px: int
    area_pct: float
    centroid_px: Optional[list[float]]
    centroid_norm: Optional[list[float]]
    bbox: Optional[list[int]]  # [x, y, w, h]
    orientation_deg: Optional[float]  # principal axis angle in [-90, 90] deg
    oriented_box: Optional[list[list[float]]]  # 4 corners [[x,y], ...]
    velocity_px_s: list[float]


def clean_binary_mask(
    raw_mask: np.ndarray,
    expected_center: Optional[tuple[float, float]] = None,
    expected_area: Optional[float] = None,
    min_area_px: int = 40,
    max_jump_px: float = 160.0,
) -> tuple[np.ndarray, float]:
    """
    Apply morphological denoising (open + close) and select the best connected component.
    Returns (cleaned_uint8_mask_0_255, component_confidence).
    """
    h, w = raw_mask.shape[:2]
    mask = (raw_mask > 0).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8), 0.0

    best_idx = -1
    best_score = -1.0

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        dist_score = 1.0
        if expected_center is not None:
            dist = math.hypot(cx - expected_center[0], cy - expected_center[1])
            if dist > max_jump_px:
                continue
            dist_score = math.exp(-(dist * dist) / (2.0 * (0.45 * max_jump_px) ** 2))

        area_score = 1.0
        if expected_area is not None and expected_area > 0:
            ratio = area / expected_area
            if ratio < 0.15 or ratio > 2.4:
                continue
            area_score = math.exp(-abs(math.log(max(ratio, 1e-4))))

        score = float(area) * dist_score * area_score
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return np.zeros((h, w), dtype=np.uint8), 0.0

    clean = np.where(labels == best_idx, np.uint8(255), np.uint8(0))
    # Fill any tiny interior holes cleanly via close
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)
    conf = min(1.0, best_score / max(1.0, float(stats[best_idx, cv2.CC_STAT_AREA])))
    return clean, float(conf)


def extract_mask_geometry(
    mask: np.ndarray,
    prev_centroid_px: Optional[list[float]] = None,
    dt_s: float = 0.0,
) -> MaskGeometry:
    """
    Compute exact spatial geometry directly from the cleaned binary mask.
    Never copies a bounding box — all metrics derive from mask pixels/moments.
    """
    h, w = mask.shape[:2]
    m = cv2.moments((mask > 0).astype(np.uint8), binaryImage=True)
    area_px = int(round(m["m00"]))

    if area_px <= 0:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            orientation_deg=None,
            oriented_box=None,
            velocity_px_s=[0.0, 0.0],
        )

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    area_pct = round(100.0 * area_px / float(h * w), 4)

    # Principal axis orientation from central second moments
    denom = m["mu20"] - m["mu02"]
    if abs(denom) < 1e-9 and abs(m["mu11"]) < 1e-9:
        angle_deg = 0.0
    else:
        angle_rad = 0.5 * math.atan2(2.0 * m["mu11"], denom)
        angle_deg = float(math.degrees(angle_rad))

    bx, by, bw, bh = cv2.boundingRect((mask > 0).astype(np.uint8))

    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_pts: Optional[list[list[float]]] = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        pts = cv2.boxPoints(rect)
        obb_pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]

    vel = [0.0, 0.0]
    if prev_centroid_px is not None and dt_s > 1e-4:
        vel = [
            round((cx - prev_centroid_px[0]) / dt_s, 2),
            round((cy - prev_centroid_px[1]) / dt_s, 2),
        ]

    return MaskGeometry(
        area_px=area_px,
        area_pct=area_pct,
        centroid_px=[round(cx, 2), round(cy, 2)],
        centroid_norm=[round(cx / w, 5), round(cy / h, 5)],
        bbox=[int(bx), int(by), int(bw), int(bh)],
        orientation_deg=round(angle_deg, 2),
        oriented_box=obb_pts,
        velocity_px_s=vel,
    )


class AppearanceModel:
    """
    Fast multi-modal foreground-vs-background HSV+Lab likelihood segmenter initialized from a
    VLM bounding box and updated smoothly during confident tracking.
    """

    def __init__(self) -> None:
        self.fg_hist_hs: Optional[np.ndarray] = None
        self.bg_hist_hs: Optional[np.ndarray] = None
        self.fg_hist_ab: Optional[np.ndarray] = None
        self.bg_hist_ab: Optional[np.ndarray] = None
        self.fg_hist_l: Optional[np.ndarray] = None
        self.bg_hist_l: Optional[np.ndarray] = None
        self.fg_lab_mean: Optional[np.ndarray] = None
        self.bg_lab_mean: Optional[np.ndarray] = None
        self.fg_lab_std: Optional[np.ndarray] = None
        self.is_chromatic: bool = True

    def fit(self, frame_bgr: np.ndarray, bbox_px: list[int]) -> None:
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = bbox_px
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w, x + bw)
        y1 = min(h, y + bh)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return

        # Core foreground: centered ellipse (avoids background wall corners inside rectangular VLM boxes)
        # Background: all pixels in the frame outside the VLM bbox (plus outer ring)
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        ecx = int(round(0.5 * (x0 + x1)))
        ecy = int(round(0.5 * (y0 + y1)))
        erx = max(3, int(round(0.36 * (x1 - x0))))
        ery = max(3, int(round(0.40 * (y1 - y0))))
        cv2.ellipse(fg_mask, (ecx, ecy), (erx, ery), 0, 0, 360, 255, -1)
        if np.count_nonzero(fg_mask) < 10:
            fg_mask[y0:y1, x0:x1] = 255

        bg_mask = np.full((h, w), 255, dtype=np.uint8)
        bg_mask[y0:y1, x0:x1] = 0
        if np.count_nonzero(bg_mask) < int(0.05 * h * w):
            # When the VLM box spans almost the entire frame, use outer frame perimeter as background prior
            m_x = max(8, int(0.08 * w))
            m_y = max(8, int(0.08 * h))
            bg_mask[:] = 255
            bg_mask[m_y:h - m_y, m_x:w - m_x] = 0

        frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        frame_lab_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab)
        frame_lab = frame_lab_u8.astype(np.float32)

        fg_hs = cv2.calcHist([frame_hsv], [0, 1], fg_mask, [24, 16], [0, 180, 0, 256])
        fg_hs = (fg_hs + 0.5) / (float(np.sum(fg_hs)) + 0.5 * 24 * 16)

        fg_ab = cv2.calcHist([frame_lab_u8], [1, 2], fg_mask, [16, 16], [0, 256, 0, 256])
        fg_ab = (fg_ab + 0.5) / (float(np.sum(fg_ab)) + 0.5 * 16 * 16)

        fg_l = cv2.calcHist([frame_lab_u8], [0], fg_mask, [16], [0, 256]).ravel()
        fg_l = (fg_l + 0.5) / (float(np.sum(fg_l)) + 0.5 * 16)

        if np.count_nonzero(bg_mask) >= 32:
            bg_hs = cv2.calcHist([frame_hsv], [0, 1], bg_mask, [24, 16], [0, 180, 0, 256])
            bg_hs = (bg_hs + 0.5) / (float(np.sum(bg_hs)) + 0.5 * 24 * 16)
            bg_ab = cv2.calcHist([frame_lab_u8], [1, 2], bg_mask, [16, 16], [0, 256, 0, 256])
            bg_ab = (bg_ab + 0.5) / (float(np.sum(bg_ab)) + 0.5 * 16 * 16)
            bg_l = cv2.calcHist([frame_lab_u8], [0], bg_mask, [16], [0, 256]).ravel()
            bg_l = (bg_l + 0.5) / (float(np.sum(bg_l)) + 0.5 * 16)
            bg_lab = frame_lab[bg_mask > 0]
            self.bg_lab_mean = np.median(bg_lab[::max(1, len(bg_lab) // 2000)], axis=0)
        else:
            bg_hs = np.full_like(fg_hs, 1.0 / (24 * 16))
            bg_ab = np.full_like(fg_ab, 1.0 / (16 * 16))
            bg_l = np.full_like(fg_l, 1.0 / 16.0)
            self.bg_lab_mean = None

        fg_hsv_vals = frame_hsv[fg_mask > 0]
        self.is_chromatic = float(np.median(fg_hsv_vals[:, 1])) > 42.0

        fg_lab = frame_lab[fg_mask > 0]
        self.fg_lab_mean = np.median(fg_lab, axis=0)
        self.fg_lab_std = np.maximum(np.std(fg_lab, axis=0), np.array([18.0, 12.0, 12.0], dtype=np.float32))
        self.fg_hist_hs = fg_hs
        self.bg_hist_hs = bg_hs
        self.fg_hist_ab = fg_ab
        self.bg_hist_ab = bg_ab
        self.fg_hist_l = fg_l
        self.bg_hist_l = bg_l

    def segment_roi(
        self,
        frame_bgr: np.ndarray,
        pred_center: tuple[float, float],
        pred_size: tuple[float, float],
    ) -> tuple[np.ndarray, float]:
        """
        Segment foreground object inside a predicted ROI.
        Returns (full_frame_raw_mask_uint8, appearance_score).
        """
        h, w = frame_bgr.shape[:2]
        if self.fg_lab_mean is None or self.fg_hist_hs is None or self.fg_hist_ab is None or self.fg_hist_l is None:
            return np.zeros((h, w), dtype=np.uint8), 0.0

        bw, bh = max(24.0, pred_size[0]), max(24.0, pred_size[1])
        half_w = min(int(w * 0.5), max(40, int(bw * 0.85)))
        half_h = min(int(h * 0.5), max(40, int(bh * 0.85)))
        cx, cy = int(round(pred_center[0])), int(round(pred_center[1]))

        rx0 = max(0, cx - half_w)
        ry0 = max(0, cy - half_h)
        rx1 = min(w, cx + half_w)
        ry1 = min(h, cy + half_h)
        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            return np.zeros((h, w), dtype=np.uint8), 0.0

        roi_bgr = frame_bgr[ry0:ry1, rx0:rx1]
        roi_lab_u8 = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab)
        roi_lab = roi_lab_u8.astype(np.float32)

        l_bin = np.clip(roi_lab_u8[:, :, 0].astype(np.int32) >> 4, 0, 15)
        a_bin = np.clip(roi_lab_u8[:, :, 1].astype(np.int32) >> 4, 0, 15)
        b_bin = np.clip(roi_lab_u8[:, :, 2].astype(np.int32) >> 4, 0, 15)
        p_fg_ab = self.fg_hist_ab[a_bin, b_bin]
        p_bg_ab = self.bg_hist_ab[a_bin, b_bin]
        llr_ab = p_fg_ab / (p_fg_ab + p_bg_ab + 1e-9)

        p_fg_l = self.fg_hist_l[l_bin]
        p_bg_l = self.bg_hist_l[l_bin]
        llr_l = p_fg_l / (p_fg_l + p_bg_l + 1e-9)

        if self.is_chromatic:
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            h_bin = np.clip((roi_hsv[:, :, 0].astype(np.int32) * 24) // 180, 0, 23)
            s_bin = np.clip((roi_hsv[:, :, 1].astype(np.int32) * 16) // 256, 0, 15)
            p_fg = self.fg_hist_hs[h_bin, s_bin]
            p_bg = self.bg_hist_hs[h_bin, s_bin]
            llr_hs = p_fg / (p_fg + p_bg + 1e-9)
            prob = 0.50 * llr_hs + 0.35 * llr_ab + 0.15 * llr_l
            thresh = 0.48
        else:
            # Multi-modal Lab+L likelihood works robustly for people / mixed-tone objects
            prob = 0.65 * llr_ab + 0.35 * llr_l
            thresh = 0.50

        # Soft spatial prior centered at predicted location (prevents distant false positives)
        rh, rw = roi_bgr.shape[:2]
        local_cx = pred_center[0] - rx0
        local_cy = pred_center[1] - ry0
        yy, xx = np.ogrid[:rh, :rw]
        sx = max(18.0, 0.58 * bw)
        sy = max(18.0, 0.62 * bh)
        spatial = np.exp(-0.5 * (((xx - local_cx) / sx) ** 2 + ((yy - local_cy) / sy) ** 2))

        score_map = prob * (0.25 + 0.75 * spatial)
        roi_mask = (score_map >= thresh).astype(np.uint8) * 255

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry0:ry1, rx0:rx1] = roi_mask

        fg_vals = score_map[roi_mask > 0]
        mean_conf = float(np.mean(fg_vals)) if fg_vals.size > 0 else 0.0
        return full_mask, mean_conf


class VisionPipeline:
    """
    Hybrid VLM Grounder + High-FPS Local Segmentation & Mask Tracker.

    Core API:
        result, clean_mask = pipeline.process_frame(frame_bgr, timestamp_ms, description)
    """

    def __init__(
        self,
        grounder: Optional[AsyncVisionGrounder] = None,
        keyframe_interval_frames: int = 45,
        lost_grace_frames: int = 5,
        work_width: int = 640,
    ) -> None:
        self.grounder = grounder or AsyncVisionGrounder(mode="auto")
        self.keyframe_interval_frames = keyframe_interval_frames
        self.lost_grace_frames = lost_grace_frames
        self.work_width = work_width

        self.appearance = AppearanceModel()
        # Warm up OpenCV BGR->Lab LUT once at init so first tracked frame has no spike
        cv2.cvtColor(np.zeros((2, 2, 3), dtype=np.uint8), cv2.COLOR_BGR2Lab)
        self.frame_idx: int = 0
        self.status: str = "REACQUIRING"
        self.last_vlm_result: Optional[GroundingResult] = None
        self.last_vlm_sync_perf_ms: Optional[float] = None
        self.pending_vlm_frame: Optional[np.ndarray] = None

        self.pred_center: Optional[tuple[float, float]] = None
        self.pred_size: Optional[tuple[float, float]] = None
        self.velocity_px_s: list[float] = [0.0, 0.0]
        self.expected_area: Optional[float] = None
        self.prev_timestamp_ms: Optional[float] = None
        self.miss_streak: int = 0

    def _to_working_res(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w <= self.work_width:
            return frame_bgr, 1.0
        scale = self.work_width / float(w)
        resized = cv2.resize(frame_bgr, (self.work_width, max(1, int(round(h * scale)))))
        return resized, scale

    def _apply_grounding(self, g: GroundingResult, ref_frame: np.ndarray) -> None:
        self.last_vlm_result = g
        self.last_vlm_sync_perf_ms = time.perf_counter() * 1000.0
        if not g.present:
            # Ignore transient network errors during grace window; otherwise trust semantic VLM absence immediately
            if g.raw_error:
                self.miss_streak += 1
                if self.miss_streak > self.lost_grace_frames:
                    self.status = "LOST"
                    self.pred_center = None
                    self.expected_area = None
            else:
                self.status = "LOST"
                self.pred_center = None
                self.pred_size = None
                self.expected_area = None
                self.miss_streak = self.lost_grace_frames + 1
                self.appearance = AppearanceModel()
            return

        h, w = ref_frame.shape[:2]
        bx = int(round(g.bbox_norm[0] * w))
        by = int(round(g.bbox_norm[1] * h))
        bw = max(8, int(round(g.bbox_norm[2] * w)))
        bh = max(8, int(round(g.bbox_norm[3] * h)))
        cx = g.center_norm[0] * w
        cy = g.center_norm[1] * h

        self.appearance.fit(ref_frame, [bx, by, bw, bh])
        self.pred_center = (cx, cy)
        self.pred_size = (float(bw), float(bh))
        self.expected_area = float(bw * bh) * 0.65
        self.miss_streak = 0
        if self.status != "TRACKING":
            self.status = "REACQUIRING"

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """
        Process a single frame synchronously at high FPS while VLM grounding runs asynchronously.
        Returns (track_record_dict, full_res_binary_mask_uint8).
        """
        t_start = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        work_frame, scale = self._to_working_res(frame_bgr)
        wh, ww = work_frame.shape[:2]

        dt_s = 0.0
        if self.prev_timestamp_ms is not None and timestamp_ms > self.prev_timestamp_ms:
            dt_s = min(0.25, (timestamp_ms - self.prev_timestamp_ms) / 1000.0)
        self.prev_timestamp_ms = timestamp_ms

        # 1. Poll completed async VLM grounding result (non-blocking)
        polled = self.grounder.poll_result()
        if polled is not None:
            ref = self.pending_vlm_frame if self.pending_vlm_frame is not None else work_frame
            self._apply_grounding(polled, ref)
            self.pending_vlm_frame = None

        # 2. Fast local segmentation & mask propagation
        clean_work_mask = np.zeros((wh, ww), dtype=np.uint8)
        if self.pred_center is not None and self.pred_size is not None:
            pred_cx = max(0.0, min(float(ww - 1), self.pred_center[0] + self.velocity_px_s[0] * dt_s))
            pred_cy = max(0.0, min(float(wh - 1), self.pred_center[1] + self.velocity_px_s[1] * dt_s))

            raw_mask, seg_conf = self.appearance.segment_roi(work_frame, (pred_cx, pred_cy), self.pred_size)
            max_jump = max(90.0, 2.2 * max(self.pred_size[0], self.pred_size[1]))
            min_area = max(35, int(0.0008 * wh * ww))

            clean_work_mask, cc_conf = clean_binary_mask(
                raw_mask,
                expected_center=(pred_cx, pred_cy),
                expected_area=self.expected_area,
                min_area_px=min_area,
                max_jump_px=max_jump,
            )

            if np.count_nonzero(clean_work_mask) >= min_area and seg_conf >= 0.36 and cc_conf > 0.25:
                prev_c = list(self.pred_center) if self.status == "TRACKING" else None
                geom_w = extract_mask_geometry(clean_work_mask, prev_centroid_px=prev_c, dt_s=dt_s)
                if geom_w.centroid_px is not None and geom_w.bbox is not None:
                    if prev_c is not None and dt_s > 1e-4:
                        # EMA velocity smoothing
                        self.velocity_px_s = [
                            0.6 * self.velocity_px_s[0] + 0.4 * geom_w.velocity_px_s[0],
                            0.6 * self.velocity_px_s[1] + 0.4 * geom_w.velocity_px_s[1],
                        ]
                    self.pred_center = (geom_w.centroid_px[0], geom_w.centroid_px[1])
                    self.pred_size = (
                        0.7 * self.pred_size[0] + 0.3 * float(geom_w.bbox[2]),
                        0.7 * self.pred_size[1] + 0.3 * float(geom_w.bbox[3]),
                    )
                    self.expected_area = 0.8 * (self.expected_area or geom_w.area_px) + 0.2 * geom_w.area_px
                    self.miss_streak = 0
                    self.status = "TRACKING"
                else:
                    clean_work_mask[:] = 0
                    self._handle_miss()
            else:
                clean_work_mask[:] = 0
                self._handle_miss()
        else:
            self.miss_streak += 1
            self.status = "LOST" if self.last_vlm_result is not None and not self.last_vlm_result.present else "REACQUIRING"

        # 3. Schedule async VLM request on startup, periodic keyframes, or LOST/REACQUIRING
        need_grounding = (
            self.last_vlm_result is None
            or self.status in ("LOST", "REACQUIRING")
            or (self.frame_idx % self.keyframe_interval_frames == 0)
        )
        if need_grounding and not self.grounder.is_busy():
            if self.grounder.request_async(work_frame, description, timestamp_ms, force=(self.frame_idx == 0)):
                self.pending_vlm_frame = work_frame.copy()

        # Resize mask back to original frame dimensions if scaled
        if scale < 0.999 and np.any(clean_work_mask):
            full_mask = cv2.resize(clean_work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            prev_full = None
            geom = extract_mask_geometry(full_mask, prev_centroid_px=prev_full, dt_s=dt_s)
        elif scale < 0.999:
            full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            geom = extract_mask_geometry(full_mask)
        else:
            full_mask = clean_work_mask
            geom = extract_mask_geometry(full_mask)

        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        fps_instant = round(1.0 / elapsed_s, 2)
        now_perf_ms = time.perf_counter() * 1000.0
        vlm_age_ms = (
            round(now_perf_ms - self.last_vlm_sync_perf_ms, 2)
            if self.last_vlm_sync_perf_ms is not None
            else None
        )

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": self.status,
            "centroid_px": geom.centroid_px,
            "centroid_norm": geom.centroid_norm,
            "bbox": geom.bbox,
            "orientation_deg": geom.orientation_deg,
            "oriented_box": geom.oriented_box,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "velocity_px_s": [round(self.velocity_px_s[0] / scale, 2), round(self.velocity_px_s[1] / scale, 2)]
            if self.status == "TRACKING"
            else [0.0, 0.0],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_age_ms,
            "backend": self.grounder.backend_name,
        }
        self.frame_idx += 1
        return record, full_mask

    def _handle_miss(self) -> None:
        self.miss_streak += 1
        self.velocity_px_s = [0.5 * self.velocity_px_s[0], 0.5 * self.velocity_px_s[1]]
        if self.miss_streak <= self.lost_grace_frames:
            self.status = "REACQUIRING"
        else:
            self.status = "LOST"
            self.pred_center = None
            self.expected_area = None

    def close(self) -> None:
        self.grounder.close()


def render_overlay(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    record: dict[str, Any],
    prompt: str,
) -> np.ndarray:
    """Render semi-transparent mask, contour, centroid crosshair, principal-axis arrow, status & FPS."""
    vis = frame_bgr.copy()

    if record["area_px"] > 0 and np.any(mask):
        color_layer = np.zeros_like(vis)
        color_layer[:, :] = (60, 220, 90)
        m_bool = mask > 0
        vis[m_bool] = cv2.addWeighted(vis[m_bool], 0.58, color_layer[m_bool], 0.42, 0.0)

        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        if record.get("oriented_box"):
            pts = np.array(record["oriented_box"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(255, 200, 40), thickness=2)

        if record.get("centroid_px") is not None:
            cx, cy = int(round(record["centroid_px"][0])), int(round(record["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
            if record.get("orientation_deg") is not None:
                rad = math.radians(record["orientation_deg"])
                axis_len = 38
                ex = int(round(cx + axis_len * math.cos(rad)))
                ey = int(round(cy + axis_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 140, 255), 2, tipLength=0.25)

    status = record["status"]
    badge_color = (40, 190, 60) if status == "TRACKING" else ((0, 180, 255) if status == "REACQUIRING" else (40, 50, 230))
    cv2.rectangle(vis, (10, 10), (390, 108), (20, 20, 24), -1)
    cv2.rectangle(vis, (10, 10), (390, 108), badge_color, 2)
    cv2.putText(vis, f"STATUS: {status} | FPS: {record['fps_instant']:.1f}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, badge_color, 2)
    cv2.putText(vis, f"PROMPT: {prompt[:34]}", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
    ang_str = f"{record['orientation_deg']:.1f}deg" if record["orientation_deg"] is not None else "N/A"
    cv2.putText(vis, f"AREA: {record['area_px']}px ({record['area_pct']:.2f}%) | ANG: {ang_str}", (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 220), 1)
    backend = record.get("backend", "auto")
    cv2.putText(vis, f"GROUNDER: {backend}", (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 210, 255), 1)
    return vis
