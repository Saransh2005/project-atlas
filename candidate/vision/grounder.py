"""
Async Pluggable Plain-English Vision Grounder for Level 3.

Supports:
  1. Live OpenAI-compatible Chat Completions Vision API (VISION_API_URL / VISION_API_KEY / VISION_MODEL)
  2. Live Google Gemini REST generateContent API
  3. Offline/Mock grounding mode (zero API key required for development & CPU FPS benchmarking)

All network calls run in a background worker thread so the main frame loop is never blocked.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


GROUNDING_SYSTEM_PROMPT = (
    "You are a precision visual object localization module. Given an image and a plain-English "
    "object description, locate the single best matching object. Respond ONLY with valid JSON "
    "matching this exact schema:\n"
    '{"present": true|false, "bbox_xyxy_norm": [x_min, y_min, x_max, y_max], '
    '"color_hint": "<dominant color or neutral>", "confidence": 0.0-1.0, "label": "<short noun>"}\n'
    "All coordinates in bbox_xyxy_norm MUST be normalized floats in [0.0, 1.0] where "
    "(0,0) is top-left and (1,1) is bottom-right. "
    "If the described object is NOT visible in the image, set present=false, confidence=0.0, "
    "bbox_xyxy_norm=[0,0,0,0]."
)


def load_dotenv_file(env_path: Optional[Path] = None) -> dict[str, str]:
    """Minimal zero-dependency .env loader (does not overwrite existing OS env vars)."""
    loaded: dict[str, str] = {}
    candidates = [
        env_path,
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for p in candidates:
        if p and p.exists() and p.is_file():
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
                    loaded[k] = v
            break
    return loaded


@dataclass
class GroundingResult:
    present: bool
    bbox_norm: list[float]  # [x, y, w, h] in [0, 1]
    center_norm: list[float]  # [cx, cy] in [0, 1]
    confidence: float
    color_hint: str = ""
    label: str = ""
    source: str = "unknown"
    received_at_ms: float = field(default_factory=lambda: time.perf_counter() * 1000.0)
    frame_timestamp_ms: float = 0.0
    latency_ms: float = 0.0
    raw_error: Optional[str] = None


def _extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def _encode_frame_jpeg_b64(frame_bgr: np.ndarray, max_dim: int = 384, quality: int = 65) -> str:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    img = frame_bgr if scale >= 0.99 else cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _to_unit_scale(vals: list[float]) -> list[float]:
    if vals and max(vals) > 1.5:
        vals = [v / 1000.0 for v in vals]
    return [float(max(0.0, min(1.0, v))) for v in vals]


def _parse_vlm_payload(data: dict[str, Any], source: str, frame_ts_ms: float, latency_ms: float) -> GroundingResult:
    present = bool(data.get("present", True if ("box_2d" in data or "bbox_xyxy_norm" in data) else False))
    bbox = [0.0, 0.0, 0.0, 0.0]

    if isinstance(data.get("bbox_xyxy_norm"), (list, tuple)) and len(data["bbox_xyxy_norm"]) >= 4:
        x1, y1, x2, y2 = _to_unit_scale([float(v) for v in data["bbox_xyxy_norm"][:4]])
        bbox = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
    elif isinstance(data.get("box_2d"), (list, tuple)) and len(data["box_2d"]) >= 4:
        # Gemini native box_2d is [y_min, x_min, y_max, x_max]
        y1, x1, y2, x2 = _to_unit_scale([float(v) for v in data["box_2d"][:4]])
        bbox = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
    elif isinstance(data.get("bbox_norm"), (list, tuple)) and len(data["bbox_norm"]) >= 4:
        raw_b = _to_unit_scale([float(v) for v in data["bbox_norm"][:4]])
        # If formatted as xyxy (> x2 > x1 and y2 > y1 when caller said xyxy), detect explicitly via key or assume xywh
        bbox = raw_b

    if bbox[2] <= 0.005 or bbox[3] <= 0.005:
        present = False
    center = data.get("center_norm")
    if not center or len(center) < 2:
        center = [bbox[0] + 0.5 * bbox[2], bbox[1] + 0.5 * bbox[3]]
    else:
        center = _to_unit_scale([float(center[0]), float(center[1])])
    return GroundingResult(
        present=present,
        bbox_norm=bbox,
        center_norm=center,
        confidence=float(data.get("confidence", 0.85 if present else 0.0)),
        color_hint=str(data.get("color_hint", "")),
        label=str(data.get("label", "")),
        source=source,
        frame_timestamp_ms=frame_ts_ms,
        latency_ms=latency_ms,
    )


class LiveApiGrounder:
    """Calls an OpenAI-compatible or Gemini REST VLM endpoint using stdlib urllib."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        api_format: str = "auto",
        timeout_s: float = 12.0,
    ) -> None:
        self.api_url = api_url.strip()
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_s = timeout_s
        if api_format in ("openai", "gemini"):
            self.api_format = api_format
        elif "generativelanguage.googleapis.com" in self.api_url or "gemini" in self.model.lower():
            self.api_format = "gemini"
        else:
            self.api_format = "openai"

    def ground_sync(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float) -> GroundingResult:
        t0 = time.perf_counter()
        b64 = _encode_frame_jpeg_b64(frame_bgr)
        user_prompt = f'Locate this object: "{description}". Return JSON only.'

        if self.api_format == "gemini":
            url = self.api_url
            if ":generateContent" not in url:
                url = f"{url.rstrip('/')}/models/{self.model}:generateContent"
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            gen_cfg: dict[str, Any] = {
                "temperature": 0.0,
                "maxOutputTokens": 160,
                "responseMimeType": "application/json",
            }
            if "2.5" in self.model and not getattr(self, "_disable_thinking_cfg", False):
                # Disable slow default thinking tokens on Gemini 2.5 for sub-second grounding
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_prompt}"},
                            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": gen_cfg,
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            body = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 180,
                "messages": [
                    {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if self.api_format == "gemini" and exc.code == 400 and "thinkingConfig" in body.get("generationConfig", {}):
                self._disable_thinking_cfg = True
                del body["generationConfig"]["thinkingConfig"]
                retry_req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(retry_req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
            else:
                raise

        if self.api_format == "gemini":
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw["choices"][0]["message"]["content"]

        parsed = _extract_json_block(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _parse_vlm_payload(parsed, f"live-{self.api_format}", frame_ts_ms, latency_ms)


class MockVisionGrounder:
    """
    Offline / deterministic test grounder (zero API key needed).

    Supports:
      - Explicit JSON grounding overrides (e.g., pasted from a web VLM chat or test script)
      - Lightweight HSV/spatial cue grounding from plain-English prompt words
        ("red", "blue", "green", "yellow", "orange", "cyan", "silver", "white", "left", "right")
        plus simulated async latency if requested for testing non-blocking behavior.
    """

    COLOR_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
        "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (180, 255, 255))],
        "orange": [((10, 100, 70), (22, 255, 255))],
        "yellow": [((22, 90, 70), (35, 255, 255))],
        "green": [((36, 70, 50), (85, 255, 255))],
        "cyan": [((85, 70, 60), (105, 255, 255))],
        "blue": [((100, 80, 50), (132, 255, 255))],
        "purple": [((132, 60, 50), (165, 255, 255))],
        "silver": [((0, 0, 145), (180, 45, 235))],
        "white": [((0, 0, 200), (180, 35, 255))],
    }

    def __init__(self, json_override: Optional[dict[str, Any]] = None, simulated_delay_ms: float = 0.0) -> None:
        self.json_override = json_override
        self.simulated_delay_ms = simulated_delay_ms

    def ground_sync(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float) -> GroundingResult:
        t0 = time.perf_counter()
        if self.simulated_delay_ms > 0:
            time.sleep(self.simulated_delay_ms / 1000.0)

        if self.json_override is not None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return _parse_vlm_payload(self.json_override, "mock-json-override", frame_ts_ms, latency_ms)

        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        desc_l = description.lower()

        matched_color = ""
        mask = None
        for cname, ranges in self.COLOR_HSV_RANGES.items():
            if re.search(rf"\b{cname}\b", desc_l):
                matched_color = cname
                m = np.zeros((h, w), dtype=np.uint8)
                for lo, hi in ranges:
                    m |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
                mask = m
                break

        if mask is None:
            # Fallback to high-salience object contrast against border median
            lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
            border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
            bg_med = np.median(border, axis=0)
            dist = np.linalg.norm(lab - bg_med, axis=2)
            mask = (dist > max(22.0, np.percentile(dist, 85))).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        best_idx = -1
        best_score = -1.0
        min_area = max(60, int(0.0012 * h * w))

        prefer_left = "left" in desc_l
        prefer_right = "right" in desc_l
        prefer_top = "top" in desc_l or "upper" in desc_l
        prefer_bottom = "bottom" in desc_l or "lower" in desc_l

        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = centroids[idx]
            score = float(area)
            if prefer_left:
                score *= max(0.15, 1.3 - cx / w)
            elif prefer_right:
                score *= max(0.15, 0.3 + cx / w)
            if prefer_top:
                score *= max(0.15, 1.3 - cy / h)
            elif prefer_bottom:
                score *= max(0.15, 0.3 + cy / h)
            if score > best_score:
                best_score = score
                best_idx = idx

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if best_idx < 0:
            return GroundingResult(
                present=False,
                bbox_norm=[0.0, 0.0, 0.0, 0.0],
                center_norm=[0.0, 0.0],
                confidence=0.0,
                color_hint=matched_color,
                label=description[:32],
                source="mock-cue",
                frame_timestamp_ms=frame_ts_ms,
                latency_ms=latency_ms,
            )

        bx, by, bw, bh, _ = stats[best_idx]
        cx, cy = centroids[best_idx]
        return GroundingResult(
            present=True,
            bbox_norm=[bx / w, by / h, bw / w, bh / h],
            center_norm=[cx / w, cy / h],
            confidence=0.92,
            color_hint=matched_color,
            label=description[:32],
            source="mock-cue",
            frame_timestamp_ms=frame_ts_ms,
            latency_ms=latency_ms,
        )


class AsyncVisionGrounder:
    """
    Non-blocking coordinator around LiveApiGrounder or MockVisionGrounder.

    Never stalls the fast video loop: submits at most one in-flight background
    request at a time and exposes completed GroundingResult via `poll_result()`.
    """

    def __init__(
        self,
        mode: str = "auto",
        json_override: Optional[dict[str, Any]] = None,
        simulated_delay_ms: float = 0.0,
        min_request_interval_ms: Optional[float] = None,
    ) -> None:
        load_dotenv_file()
        api_key = (
            os.environ.get("VISION_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        api_fmt = os.environ.get("VISION_API_FORMAT", "auto").strip().lower()
        is_gemini_hint = (
            api_fmt == "gemini"
            or bool(os.environ.get("GEMINI_API_KEY", "").strip())
            or api_key.startswith("AIza")
            or "gemini" in os.environ.get("VISION_MODEL", "").lower()
            or "generativelanguage.googleapis.com" in os.environ.get("VISION_API_URL", "").lower()
        )
        default_url = (
            "https://generativelanguage.googleapis.com/v1beta"
            if is_gemini_hint
            else "https://api.openai.com/v1/chat/completions"
        )
        default_model = "gemini-2.5-flash" if is_gemini_hint else "gpt-4o-mini"

        api_url = (os.environ.get("VISION_API_URL", "").strip() or default_url)
        model = (os.environ.get("VISION_MODEL", "").strip() or default_model)

        use_live = False
        if mode == "live":
            if not api_key:
                raise RuntimeError("VISION_API_KEY (or GEMINI_API_KEY) is required in live mode.")
            use_live = True
        elif mode == "auto" and api_key:
            use_live = True

        self.backend_name = f"live:{model}" if use_live else "mock-offline"
        self._backend: Any = (
            LiveApiGrounder(api_url=api_url, api_key=api_key, model=model, api_format=api_fmt)
            if use_live
            else MockVisionGrounder(json_override=json_override, simulated_delay_ms=simulated_delay_ms)
        )
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-grounder")
        self._lock = threading.Lock()
        self._future: Optional[concurrent.futures.Future] = None
        self._last_submit_ms: float = -1e9
        self._min_interval_ms = (
            float(min_request_interval_ms)
            if min_request_interval_ms is not None
            else (1200.0 if use_live else 0.0)
        )
        self._latest_error: Optional[str] = None
        self._last_printed_error: Optional[str] = None

    def is_busy(self) -> bool:
        with self._lock:
            return self._future is not None and not self._future.done()

    def request_async(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float, force: bool = False) -> bool:
        now_ms = time.perf_counter() * 1000.0
        with self._lock:
            if self._future is not None and not self._future.done():
                return False
            if not force and (now_ms - self._last_submit_ms) < self._min_interval_ms:
                return False
            self._last_submit_ms = now_ms
            frame_copy = frame_bgr.copy()
            self._future = self._executor.submit(self._run_job, frame_copy, description, frame_ts_ms)
            return True

    def _run_job(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float) -> GroundingResult:
        try:
            return self._backend.ground_sync(frame_bgr, description, frame_ts_ms)
        except Exception as exc:
            err_msg = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = exc.read().decode("utf-8", errors="ignore")[:300]
                    err_msg = f"HTTP {exc.code}: {detail}"
                except Exception:
                    pass
            return GroundingResult(
                present=False,
                bbox_norm=[0.0, 0.0, 0.0, 0.0],
                center_norm=[0.0, 0.0],
                confidence=0.0,
                source=self.backend_name,
                frame_timestamp_ms=frame_ts_ms,
                raw_error=err_msg,
            )

    def poll_result(self) -> Optional[GroundingResult]:
        with self._lock:
            if self._future is None or not self._future.done():
                return None
            fut = self._future
            self._future = None
        res = fut.result()
        if res.raw_error:
            self._latest_error = res.raw_error
            if res.raw_error != self._last_printed_error:
                self._last_printed_error = res.raw_error
                print(f"[VLM Grounder Error] {res.raw_error}", file=sys.stderr)
        return res

    def ground_blocking_once(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float) -> GroundingResult:
        """Optional helper for deterministic single-frame unit tests."""
        return self._backend.ground_sync(frame_bgr, description, frame_ts_ms)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
