"""
Pluggable Asynchronous Plain-English Vision Grounding Adapter (Level 3).

Provides:
- `VisionGrounder`: Abstract adapter interface.
- `LiveVLMGrounder`: OpenAI-compatible & Gemini REST multimodal adapter configured
  strictly via `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (.env / env).
- `OfflineMockGrounder`: Lightweight development/testing adapter using prompt
  color/region heuristics or optional pasted JSON. Clearly documented as a
  limited offline approximation — NOT a substitute for full semantic VLM grounding.
- `AsyncGrounderWorker`: Non-blocking single-slot background thread worker so slow
  grounding requests never stall the high-FPS per-frame segmentation loop.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv


@dataclass
class GroundingResult:
    """Structured result returned by a VisionGrounder implementation."""

    present: bool
    bbox_norm: Optional[Tuple[float, float, float, float]]  # [x, y, w, h] in [0, 1]
    label: str
    color_hint: str
    confidence: float
    timestamp_ms: float
    source: str
    raw_message: str = ""
    version: int = 0


def _resize_for_vlm(frame_bgr: np.ndarray, max_width: int = 512) -> np.ndarray:
    """Downscale frame for compact, fast VLM API payloads without distorting aspect ratio."""
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Parse JSON object from raw model output, stripping markdown fences if present."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _clamp_bbox_norm(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    """Validate and clamp a [x, y, w, h] normalized bounding box into [0, 1]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, w, h = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    # Handle [0..1000] normalized coordinates if a VLM returns milli-units
    if max(abs(x), abs(y), abs(w), abs(h)) > 1.5:
        x, y, w, h = x / 1000.0, y / 1000.0, w / 1000.0, h / 1000.0
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w < 0.01 or h < 0.01:
        return None
    return (x, y, w, h)


class VisionGrounder(ABC):
    """Abstract base interface for plain-English object grounding."""

    @abstractmethod
    def ground(
        self,
        frame_bgr: np.ndarray,
        description: str,
        timestamp_ms: float,
    ) -> GroundingResult:
        """Locate `description` inside `frame_bgr` and return structured `GroundingResult`."""


class LiveVLMGrounder(VisionGrounder):
    """
    Multimodal VLM/LLM grounding adapter reading credentials from environment / `.env`:
      - VISION_API_URL
      - VISION_API_KEY
      - VISION_MODEL

    Supports both OpenAI-compatible `/chat/completions` and Gemini REST `:generateContent`.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 12.0,
    ) -> None:
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY") or "").strip()
        self.model = (model or os.environ.get("VISION_MODEL") or "gpt-4o-mini").strip()
        self.timeout_s = timeout_s
        if not self.api_url or not self.api_key:
            raise ValueError(
                "LiveVLMGrounder requires VISION_API_URL and VISION_API_KEY environment variables."
            )
        self._session = requests.Session()

    def _build_prompt(self, description: str) -> str:
        return (
            "Locate the object described as: "
            f'"{description}". '
            "Respond ONLY with valid JSON using this exact schema:\n"
            '{"present": true|false, "bbox_norm": [x, y, w, h], '
            '"color_hint": "dominant color name or empty", "confidence": 0.0_to_1.0}\n'
            "Where [x, y, w, h] are normalized top-left x, top-left y, width, height in [0.0, 1.0]. "
            'If the object is not visible, return {"present": false, "bbox_norm": null, "color_hint": "", "confidence": 0.0}.'
        )

    def _is_gemini_endpoint(self) -> bool:
        lower = self.api_url.lower()
        return "generativelanguage.googleapis.com" in lower or ":generatecontent" in lower

    def ground(
        self,
        frame_bgr: np.ndarray,
        description: str,
        timestamp_ms: float,
    ) -> GroundingResult:
        small = _resize_for_vlm(frame_bgr, max_width=512)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return GroundingResult(
                present=False,
                bbox_norm=None,
                label=description,
                color_hint="",
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                source="live-vlm",
                raw_message="JPEG encoding failed",
            )

        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt_text = self._build_prompt(description)

        try:
            if self._is_gemini_endpoint():
                url = self.api_url
                if "{model}" in url:
                    url = url.replace("{model}", self.model)
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.api_key,
                }
                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt_text},
                                {
                                    "inline_data": {
                                        "mime_type": "image/jpeg",
                                        "data": b64_img,
                                    }
                                },
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                }
                resp = self._session.post(url, headers=headers, json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                body = resp.json()
                text = body["candidates"][0]["content"]["parts"][0]["text"]
            else:
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                }
                payload = {
                    "model": self.model,
                    "temperature": 0.0,
                    "max_tokens": 200,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                                },
                            ],
                        }
                    ],
                }
                resp = self._session.post(self.api_url, headers=headers, json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                body = resp.json()
                text = body["choices"][0]["message"]["content"]

            parsed = _extract_json_block(text)
            present = bool(parsed.get("present", False))
            bbox_norm = _clamp_bbox_norm(parsed.get("bbox_norm")) if present else None
            if bbox_norm is None:
                present = False
            conf = float(parsed.get("confidence", 0.85 if present else 0.0))
            conf = max(0.0, min(1.0, conf))
            color_hint = str(parsed.get("color_hint", "")).strip().lower()
            return GroundingResult(
                present=present,
                bbox_norm=bbox_norm,
                label=description,
                color_hint=color_hint,
                confidence=conf,
                timestamp_ms=timestamp_ms,
                source="live-vlm",
                raw_message="OK",
            )
        except Exception as exc:
            return GroundingResult(
                present=False,
                bbox_norm=None,
                label=description,
                color_hint="",
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                source="live-vlm",
                raw_message=f"VLM request error: {exc}",
            )


# Offline prompt color ranges in OpenCV HSV (H: 0..179, S: 0..255, V: 0..255)
_HSV_COLOR_RULES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    "orange": [((11, 100, 70), (22, 255, 255))],
    "yellow": [((22, 90, 80), (36, 255, 255))],
    "green": [((37, 70, 55), (85, 255, 255))],
    "cyan": [((86, 70, 60), (102, 255, 255))],
    "blue": [((100, 80, 55), (132, 255, 255))],
    "purple": [((133, 60, 55), (164, 255, 255))],
    "magenta": [((140, 70, 60), (168, 255, 255))],
    "silver": [((0, 0, 120), (179, 45, 225))],
    "gray": [((0, 0, 70), (179, 45, 190))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 50))],
}


class OfflineMockGrounder(VisionGrounder):
    """
    Development/Testing Offline Grounder.

    IMPORTANT LIMITATION:
    This offline adapter is a deterministic color + spatial-cue heuristic (or
    pasted JSON reader) designed ONLY for local testing, CI, and CPU benchmarking
    when no VLM API key is available. It does NOT provide general open-vocabulary
    semantic understanding of arbitrary complex English descriptions; use
    `LiveVLMGrounder` for true VLM grounding.
    """

    def __init__(
        self,
        simulated_latency_s: float = 0.0,
        mock_json_path: Optional[str] = None,
    ) -> None:
        self.simulated_latency_s = max(0.0, float(simulated_latency_s))
        self.mock_json_path = mock_json_path or os.environ.get("VISION_MOCK_JSON", "").strip()

    def _parse_color_hint(self, description: str) -> str:
        tokens = re.findall(r"[a-z]+", description.lower())
        for tok in tokens:
            if tok in _HSV_COLOR_RULES:
                return tok
        return ""

    def _spatial_bias(self, description: str, cx_norm: float, cy_norm: float) -> float:
        text = description.lower()
        score = 1.0
        if "left" in text:
            score *= max(0.25, 1.35 - cx_norm)
        if "right" in text:
            score *= max(0.25, 0.35 + cx_norm)
        if "top" in text or "upper" in text:
            score *= max(0.25, 1.35 - cy_norm)
        if "bottom" in text or "lower" in text:
            score *= max(0.25, 0.35 + cy_norm)
        if "center" in text or "middle" in text:
            dist = abs(cx_norm - 0.5) + abs(cy_norm - 0.5)
            score *= max(0.3, 1.2 - dist)
        return score

    def ground(
        self,
        frame_bgr: np.ndarray,
        description: str,
        timestamp_ms: float,
    ) -> GroundingResult:
        if self.simulated_latency_s > 0.0:
            time.sleep(self.simulated_latency_s)

        # Optional pasted VLM JSON mode
        if self.mock_json_path:
            p = Path(self.mock_json_path)
            if p.is_file():
                try:
                    parsed = json.loads(p.read_text(encoding="utf-8"))
                    present = bool(parsed.get("present", False))
                    bbox_norm = _clamp_bbox_norm(parsed.get("bbox_norm")) if present else None
                    return GroundingResult(
                        present=present and bbox_norm is not None,
                        bbox_norm=bbox_norm,
                        label=description,
                        color_hint=str(parsed.get("color_hint", "")).lower(),
                        confidence=float(parsed.get("confidence", 0.9 if bbox_norm else 0.0)),
                        timestamp_ms=timestamp_ms,
                        source="grounding-file",
                        raw_message=f"Loaded from {p.name}",
                    )
                except Exception as exc:
                    return GroundingResult(
                        present=False,
                        bbox_norm=None,
                        label=description,
                        color_hint="",
                        confidence=0.0,
                        timestamp_ms=timestamp_ms,
                        source="grounding-file",
                        raw_message=f"Failed reading mock JSON: {exc}",
                    )

        small = _resize_for_vlm(frame_bgr, max_width=320)
        h, w = small.shape[:2]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        color_hint = self._parse_color_hint(description)

        if color_hint in _HSV_COLOR_RULES:
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in _HSV_COLOR_RULES[color_hint]:
                mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        else:
            # Generic saliency fallback: high saturation OR strong deviation from median background
            sat = hsv[:, :, 1]
            mask = cv2.inRange(sat, 85, 255)
            if int(np.count_nonzero(mask)) < int(0.004 * h * w):
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                med = float(np.median(gray))
                diff = np.abs(gray.astype(np.float32) - med)
                mask = (diff > 32.0).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(35, int(0.002 * h * w))
        max_area = int(0.65 * h * w)

        best_score = -1.0
        best_bbox: Optional[Tuple[float, float, float, float]] = None
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            cx_n = float(centroids[idx][0]) / float(w)
            cy_n = float(centroids[idx][1]) / float(h)
            score = float(area) * self._spatial_bias(description, cx_n, cy_n)
            if score > best_score:
                best_score = score
                best_bbox = (bx / float(w), by / float(h), bw / float(w), bh / float(h))

        if best_bbox is None:
            return GroundingResult(
                present=False,
                bbox_norm=None,
                label=description,
                color_hint=color_hint,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                source="offline-mock",
                raw_message="No matching offline heuristic region found",
            )

        return GroundingResult(
            present=True,
            bbox_norm=best_bbox,
            label=description,
            color_hint=color_hint,
            confidence=0.82,
            timestamp_ms=timestamp_ms,
            source="offline-mock",
            raw_message="Offline heuristic grounding (color/spatial approximation)",
        )


class AsyncGrounderWorker:
    """
    Non-blocking single-slot background grounding worker.

    `submit()` returns immediately without waiting on HTTP or simulated latency.
    `poll()` returns the newest completed `GroundingResult` if unconsumed.
    """

    def __init__(self, grounder: VisionGrounder) -> None:
        self._grounder = grounder
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = False
        self._busy = False
        self._pending: Optional[Tuple[np.ndarray, str, float]] = None
        self._latest_result: Optional[GroundingResult] = None
        self._consumed_version = 0
        self._result_version = 0
        self._calls_completed = 0
        self._thread = threading.Thread(target=self._run_loop, name="AsyncVisionGrounder", daemon=True)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def calls_completed(self) -> int:
        with self._lock:
            return self._calls_completed

    def submit(
        self,
        frame_bgr: np.ndarray,
        description: str,
        timestamp_ms: float,
        overwrite: bool = True,
    ) -> bool:
        """Queue a grounding request without blocking. Returns True if queued."""
        # Downscale synchronously (~0.2 ms) so background thread never races on caller buffer
        small = _resize_for_vlm(frame_bgr, max_width=512).copy()
        with self._lock:
            if self._stop:
                return False
            if self._pending is not None and not overwrite:
                return False
            self._pending = (small, description, timestamp_ms)
            self._wakeup.set()
            return True

    def poll(self) -> Optional[GroundingResult]:
        """Return newest unconsumed GroundingResult without blocking, or None."""
        with self._lock:
            if self._result_version > self._consumed_version and self._latest_result is not None:
                self._consumed_version = self._result_version
                return self._latest_result
            return None

    def _run_loop(self) -> None:
        while True:
            self._wakeup.wait(timeout=0.1)
            with self._lock:
                if self._stop:
                    return
                req = self._pending
                self._pending = None
                if req is None:
                    self._wakeup.clear()
                    continue
                self._busy = True

            frame_copy, desc, ts_ms = req
            result = self._grounder.ground(frame_copy, desc, ts_ms)

            with self._lock:
                self._busy = False
                self._calls_completed += 1
                self._result_version += 1
                result.version = self._result_version
                self._latest_result = result

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._wakeup.set()
        self._thread.join(timeout=1.5)


def create_grounder_from_env(
    force_offline: bool = False,
    simulated_latency_s: float = 0.0,
    mock_json_path: Optional[str] = None,
) -> VisionGrounder:
    """
    Construct `LiveVLMGrounder` if `VISION_API_URL` and `VISION_API_KEY` are set
    (via environment or `.env`), otherwise fall back to `OfflineMockGrounder`.
    """
    vision_dir = Path(__file__).resolve().parent
    repo_root = vision_dir.parents[1]
    for env_candidate in (vision_dir / ".env", repo_root / ".env"):
        if env_candidate.is_file():
            load_dotenv(dotenv_path=env_candidate, override=False)

    api_url = os.environ.get("VISION_API_URL", "").strip()
    api_key = os.environ.get("VISION_API_KEY", "").strip()
    model = os.environ.get("VISION_MODEL", "").strip()

    if not force_offline and api_url and api_key:
        return LiveVLMGrounder(api_url=api_url, api_key=api_key, model=model or "gpt-4o-mini")

    return OfflineMockGrounder(
        simulated_latency_s=simulated_latency_s,
        mock_json_path=mock_json_path,
    )
