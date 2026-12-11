"""
High-Sampling-Rate Local Segmentation, Mask Cleaning, Geometry Extraction & Tracking (Level 3).

Core API:
    tracker.process_frame(frame, timestamp, description) -> dict

Orientation Angle Convention:
    Principal-axis angle `orientation_deg` is computed directly from the cleaned
    binary mask's second-order central image moments (mu20, mu02, mu11):
        theta = 0.5 * atan2(2 * mu11, mu20 - mu02)
    wrapped to (-90.0, +90.0] degrees relative to the image +X axis (rightward),
    where positive angles rotate clockwise toward the image +Y axis (downward).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .grounder import (
    AsyncGrounderWorker,
    GroundingResult,
    VisionGrounder,
    _HSV_COLOR_RULES,
    create_grounder_from_env,
)


class TrackingState(str, Enum):
    TRACKING = "TRACKING"
    REACQUIRING = "REACQUIRING"
    LOST = "LOST"


@dataclass
class MaskGeometry:
    """Spatial measurements computed strictly from a cleaned binary mask."""

    area_px: int
    area_pct: float
    centroid_px: Optional[List[float]]
    centroid_norm: Optional[List[float]]
    bbox: List[int]  # [x, y, w, h]
    obb_corners: List[List[float]]
    orientation_deg: Optional[float]


def clean_binary_mask(
    mask_u8: np.ndarray,
    open_ksize: int = 5,
    close_ksize: int = 5,
) -> np.ndarray:
    """Apply morphological opening (denoise) followed by closing (fill holes)."""
    if mask_u8.dtype != np.uint8:
        mask_u8 = mask_u8.astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)
    return closed


def extract_mask_geometry(clean_mask_u8: np.ndarray) -> MaskGeometry:
    """
    Compute centroid (px & norm), tight AABB [x, y, w, h], OBB corners, area (px & %),
    and principal-axis orientation angle directly from a cleaned binary mask.
    """
    h, w = clean_mask_u8.shape[:2]
    binary = (clean_mask_u8 > 0).astype(np.uint8)

    moments = cv2.moments(binary, binaryImage=True)
    m00 = float(moments["m00"])
    if m00 <= 0.0:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=[0, 0, 0, 0],
            obb_corners=[],
            orientation_deg=None,
        )

    cx = float(moments["m10"] / m00)
    cy = float(moments["m01"] / m00)
    area_px = int(round(m00))
    area_pct = round(100.0 * m00 / float(h * w), 4)

    # Principal-axis angle from second-order central moments
    mu20 = float(moments["mu20"])
    mu02 = float(moments["mu02"])
    mu11 = float(moments["mu11"])
    denom = mu20 - mu02
    if abs(denom) < 1e-6 and abs(mu11) < 1e-6:
        angle_deg = 0.0
    else:
        angle_deg = math.degrees(0.5 * math.atan2(2.0 * mu11, denom))
        # Wrap to (-90, 90]
        if angle_deg <= -90.0:
            angle_deg += 180.0
        elif angle_deg > 90.0:
            angle_deg -= 180.0

    bx, by, bw, bh = cv2.boundingRect(binary)

    pts = cv2.findNonZero(binary)
    obb_corners: List[List[float]] = []
    if pts is not None and len(pts) >= 3:
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        obb_corners = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in box]

    return MaskGeometry(
        area_px=area_px,
        area_pct=area_pct,
        centroid_px=[round(cx, 2), round(cy, 2)],
        centroid_norm=[round(cx / float(w), 5), round(cy / float(h), 5)],
        bbox=[int(bx), int(by), int(bw), int(bh)],
        obb_corners=obb_corners,
        orientation_deg=round(angle_deg, 2),
    )


class _Kalman2D:
    """Lightweight constant-velocity 2D Kalman tracker [cx, cy, vx, vy] in pixels."""

    def __init__(self) -> None:
        self.initialized = False
        self.state = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 100.0

    def reset(self, cx: float, cy: float) -> None:
        self.state = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 400.0, 400.0])
        self.initialized = True

    def predict(self, dt: float) -> Tuple[float, float]:
        if not self.initialized:
            return 0.0, 0.0
        dt = max(1e-3, min(0.5, dt))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = np.diag([4.0, 4.0, 180.0 * dt, 180.0 * dt])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        return float(self.state[0]), float(self.state[1])

    def update(self, cx: float, cy: float) -> None:
        if not self.initialized:
            self.reset(cx, cy)
            return
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([16.0, 16.0])
        z = np.array([cx, cy], dtype=np.float64)
        y = z - H @ self.state
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P


class PromptSegmenterTracker:
    """
    High-FPS prompt-driven segmenter and tracker combining asynchronous semantic
    grounding with fast local HSV likelihood backprojection, morphology, and
    confidence-gated tracking.
    """

    H_BINS = 18
    S_BINS = 16

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        work_max_width: int = 800,
        keyframe_interval_s: float = 2.0,
        reacquire_poll_interval_s: float = 0.4,
        max_reacquire_frames: int = 8,
        reacquire_confirm_frames: int = 2,
        track_conf_thresh: float = 0.42,
        reacquire_conf_thresh: float = 0.50,
    ) -> None:
        self._grounder = grounder or create_grounder_from_env()
        self._worker = AsyncGrounderWorker(self._grounder)

        self.work_max_width = work_max_width
        self.keyframe_interval_s = keyframe_interval_s
        self.reacquire_poll_interval_s = reacquire_poll_interval_s
        self.max_reacquire_frames = max_reacquire_frames
        self.reacquire_confirm_frames = reacquire_confirm_frames
        self.track_conf_thresh = track_conf_thresh
        self.reacquire_conf_thresh = reacquire_conf_thresh

        self.status = TrackingState.LOST
        self._description: Optional[str] = None
        self._frame_idx = 0
        self._prev_ts_s: Optional[float] = None
        self._last_submit_ts_s: Optional[float] = None
        self._submitted_work_frame: Optional[np.ndarray] = None
        self._last_vlm_sync_ts_s: Optional[float] = None
        self._last_vlm_result: Optional[GroundingResult] = None

        # Appearance model (discriminative HSV likelihood LUT + normalized FG histogram)
        self._fg_hist: Optional[np.ndarray] = None
        self._likelihood_lut: Optional[np.ndarray] = None
        self._color_hint: str = ""
        self._ref_area_work: float = 0.0
        self._last_bbox_work: Optional[Tuple[int, int, int, int]] = None
        self._last_centroid_full: Optional[Tuple[float, float]] = None

        self._kalman = _Kalman2D()
        self._missing_streak = 0
        self._confirm_streak = 0
        self._pending_confirm_centroid: Optional[Tuple[float, float]] = None

    def close(self) -> None:
        self._worker.close()

    def __enter__(self) -> "PromptSegmenterTracker":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def worker(self) -> AsyncGrounderWorker:
        return self._worker

    def _to_work_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Scale frames larger than `work_max_width`; keep <= 800 px (e.g. 640x480) native."""
        h, w = frame_bgr.shape[:2]
        if w <= self.work_max_width:
            return frame_bgr, 1.0
        scale = self.work_max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (self.work_max_width, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _quantize_hs(self, hsv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h_idx = np.clip((hsv[:, :, 0].astype(np.int32) * self.H_BINS) // 180, 0, self.H_BINS - 1)
        s_idx = np.clip((hsv[:, :, 1].astype(np.int32) * self.S_BINS) // 256, 0, self.S_BINS - 1)
        return h_idx, s_idx

    def _init_model_from_grounding(
        self,
        work_bgr: np.ndarray,
        grounding: GroundingResult,
    ) -> Optional[Tuple[np.ndarray, float, float, Tuple[int, int, int, int]]]:
        """
        Build foreground-vs-background HSV histogram likelihood LUT from a VLM/mock
        seed bbox, extract the initial cleaned mask inside the seed ROI, and return
        `(clean_full_mask_work, cx, cy, bbox_work)` if valid.
        """
        if not grounding.present or grounding.bbox_norm is None:
            return None

        h, w = work_bgr.shape[:2]
        nx, ny, nw, nh = grounding.bbox_norm
        x0 = max(0, min(w - 2, int(round(nx * w))))
        y0 = max(0, min(h - 2, int(round(ny * h))))
        bw = max(8, min(w - x0, int(round(nw * w))))
        bh = max(8, min(h - y0, int(round(nh * h))))

        hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
        roi_hsv = hsv[y0 : y0 + bh, x0 : x0 + bw]

        # Build foreground seed mask inside ROI
        color_hint = grounding.color_hint.lower().strip()
        fg_seed = None
        if color_hint in _HSV_COLOR_RULES:
            cmask = np.zeros((bh, bw), dtype=np.uint8)
            for lo, hi in _HSV_COLOR_RULES[color_hint]:
                cmask |= cv2.inRange(roi_hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            if int(np.count_nonzero(cmask)) >= max(20, int(0.05 * bw * bh)):
                fg_seed = cmask

        if fg_seed is None:
            # Elliptical center region vs surrounding background ring
            fg_seed = np.zeros((bh, bw), dtype=np.uint8)
            cv2.ellipse(
                fg_seed,
                (bw // 2, bh // 2),
                (max(2, int(bw * 0.36)), max(2, int(bh * 0.36))),
                0,
                0,
                360,
                255,
                -1,
            )

        # Sample background ring outside the ROI (without overlapping the object)
        pad_x = max(16, int(0.5 * bw))
        pad_y = max(16, int(0.5 * bh))
        bx0 = max(0, x0 - pad_x)
        by0 = max(0, y0 - pad_y)
        bx1 = min(w, x0 + bw + pad_x)
        by1 = min(h, y0 + bh + pad_y)

        bg_mask = np.ones((by1 - by0, bx1 - bx0), dtype=np.uint8) * 255
        bg_mask[(y0 - by0) : (y0 + bh - by0), (x0 - bx0) : (x0 + bw - bx0)] = 0

        fg_h, fg_s = self._quantize_hs(roi_hsv)
        fg_sel = fg_seed > 0
        if color_hint not in ("black", "gray", "silver", "white"):
            fg_sel = fg_sel & (roi_hsv[:, :, 2] >= 25)
        if not np.any(fg_sel):
            fg_sel = fg_seed > 0

        fg_hist = np.zeros((self.H_BINS, self.S_BINS), dtype=np.float32)
        np.add.at(fg_hist, (fg_h[fg_sel], fg_s[fg_sel]), 1.0)
        fg_hist /= max(1.0, float(fg_hist.sum()))

        bg_roi_hsv = hsv[by0:by1, bx0:bx1]
        bg_h, bg_s = self._quantize_hs(bg_roi_hsv)
        bg_sel = bg_mask > 0
        bg_hist = np.zeros((self.H_BINS, self.S_BINS), dtype=np.float32)
        if np.any(bg_sel):
            np.add.at(bg_hist, (bg_h[bg_sel], bg_s[bg_sel]), 1.0)
            bg_hist /= max(1.0, float(bg_hist.sum()))

        eps = 1e-3
        lut = (fg_hist + eps) / (fg_hist + bg_hist + 2.0 * eps)

        # Extract cleaned initial binary mask inside the seed ROI
        prob = lut[fg_h, fg_s]
        roi_bin = ((prob > 0.56) & (roi_hsv[:, :, 2] >= 20 if color_hint != "black" else prob > 0.56)).astype(np.uint8) * 255
        roi_clean = clean_binary_mask(roi_bin, open_ksize=3, close_ksize=5)

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_clean, connectivity=8)
        if n_lbl <= 1:
            return None

        best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[best_idx, cv2.CC_STAT_AREA])
        if area < 25:
            return None

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y0 : y0 + bh, x0 : x0 + bw] = np.where(labels == best_idx, 255, 0).astype(np.uint8)

        # Refine FG histogram from actual cleaned foreground component
        comp_sel = (labels == best_idx)
        refined_hist = np.zeros((self.H_BINS, self.S_BINS), dtype=np.float32)
        np.add.at(refined_hist, (fg_h[comp_sel], fg_s[comp_sel]), 1.0)
        refined_hist /= max(1.0, float(refined_hist.sum()))

        self._fg_hist = refined_hist
        self._likelihood_lut = (refined_hist + eps) / (refined_hist + bg_hist + 2.0 * eps)
        self._color_hint = color_hint
        self._ref_area_work = float(area)

        cx = float(x0) + float(centroids[best_idx][0])
        cy = float(y0) + float(centroids[best_idx][1])
        bx = x0 + int(stats[best_idx, cv2.CC_STAT_LEFT])
        by = y0 + int(stats[best_idx, cv2.CC_STAT_TOP])
        cbw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        cbh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        return full_mask, cx, cy, (bx, by, cbw, cbh)

    def _segment_in_roi(
        self,
        work_bgr: np.ndarray,
        roi: Tuple[int, int, int, int],
        pred_xy: Optional[Tuple[float, float]],
        max_jump_px: Optional[float],
        min_app_sim: float,
    ) -> Optional[Tuple[np.ndarray, float, float, Tuple[int, int, int, int], float, np.ndarray]]:
        """
        Segment and validate the best connected component inside `roi = (rx0, ry0, rx1, ry1)`.
        Returns `(full_mask_work, cx, cy, bbox_work, confidence, comp_hist)` or None.
        """
        if self._likelihood_lut is None or self._fg_hist is None:
            return None

        h, w = work_bgr.shape[:2]
        rx0, ry0, rx1, ry1 = roi
        patch = work_bgr[ry0:ry1, rx0:rx1]
        if patch.size == 0:
            return None

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_idx, s_idx = self._quantize_hs(hsv)
        prob = self._likelihood_lut[h_idx, s_idx]

        raw_mask = (prob > 0.58)
        if self._color_hint != "black":
            raw_mask &= (hsv[:, :, 2] >= 20)
        if self._color_hint in _HSV_COLOR_RULES:
            hint_mask = np.zeros(patch.shape[:2], dtype=bool)
            for lo, hi in _HSV_COLOR_RULES[self._color_hint]:
                hint_mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)) > 0
            # Combine likelihood with loose color-hint union/confirmation
            raw_mask = raw_mask & (hint_mask | (prob > 0.72))

        clean_patch = clean_binary_mask((raw_mask.astype(np.uint8)) * 255, open_ksize=5, close_ksize=5)
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(clean_patch, connectivity=8)
        if n_lbl <= 1:
            return None

        ref_area = max(40.0, self._ref_area_work)
        min_area = max(35, int(0.18 * ref_area))
        max_area = min(int(0.65 * h * w), int(4.0 * ref_area))

        best_score = -1.0
        best_payload = None

        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue

            cx = float(rx0) + float(centroids[idx][0])
            cy = float(ry0) + float(centroids[idx][1])

            # Teleport / spatial gating
            s_spatial = 1.0
            if pred_xy is not None and max_jump_px is not None:
                dist = math.hypot(cx - pred_xy[0], cy - pred_xy[1])
                if dist > max_jump_px:
                    continue
                s_spatial = math.exp(-(dist * dist) / (2.0 * max(35.0, 0.45 * max_jump_px) ** 2))

            # Appearance similarity via histogram intersection
            comp_sel = labels == idx
            comp_hist = np.zeros((self.H_BINS, self.S_BINS), dtype=np.float32)
            np.add.at(comp_hist, (h_idx[comp_sel], s_idx[comp_sel]), 1.0)
            comp_hist /= max(1.0, float(comp_hist.sum()))
            s_app = float(np.minimum(comp_hist, self._fg_hist).sum())
            if s_app < min_app_sim:
                continue

            # Area consistency score
            area_ratio = area / ref_area
            s_area = math.exp(-abs(math.log(max(1e-3, area_ratio))))

            conf = 0.45 * s_app + 0.30 * s_area + 0.25 * s_spatial
            if conf > best_score:
                best_score = conf
                bx = rx0 + int(stats[idx, cv2.CC_STAT_LEFT])
                by = ry0 + int(stats[idx, cv2.CC_STAT_TOP])
                cbw = int(stats[idx, cv2.CC_STAT_WIDTH])
                cbh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                best_payload = (idx, cx, cy, (bx, by, cbw, cbh), conf, comp_hist)

        if best_payload is None:
            return None

        best_idx, cx, cy, bbox_work, conf, comp_hist = best_payload
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry0:ry1, rx0:rx1] = np.where(labels == best_idx, 255, 0).astype(np.uint8)
        return full_mask, cx, cy, bbox_work, conf, comp_hist

    def _compute_search_roi(self, w: int, h: int, widen: float = 1.0) -> Tuple[int, int, int, int]:
        if not self._kalman.initialized or self._last_bbox_work is None:
            return (0, 0, w, h)
        px, py = float(self._kalman.state[0]), float(self._kalman.state[1])
        _, _, bw, bh = self._last_bbox_work
        half_w = int(max(65.0, 1.6 * bw) * widen)
        half_h = int(max(65.0, 1.6 * bh) * widen)
        rx0 = max(0, int(round(px - half_w)))
        ry0 = max(0, int(round(py - half_h)))
        rx1 = min(w, int(round(px + half_w)))
        ry1 = min(h, int(round(py + half_h)))
        if rx1 - rx0 < 16 or ry1 - ry0 < 16:
            return (0, 0, w, h)
        return (rx0, ry0, rx1, ry1)

    def _empty_result(
        self,
        frame_shape: Tuple[int, int],
        timestamp_ms: float,
        description: str,
        fps_instant: float,
        vlm_sync_age_ms: Optional[float],
        confidence: float = 0.0,
    ) -> Dict[str, Any]:
        h, w = frame_shape
        return {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status.value,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "obb_corners": [],
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
            "displacement_px": 0.0,
            "velocity_px_s": [0.0, 0.0],
            "confidence": round(confidence, 3),
            "fps_instant": round(fps_instant, 2),
            "vlm_sync_age_ms": round(vlm_sync_age_ms, 2) if vlm_sync_age_ms is not None else None,
            "description": description,
            "mask": np.zeros((h, w), dtype=np.uint8),
        }

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        description: str,
    ) -> Dict[str, Any]:
        """
        Shared per-frame processing API for both complete videos and live streams.

        Args:
            frame: BGR uint8 image (`H x W x 3`).
            timestamp: Frame timestamp in seconds (monotonic).
            description: Plain-English target object description.

        Returns:
            Structured tracking & mask-geometry dict (including `mask` ndarray).
        """
        t_start = time.perf_counter()
        if frame is None or frame.ndim != 3:
            raise ValueError("frame must be a non-empty HxWx3 BGR image")

        if self._description != description:
            self._description = description
            self._last_submit_ts_s = None

        ts_s = float(timestamp)
        ts_ms = ts_s * 1000.0
        dt = (ts_s - self._prev_ts_s) if self._prev_ts_s is not None else (1.0 / 30.0)
        dt = max(1e-3, min(0.5, dt))
        self._prev_ts_s = ts_s

        full_h, full_w = frame.shape[:2]
        work_bgr, scale = self._to_work_frame(frame)
        work_h, work_w = work_bgr.shape[:2]

        # 1. Poll background async grounder (non-blocking)
        polled = self._worker.poll()
        if polled is not None:
            self._last_vlm_result = polled
            self._last_vlm_sync_ts_s = ts_s
            seed_frame = self._submitted_work_frame if self._submitted_work_frame is not None else work_bgr
            if polled.present:
                if self.status != TrackingState.TRACKING or self._likelihood_lut is None:
                    init = self._init_model_from_grounding(seed_frame, polled)
                    if init is not None:
                        _, cx, cy, bbox_w = init
                        self._kalman.reset(cx, cy)
                        self._last_bbox_work = bbox_w
                        self._missing_streak = 0
                        # Confirm re-entry immediately only on initial acquisition;
                        # after prior track loss, require consistency check on current frame.
                        if self._frame_idx <= 3 or self._last_centroid_full is None:
                            self._confirm_streak = self.reacquire_confirm_frames
                            self.status = TrackingState.TRACKING
                        else:
                            self.status = TrackingState.REACQUIRING
            elif self.status == TrackingState.REACQUIRING:
                # Grounder explicitly confirmed object is absent
                self.status = TrackingState.LOST
                self._confirm_streak = 0

        # 2. Submit async grounding request when needed (never blocks)
        need_submit = False
        if self._last_submit_ts_s is None:
            need_submit = True
        elif self.status != TrackingState.TRACKING and (ts_s - self._last_submit_ts_s) >= self.reacquire_poll_interval_s:
            need_submit = True
        elif self.status == TrackingState.TRACKING and (ts_s - self._last_submit_ts_s) >= self.keyframe_interval_s:
            need_submit = True

        if need_submit and not self._worker.is_busy:
            if self._worker.submit(work_bgr, description, ts_ms, overwrite=True):
                self._last_submit_ts_s = ts_s
                self._submitted_work_frame = work_bgr.copy()

        vlm_sync_age_ms = (
            (ts_s - self._last_vlm_sync_ts_s) * 1000.0 if self._last_vlm_sync_ts_s is not None else None
        )

        # 3. Fast local segmentation + state machine
        if self._likelihood_lut is None:
            self.status = TrackingState.LOST
            elapsed = max(1e-6, time.perf_counter() - t_start)
            res = self._empty_result((full_h, full_w), ts_ms, description, 1.0 / elapsed, vlm_sync_age_ms)
            self._frame_idx += 1
            return res

        pred_xy = self._kalman.predict(dt) if self._kalman.initialized else None

        detected = None
        if self.status == TrackingState.TRACKING and self._last_bbox_work is not None:
            roi = self._compute_search_roi(work_w, work_h, widen=1.0)
            _, _, bw, bh = self._last_bbox_work
            max_jump = max(70.0, 1.8 * max(bw, bh)) + 900.0 * dt
            detected = self._segment_in_roi(
                work_bgr,
                roi,
                pred_xy=pred_xy,
                max_jump_px=max_jump,
                min_app_sim=0.32,
            )
            if detected is not None and detected[4] < self.track_conf_thresh:
                detected = None
        else:
            # REACQUIRING or LOST: widen ROI first, then full-frame search for re-entry
            roi = self._compute_search_roi(work_w, work_h, widen=2.2)
            detected = self._segment_in_roi(
                work_bgr,
                roi,
                pred_xy=None,
                max_jump_px=None,
                min_app_sim=0.45,
            )
            if detected is None and roi != (0, 0, work_w, work_h):
                detected = self._segment_in_roi(
                    work_bgr,
                    (0, 0, work_w, work_h),
                    pred_xy=None,
                    max_jump_px=None,
                    min_app_sim=0.48,
                )
            if detected is not None and detected[4] < self.reacquire_conf_thresh:
                detected = None

        # 4. State transitions + mask emission
        if detected is not None:
            mask_work, cx, cy, bbox_work, conf, comp_hist = detected
            self._missing_streak = 0

            if self.status == TrackingState.TRACKING:
                self._kalman.update(cx, cy)
                self._last_bbox_work = bbox_work
                # Gentle EMA appearance & area update only when confidence is high
                if conf >= 0.65 and self._fg_hist is not None:
                    self._fg_hist = 0.95 * self._fg_hist + 0.05 * comp_hist
                    self._fg_hist /= max(1e-6, float(self._fg_hist.sum()))
                    self._ref_area_work = 0.95 * self._ref_area_work + 0.05 * float(np.count_nonzero(mask_work))

                full_mask = (
                    cv2.resize(mask_work, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
                    if scale != 1.0
                    else mask_work
                )
                geom = extract_mask_geometry(full_mask)
                elapsed = max(1e-6, time.perf_counter() - t_start)
                res = self._pack_result(
                    geom, ts_ms, description, 1.0 / elapsed, vlm_sync_age_ms, conf, full_mask, dt
                )
                self._prev_frame_update_done(geom, dt)
                self._frame_idx += 1
                return res

            # Currently REACQUIRING or LOST: verify temporal consistency before returning to TRACKING
            if self._pending_confirm_centroid is not None:
                jump = math.hypot(cx - self._pending_confirm_centroid[0], cy - self._pending_confirm_centroid[1])
                if jump <= max(65.0, 1.8 * max(bbox_work[2], bbox_work[3])) + 900.0 * dt:
                    self._confirm_streak += 1
                else:
                    self._confirm_streak = 1
            else:
                self._confirm_streak = 1

            self._pending_confirm_centroid = (cx, cy)
            self._kalman.reset(cx, cy)
            self._last_bbox_work = bbox_work

            if self._confirm_streak >= self.reacquire_confirm_frames:
                self.status = TrackingState.TRACKING
                self._pending_confirm_centroid = None
                full_mask = (
                    cv2.resize(mask_work, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
                    if scale != 1.0
                    else mask_work
                )
                geom = extract_mask_geometry(full_mask)
                elapsed = max(1e-6, time.perf_counter() - t_start)
                res = self._pack_result(
                    geom, ts_ms, description, 1.0 / elapsed, vlm_sync_age_ms, conf, full_mask, dt
                )
                self._prev_frame_update_done(geom, dt)
                self._frame_idx += 1
                return res

            # Still verifying re-acquisition: remain REACQUIRING without hallucinating a mask
            self.status = TrackingState.REACQUIRING
            elapsed = max(1e-6, time.perf_counter() - t_start)
            res = self._empty_result(
                (full_h, full_w), ts_ms, description, 1.0 / elapsed, vlm_sync_age_ms, confidence=conf
            )
            self._frame_idx += 1
            return res

        # No valid component detected in this frame
        self._confirm_streak = 0
        self._pending_confirm_centroid = None
        self._missing_streak += 1

        if self._missing_streak <= self.max_reacquire_frames and self._last_bbox_work is not None:
            self.status = TrackingState.REACQUIRING
        else:
            self.status = TrackingState.LOST
            self._last_centroid_full = None

        elapsed = max(1e-6, time.perf_counter() - t_start)
        res = self._empty_result((full_h, full_w), ts_ms, description, 1.0 / elapsed, vlm_sync_age_ms)
        self._frame_idx += 1
        return res

    def _prev_frame_update_done(self, geom: MaskGeometry, _dt: float) -> None:
        if geom.centroid_px is not None:
            self._last_centroid_full = (geom.centroid_px[0], geom.centroid_px[1])

    def _pack_result(
        self,
        geom: MaskGeometry,
        ts_ms: float,
        description: str,
        fps_instant: float,
        vlm_sync_age_ms: Optional[float],
        confidence: float,
        full_mask: np.ndarray,
        dt: float,
    ) -> Dict[str, Any]:
        disp = 0.0
        vel = [0.0, 0.0]
        if geom.centroid_px is not None and self._last_centroid_full is not None:
            dx = geom.centroid_px[0] - self._last_centroid_full[0]
            dy = geom.centroid_px[1] - self._last_centroid_full[1]
            disp = math.hypot(dx, dy)
            vel = [round(dx / dt, 2), round(dy / dt, 2)]

        return {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(ts_ms, 2),
            "status": self.status.value,
            "centroid_px": geom.centroid_px,
            "centroid_norm": geom.centroid_norm,
            "bbox": geom.bbox,
            "obb_corners": geom.obb_corners,
            "orientation_deg": geom.orientation_deg,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "displacement_px": round(disp, 2),
            "velocity_px_s": vel,
            "confidence": round(confidence, 3),
            "fps_instant": round(fps_instant, 2),
            "vlm_sync_age_ms": round(vlm_sync_age_ms, 2) if vlm_sync_age_ms is not None else None,
            "description": description,
            "mask": full_mask,
        }
