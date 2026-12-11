"""
Automated Verification Tests & CPU Benchmark for PROJECT ATLAS Level 3.

Run tests:
    pytest candidate/vision/test_and_benchmark.py -v

Run CPU FPS benchmark + generate sample outputs in `candidate/vision/out/`:
    python candidate/vision/test_and_benchmark.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
CANDIDATE_DIR = VISION_DIR.parent
if str(CANDIDATE_DIR) not in sys.path:
    sys.path.insert(0, str(CANDIDATE_DIR))

from vision.grounder import OfflineMockGrounder  # noqa: E402
from vision.runner import run_pipeline  # noqa: E402
from vision.segmenter_tracker import (  # noqa: E402
    PromptSegmenterTracker,
    TrackingState,
    clean_binary_mask,
    extract_mask_geometry,
)


def _draw_rotated_box_bgr(
    frame: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_deg: float,
    bgr_color: tuple,
) -> None:
    rect = ((cx, cy), (w, h), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(frame, [box], bgr_color)


def _make_synthetic_scene_frame(
    idx: int,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """
    Create a deterministic 640x480 workspace scene with:
      - Textured neutral table background + blue distractor block
      - Target red cylindrical/rectangular module undergoing:
          * Frames 0..29: smooth diagonal motion + rotation (TRACKING)
          * Frames 30..33: brief occlusion behind dark divider (REACQUIRING)
          * Frames 34..47: visible motion again (TRACKING)
          * Frames 48..69: completely absent from frame (LOST)
          * Frames 70..99: re-entry on right side (REACQUIRING -> TRACKING)
    """
    frame = np.full((height, width, 3), (185, 192, 198), dtype=np.uint8)
    # Subtle background gradient / bench lines
    cv2.rectangle(frame, (0, 380), (width, height), (150, 156, 162), -1)
    # Static blue distractor on the right
    _draw_rotated_box_bgr(frame, 520, 140, 70, 50, -15.0, (200, 90, 30))

    if idx < 30:
        cx = 130.0 + idx * 6.0
        cy = 240.0 + 35.0 * math.sin(idx * 0.15)
        ang = 20.0 + idx * 0.6
        _draw_rotated_box_bgr(frame, cx, cy, 88, 52, ang, (35, 35, 215))
    elif 30 <= idx <= 33:
        # Brief 4-frame full occlusion
        cv2.rectangle(frame, (260, 160), (390, 340), (50, 52, 55), -1)
    elif 34 <= idx <= 47:
        cx = 130.0 + idx * 6.0
        cy = 240.0 + 35.0 * math.sin(idx * 0.15)
        ang = 20.0 + idx * 0.6
        _draw_rotated_box_bgr(frame, cx, cy, 88, 52, ang, (35, 35, 215))
    elif 48 <= idx <= 69:
        # Completely absent
        pass
    else:
        # Re-entry from right side moving left
        k = idx - 70
        cx = 500.0 - k * 5.0
        cy = 310.0 - 20.0 * math.sin(k * 0.15)
        ang = -25.0 + k * 0.5
        _draw_rotated_box_bgr(frame, cx, cy, 88, 52, ang, (35, 35, 215))

    return frame


def test_mask_geometry_rotated_rectangle() -> None:
    """Verify mask cleaning + exact centroid, area, AABB, and principal-axis angle."""
    h, w = 480, 640
    for target_angle in (32.0, -24.0):
        mask = np.zeros((h, w), dtype=np.uint8)
        cx_true, cy_true = 285.0, 210.0
        rect_w, rect_h = 120.0, 44.0
        _draw_rotated_box_bgr(mask, cx_true, cy_true, rect_w, rect_h, target_angle, 255)

        # Inject isolated exterior noise specks and tiny interior holes
        mask[20:22, 30:32] = 255
        mask[400:402, 550:552] = 255
        mask[209:211, 284:286] = 0

        cleaned = clean_binary_mask(mask, open_ksize=5, close_ksize=5)
        geom = extract_mask_geometry(cleaned)

        assert geom.centroid_px is not None
        assert abs(geom.centroid_px[0] - cx_true) < 1.5
        assert abs(geom.centroid_px[1] - cy_true) < 1.5
        assert abs(geom.centroid_norm[0] - cx_true / w) < 0.003
        assert abs(geom.centroid_norm[1] - cy_true / h) < 0.003

        expected_area = rect_w * rect_h
        assert abs(geom.area_px - expected_area) / expected_area < 0.03
        assert geom.bbox[2] > 75 and geom.bbox[3] > 50
        assert geom.orientation_deg is not None
        assert abs(geom.orientation_deg - target_angle) < 2.0


def test_occlusion_absence_teleport_and_reentry() -> None:
    """Verify TRACKING -> REACQUIRING -> LOST (area=0) -> REACQUIRING -> TRACKING & teleport gate."""
    grounder = OfflineMockGrounder(simulated_latency_s=0.0)
    statuses: List[str] = []
    areas: List[int] = []

    with PromptSegmenterTracker(
        grounder=grounder,
        max_reacquire_frames=6,
        reacquire_confirm_frames=2,
        reacquire_poll_interval_s=0.1,
    ) as tracker:
        # Let async worker finish initial frame grounding quickly for deterministic state test
        f0 = _make_synthetic_scene_frame(0)
        tracker.process_frame(f0, 0.0, "the red block on the left")
        time.sleep(0.05)

        for idx in range(1, 100):
            frame = _make_synthetic_scene_frame(idx)
            # Inject a 1-frame impossible far-right red flash at frame 20 (teleport spike)
            if idx == 20:
                _draw_rotated_box_bgr(frame, 580, 80, 60, 40, 0.0, (35, 35, 215))

            res = tracker.process_frame(frame, idx / 30.0, "the red block on the left")
            statuses.append(res["status"])
            areas.append(res["area_px"])

            if idx == 20:
                # Teleport spike at (580, 80) must be rejected; centroid stays near ~250
                assert res["centroid_px"] is not None
                assert res["centroid_px"][0] < 360.0

            if res["status"] in (TrackingState.REACQUIRING.value, TrackingState.LOST.value):
                assert res["area_px"] == 0
                assert res["bbox"] == [0, 0, 0, 0]
                assert res["centroid_px"] is None

    # Early tracking segment
    assert any(s == "TRACKING" and a > 1000 for s, a in zip(statuses[1:28], areas[1:28]))
    # Brief occlusion segment entered REACQUIRING
    assert "REACQUIRING" in statuses[28:35]
    # Long absence segment (48..69) reached LOST with area_px == 0
    assert "LOST" in statuses[54:69]
    assert all(a == 0 for a in areas[55:68])
    # Re-entry segment (70..99) cleanly recovered to TRACKING
    assert "TRACKING" in statuses[74:99]


def test_video_and_live_frame_dir_pipeline(tmp_path: Path) -> None:
    """Verify dual input (--video and --live frame_dir) through shared process_frame() API."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    video_path = tmp_path / "sample.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
    assert writer.isOpened()
    for idx in range(40):
        frame = _make_synthetic_scene_frame(idx)
        writer.write(frame)
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), frame)
    writer.release()

    out_vid = tmp_path / "out_video"
    sum_vid = run_pipeline(
        prompt="the red module near the left",
        video_path=str(video_path),
        out_dir=out_vid,
        force_offline=True,
    )
    assert sum_vid["frames_processed"] == 40
    tracks_file = Path(sum_vid["tracks_jsonl"])
    annot_file = Path(sum_vid["annotated_mp4"])
    assert tracks_file.is_file()
    assert annot_file.is_file() and annot_file.stat().st_size > 1000

    lines = tracks_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 40
    required_keys = {
        "frame_idx",
        "timestamp_ms",
        "status",
        "centroid_px",
        "centroid_norm",
        "bbox",
        "orientation_deg",
        "area_px",
        "area_pct",
        "fps_instant",
        "vlm_sync_age_ms",
    }
    for line in lines:
        rec = json.loads(line)
        assert required_keys.issubset(rec.keys())

    # Verify annotated.mp4 opens cleanly and has 40 frames at 640x480
    cap = cv2.VideoCapture(str(annot_file))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480
    read_count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        read_count += 1
    cap.release()
    assert read_count == 40

    # Live frame directory mode
    out_live = tmp_path / "out_live"
    sum_live = run_pipeline(
        prompt="the red module near the left",
        live_source=str(frames_dir),
        out_dir=out_live,
        force_offline=True,
    )
    assert sum_live["frames_processed"] == 40
    assert Path(sum_live["tracks_jsonl"]).is_file()


def run_cpu_benchmark_and_samples() -> Dict[str, object]:
    """
    Benchmark the full local per-frame pipeline at 640x480 with simulated 250 ms
    background grounding, and generate `candidate/vision/out/{tracks.jsonl,annotated.mp4}`.
    """
    out_dir = VISION_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_video = out_dir / "sample_demo.mp4"

    # 1. Generate deterministic 100-frame demo clip (includes occlusion + absence + re-entry)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(sample_video), fourcc, 30.0, (640, 480))
    for idx in range(100):
        writer.write(_make_synthetic_scene_frame(idx))
    writer.release()

    # Run end-to-end runner to produce candidate/vision/out/tracks.jsonl & annotated.mp4
    # Give async worker 15ms head-start via a tiny 0.0s offline mock on the demo clip
    demo_summary = run_pipeline(
        prompt="the red block near the left",
        video_path=str(sample_video),
        out_dir=out_dir,
        force_offline=True,
    )

    # 2. Pure 300-frame CPU benchmark at 640x480 with SLOW 250ms background VLM grounding
    slow_grounder = OfflineMockGrounder(simulated_latency_s=0.25)
    frames = [_make_synthetic_scene_frame(i % 25) for i in range(300)]
    latencies_ms: List[float] = []

    with PromptSegmenterTracker(
        grounder=slow_grounder,
        keyframe_interval_s=1.0,
        reacquire_poll_interval_s=0.35,
    ) as tracker:
        # Warm up initial async seed so benchmark measures sustained full-pipeline tracking
        tracker.process_frame(frames[0], 0.0, "the red block near the left")
        time.sleep(0.30)

        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            tracker.process_frame(frame, (i + 1) / 30.0, "the red block near the left")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        vlm_calls = tracker.worker.calls_completed

    arr = np.array(latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(np.max(arr))
    sustained_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    report = {
        "benchmark": {
            "resolution": "640x480",
            "frames": len(frames),
            "simulated_async_vlm_latency_ms": 250.0,
            "async_vlm_calls_completed": vlm_calls,
            "avg_latency_ms": round(avg_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "max_latency_ms": round(max_ms, 3),
            "sustained_fps": round(sustained_fps, 2),
            "meets_15fps_requirement": sustained_fps >= 15.0 and p95_ms < 66.67,
        },
        "sample_demo_run": demo_summary,
    }
    return report


def test_cpu_fps_nonblocking_benchmark() -> None:
    """Assert sustained CPU FPS >= 15 and non-blocking execution under 250ms VLM latency."""
    report = run_cpu_benchmark_and_samples()
    bench = report["benchmark"]
    assert bench["async_vlm_calls_completed"] >= 2
    assert bench["p95_latency_ms"] < 66.67
    assert bench["sustained_fps"] >= 15.0


if __name__ == "__main__":
    result = run_cpu_benchmark_and_samples()
    print(json.dumps(result, indent=2))
