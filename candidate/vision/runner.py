"""
PROJECT ATLAS Level 3 — Unified CLI & Stream Runner

Supports both:
  --video <path.mp4>
  --live <camera_index | frame_directory | stream_url>

Both modes route every frame through the single shared API:
  tracker.process_frame(frame, timestamp, description) -> result

Outputs:
  - <out_dir>/tracks.jsonl
  - <out_dir>/annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

# Support direct execution (`python candidate/vision/runner.py`) and package import
VISION_DIR = Path(__file__).resolve().parent
CANDIDATE_DIR = VISION_DIR.parent
if str(CANDIDATE_DIR) not in sys.path:
    sys.path.insert(0, str(CANDIDATE_DIR))

from vision.grounder import VisionGrounder, create_grounder_from_env  # noqa: E402
from vision.segmenter_tracker import PromptSegmenterTracker  # noqa: E402


_STATUS_COLORS = {
    "TRACKING": (40, 220, 90),     # Green
    "REACQUIRING": (0, 190, 255),  # Amber
    "LOST": (50, 60, 240),         # Red
}


def draw_overlay(frame_bgr: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    """Render semi-transparent mask, contour, centroid, orientation arrow, status, and FPS."""
    vis = frame_bgr.copy()
    status = result["status"]
    color = _STATUS_COLORS.get(status, (200, 200, 200))
    mask = result.get("mask")

    if mask is not None and int(result.get("area_px", 0)) > 0:
        fg = mask > 0
        overlay = vis.copy()
        overlay[fg] = (0, 220, 110)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        bx, by, bw, bh = result["bbox"]
        if bw > 0 and bh > 0:
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 220, 50), 1)

        obb = result.get("obb_corners") or []
        if len(obb) == 4:
            pts = np.array(obb, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(255, 160, 0), thickness=1)

        c_px = result.get("centroid_px")
        if c_px is not None:
            cx, cy = int(round(c_px[0])), int(round(c_px[1]))
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

            angle_deg = result.get("orientation_deg")
            if angle_deg is not None:
                rad = math.radians(float(angle_deg))
                arrow_len = max(28, int(0.45 * max(bw, bh)))
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    # Top HUD bar
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 54), (20, 20, 24), -1)
    badge = f"STATUS: {status}"
    cv2.putText(vis, badge, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    fps_txt = f"FPS: {result['fps_instant']:.1f} | Area: {result['area_pct']:.2f}% | Angle: {result['orientation_deg']}"
    cv2.putText(vis, fps_txt, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    prompt_txt = f"Prompt: {result['description'][:48]}"
    cv2.putText(vis, prompt_txt, (max(220, w - 340), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 230, 255), 1, cv2.LINE_AA)
    return vis


def _iter_video_frames(video_path: str, max_frames: Optional[int]) -> Tuple[Iterable[Tuple[np.ndarray, float]], float, Tuple[int, int]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def _gen() -> Iterable[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, idx / fps
                idx += 1
        finally:
            cap.release()

    return _gen(), fps, (w, h)


def _iter_live_frames(
    live_source: str,
    live_fps: float,
    max_frames: Optional[int],
) -> Tuple[Iterable[Tuple[np.ndarray, float]], float, Tuple[int, int]]:
    dir_path = Path(live_source)
    if dir_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        files = sorted([p for p in dir_path.iterdir() if p.suffix.lower() in exts])
        if not files:
            raise FileNotFoundError(f"No image frames found in directory: {dir_path}")
        first = cv2.imread(str(files[0]))
        if first is None:
            raise RuntimeError(f"Failed to read first frame: {files[0]}")
        h, w = first.shape[:2]

        def _dir_gen() -> Iterable[Tuple[np.ndarray, float]]:
            for idx, fpath in enumerate(files):
                if max_frames is not None and idx >= max_frames:
                    break
                img = cv2.imread(str(fpath))
                if img is not None:
                    yield img, idx / live_fps

        return _dir_gen(), live_fps, (w, h)

    # Camera index or stream URL
    cap_arg: Any = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(cap_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live stream/camera: {live_source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or live_fps)
    if fps <= 1.0 or fps > 240.0:
        fps = live_fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def _cam_gen() -> Iterable[Tuple[np.ndarray, float]]:
        idx = 0
        t0 = time.perf_counter()
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, time.perf_counter() - t0
                idx += 1
        finally:
            cap.release()

    return _cam_gen(), fps, (w, h)


def _to_jsonl_record(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if k != "mask"}


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: Optional[Path] = None,
    grounder: Optional[VisionGrounder] = None,
    force_offline: bool = False,
    mock_json_path: Optional[str] = None,
    preview: bool = False,
    max_frames: Optional[int] = None,
    live_fps: float = 30.0,
) -> Dict[str, Any]:
    """Run the Level 3 segmentation & tracking pipeline and write `tracks.jsonl` + `annotated.mp4`."""
    if bool(video_path) == bool(live_source):
        raise ValueError("Provide exactly one of `video_path` or `live_source`.")

    out_path = Path(out_dir or (VISION_DIR / "out"))
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_file = out_path / "tracks.jsonl"
    video_file = out_path / "annotated.mp4"

    if video_path:
        frame_iter, fps, (w, h) = _iter_video_frames(video_path, max_frames)
    else:
        frame_iter, fps, (w, h) = _iter_live_frames(live_source or "0", live_fps, max_frames)

    active_grounder = grounder or create_grounder_from_env(
        force_offline=force_offline,
        mock_json_path=mock_json_path,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_file), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {video_file}")

    frame_count = 0
    latencies_ms = []
    status_counts: Dict[str, int] = {}

    with PromptSegmenterTracker(grounder=active_grounder) as tracker, tracks_file.open("w", encoding="utf-8") as fp:
        try:
            for frame, ts in frame_iter:
                t0 = time.perf_counter()
                result = tracker.process_frame(frame, ts, prompt)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                record = _to_jsonl_record(result)
                fp.write(json.dumps(record) + "\n")
                status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1

                annotated = draw_overlay(frame, result)
                if annotated.shape[1] != w or annotated.shape[0] != h:
                    annotated = cv2.resize(annotated, (w, h))
                writer.write(annotated)
                frame_count += 1

                if preview:
                    cv2.imshow("PROJECT ATLAS Level 3", annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
        finally:
            writer.release()
            if preview:
                cv2.destroyAllWindows()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    sustained_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    return {
        "frames_processed": frame_count,
        "resolution": f"{w}x{h}",
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(sustained_fps, 2),
        "status_counts": status_counts,
        "tracks_jsonl": str(tracks_file),
        "annotated_mp4": str(video_file),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 Vision Runner")
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--live", type=str, help="Live camera index (e.g. 0), frame directory, or stream URL")
    parser.add_argument("--out-dir", type=str, default=str(VISION_DIR / "out"), help="Output directory")
    parser.add_argument("--offline", action="store_true", help="Force OfflineMockGrounder even if .env is set")
    parser.add_argument("--mock-json", type=str, default=None, help="Optional pasted VLM JSON file")
    parser.add_argument("--preview", action="store_true", help="Show live preview window")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional maximum frames to process")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video_path=args.video,
        live_source=args.live,
        out_dir=Path(args.out_dir),
        force_offline=args.offline,
        mock_json_path=args.mock_json,
        preview=args.preview,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
