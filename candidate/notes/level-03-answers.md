# Level 3 Engineering Questionnaire Answers

## 1. Hybrid Architecture & Sampling Rate

Slow plain-English grounding (`VisionGrounder`) runs inside a non-blocking single-slot daemon worker (`AsyncGrounderWorker` in `candidate/vision/grounder.py`), while the per-frame `process_frame(frame, timestamp, description)` loop in `candidate/vision/segmenter_tracker.py` polls for completed seeds (`poll()`) and segments locally via a vectorized foreground-vs-background HSV likelihood lookup table without ever waiting on HTTP I/O. At `640x480` on CPU with a simulated `250 ms` background VLM latency, the 300-frame benchmark sustained **`229.04 FPS`** (`4.366 ms` mean latency, `6.165 ms` p95 latency), and the full 100-frame end-to-end video + overlay + JSONL pipeline sustained **`116.34 FPS`** (`8.596 ms` mean, `18.419 ms` p95).

## 2. Mask Image Processing

Every frame's binary mask is cleaned using morphological opening (`5x5` ellipse) to remove isolated noise specks and morphological closing (`5x5` ellipse) to fill interior holes, followed by 8-connected-component selection (`cv2.connectedComponentsWithStats`) gated on appearance histogram intersection, area bounds, and Kalman teleport distance. From the final cleaned binary mask, `extract_mask_geometry()` computes `area_px`, `area_pct`, pixel and normalized centroids via `cv2.moments` (`m10/m00`, `m01/m00`), tight AABB (`cv2.boundingRect`), OBB (`cv2.minAreaRect`), and principal-axis angle $\theta = \frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20} - \mu_{02})$ wrapped to `(-90°, +90°]`. Accuracy is verified by `test_mask_geometry_rotated_rectangle` on noisy rotated rectangles at `+32°` and `-24°` (asserting `< 1.5 px` centroid error, `< 3%` area error, and `< 2°` angle error).

## 3. Failure & Re-Acquisition Handling

The tracker uses an explicit three-state machine (`TRACKING`, `REACQUIRING`, `LOST`) backed by a 2D constant-velocity Kalman filter and multi-factor confidence scoring (`0.45` appearance similarity + `0.30` area consistency + `0.25` spatial proximity). Single-frame noise spikes and impossible teleports fail the spatial/appearance gates, brief misses transition to `REACQUIRING` (widening the search ROI and triggering async grounding), and sustained absence or explicit `present=false` grounding transitions to `LOST`—always emitting `area_px = 0` and an empty mask during `REACQUIRING`/`LOST` so no mask is ever hallucinated. When the object returns, `reacquire_confirm_frames = 2` consecutive spatially coherent detections verify re-acquisition before returning to `TRACKING`.

## 4. Live API Readiness

To test live immediately with zero code edits, the evaluator creates `candidate/vision/.env` (from `candidate/vision/.env.example`) with `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (OpenAI-compatible or Gemini REST) and runs `python candidate/vision/runner.py --prompt "<description>" --video <file>` or `--live <camera|frame_dir|stream>`. Offline testing uses `OfflineMockGrounder`, which is explicitly scoped as a color/region heuristic for development only rather than full semantic understanding. An edge case that can still challenge the local segmenter is a target whose HSV hue/saturation closely matches the background or a neighboring distractor while moving rapidly between async VLM refresh intervals (`keyframe_interval_s = 2.0 s`).
