# PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization

High-sampling-rate computer vision pipeline inside `candidate/vision/` that locates, segments, and tracks an object described in plain English from either a complete video file (`--video`) or a live camera/frame-directory stream (`--live`) using a shared `process_frame(frame, timestamp, description)` API.

---

## 1. Quick Setup (Under 2 Minutes)

```bash
pip install -r candidate/vision/requirements.txt
```

Verify everything (geometry unit tests, occlusion/absence/re-entry tests, dual-input video/live tests, and CPU FPS benchmark):

```bash
python -m pytest candidate/vision/test_and_benchmark.py -v
python candidate/vision/test_and_benchmark.py
```

---

## 2. Live API Drop-In (Zero Code Edits)

Copy `candidate/vision/.env.example` to `candidate/vision/.env` (or export environment variables):

```bash
VISION_API_URL=https://api.openai.com/v1/chat/completions
VISION_MODEL=gpt-4o-mini
VISION_API_KEY=sk-...
```

*(Also supports Gemini REST `:generateContent` endpoints automatically.)*

Run against a video or live stream:

```bash
# Video file mode
python candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4

# Live webcam (index 0) or frame directory mode
python candidate/vision/runner.py --prompt "the silver wrench" --live 0 --preview
python candidate/vision/runner.py --prompt "the blue battery pack" --live path/to/frames_dir
```

Outputs are saved to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.

---

## 3. Offline / Mock Grounding Mode (Important Scope Note)

When `VISION_API_URL` / `VISION_API_KEY` are unset (or `--offline` is passed), `OfflineMockGrounder` is used automatically for local development, testing, and benchmarking.

- **Important Limitation:** `OfflineMockGrounder` uses deterministic HSV color keyword + spatial-cue parsing (or an optional `--mock-json path/to/grounding.json` file). It is **only a lightweight offline approximation** for testing and does **not** provide arbitrary open-vocabulary semantic understanding like `LiveVLMGrounder`.

---

## 4. Architecture & Geometry Conventions

- **`grounder.py` (`VisionGrounder` + `AsyncGrounderWorker`):** Runs slow VLM/LLM grounding asynchronously in a single-slot daemon background thread (`submit()` / `poll()`), never blocking `process_frame()`.
- **`segmenter_tracker.py` (`PromptSegmenterTracker`):**
  - Seeds a discriminative foreground-vs-background HSV likelihood lookup table from the grounding ROI.
  - Cleans per-frame masks using morphological opening (`5x5` ellipse) and closing (`5x5` ellipse) + connected-component selection gated by appearance similarity, area bounds, and Kalman teleport limits.
  - Computes all geometry directly from the cleaned binary mask (`m00`, `m10/m01`, `mu20/mu02/mu11`, `boundingRect`, `minAreaRect`).
  - **Orientation Angle Convention (`orientation_deg`):** Computed from binary mask central moments via $\theta = \frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20} - \mu_{02})$, wrapped to **`(-90.0°, +90.0°]`** relative to the image `+X` axis (rightward), with positive angles rotating clockwise toward the image `+Y` axis (downward).
  - **Tracking States:** `TRACKING`, `REACQUIRING` (brief miss/unverified re-entry — emits `area_px = 0`), and `LOST` (object absent — emits `area_px = 0` without hallucinating a mask).
