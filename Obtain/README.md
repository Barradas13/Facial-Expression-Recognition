# Obtain — Facial Image Ingestion & Feature Extraction Pipeline

A batch processing stage that takes a directory of raw face images and produces a clean, validated, machine-readable dataset: cropped and eye-aligned face images, a per-image manifest, a rejection log, a geometric feature table, and a normalized landmark table.

This stage is the "Obtain" phase of the pipeline: it turns messy on-disk images into consistent tabular features and cleaned crops that downstream stages can consume.

---

## Overview

The pipeline walks an input image directory, loads every supported image, and runs each one through a validation gate and a face-analysis stage. Images that fail validation or contain no detectable face are recorded with an explicit rejection reason rather than silently dropped. Images that pass produce two parallel feature representations:

- **Geometric features** — interpretable, scale-invariant distance/ratio measurements (eye openness, mouth aspect ratio, brow-to-eye distance, mouth curvature, etc.), many of them roll-corrected so they remain stable when the head is tilted.
- **Normalized landmark vectors** — the full set of face landmarks, translated to a mid-eye origin and divided by interocular distance so every face lives in a comparable coordinate frame, with optional depth.

Optionally, the stage also writes two cropped versions of each accepted face: a tight bounding-box crop and a canonical eye-aligned crop.

Every accepted and rejected image is accounted for in output CSVs, and a human-readable audit summary is printed at the end so you can see at a glance how many images were found, accepted, rejected, and why.

---

## Data Roadmap

The data flows through the following stages, in order. Each stage either passes the record forward or records a rejection reason and short-circuits.

1. **Discovery**
   Recursively scan the input directory for files whose extension is in the configured allowed set. Hidden files and hidden directories are skipped. Paths are sorted for deterministic, reproducible runs.

2. **Loading**
   Each image is read from disk and decoded to an RGB array. Unreadable or corrupted files are recorded as `unreadable image` and passed forward as rejected records (the run continues).

3. **Validation gate**
   Every loaded image is scored on three quality axes:
   - **Sharpness** — Laplacian variance below the threshold → `blurry`.
   - **Exposure** — mean gray value outside the configured low/high band → `too dark` / `too bright`.
   - **Resolution** — shortest side below the configured minimum → `low resolution`.
   Failing any check records a combined rejection reason and the image is excluded from feature extraction. The measured metrics are still written to the manifest.

4. **Face detection**
   Validated images are passed to MediaPipe FaceMesh. If multiple faces are present, the largest face (by bounding-box area) is selected and the rest ignored. Zero faces → `no face detected`.

5. **Landmark extraction**
   For the selected face, all landmarks are captured in two forms:
   - **Normalized image coordinates** (0–1 relative to image size), plus MediaPipe's depth value.
   - **Pixel coordinates** (integer x/y in the original image).

6. **Feature derivation (two parallel branches)**
   - **Geometric branch** — derives a fixed dictionary of interpretable measurements from the pixel landmarks. Scale is removed by dividing distances by the interocular distance (IOD). A roll-correction step rotates all points so the eye line is horizontal before taking vertical measurements, making those measurements robust to head tilt.
   - **Landmark branch** — translates all landmarks so the mid-eye point is the origin, then divides by IOD, producing a scale- and translation-invariant landmark vector. Depth (z) can optionally be included, scaled into the same pixel units as x/y before normalization.

7. **Optional crop & alignment**
   If crop saving is enabled:
   - A **raw crop** is written: the bounding box of all landmarks expanded by a configurable margin.
   - An **aligned crop** is written: an affine transform rotates, scales, and translates the face so the eyes land at fixed target positions in a fixed-size output canvas.
   Degenerate crops (zero/negative size, zero-length eye line) are skipped with a message rather than crashing.

8. **Assembly**
   All per-image records are collected and split into output tables: the full manifest, the rejection log, the geometric feature table, the normalized landmark table, and a landmark index (a column-name → landmark-index mapping).

9. **Audit**
   A summary is printed to the console: total images, accepted, rejected, face detection rate, per-source and per-subject counts, rejection reason breakdown, and label distribution. Row counts of the feature tables are cross-checked against the accepted count, with warnings on mismatch.

---

## Techniques Used

- **MediaPipe FaceMesh** for face detection and dense landmark extraction. With landmark refinement enabled the mesh yields **478 points** (468 base + 10 iris); without refinement, 468. The pipeline targets **MediaPipe 0.10.21** — newer versions change the landmark API and will not work unmodified.
- **Laplacian variance** as a no-reference blur metric. High variance = sharp edges; low variance = blurry.
- **Mean grayscale intensity** as a cheap exposure metric for detecting under- and over-exposed images.
- **Largest-face selection by bounding-box area** when multiple faces are detected, so the intended subject is chosen deterministically.
- **Interocular distance (IOD) normalization** — the distance between eye centers — used as the scale unit throughout, making every geometric feature and every landmark vector invariant to how close the subject was to the camera.
- **Eye Aspect Ratio (EAR)** — a six-point ratio per eye that quantifies eye openness, robust to scale.
- **Mouth Aspect Ratio (MAR)** — inner-lip height over mouth width, quantifying mouth opening.
- **Roll correction** — all landmarks are rotated about the mid-eye point so the eye line is horizontal before vertical measurements (brow slopes, mouth curvature, lip-to-nose distances) are taken. This makes those features stable under head tilt.
- **Affine eye alignment** — a 2×3 affine matrix (rotation + uniform scale + translation) maps the two eye centers onto fixed target coordinates in a fixed-size canvas, producing a canonical face crop.
- **Idempotent outputs** — CSVs are overwritten, and the crop directory is wiped at the start of each run, so re-running never leaves stale data behind.
- **Per-image fault isolation** — any error on a single image is captured into that image's record (as a rejection reason / error field) and the run continues. A last-resort guard also protects against unexpected exceptions.
- **Convention-based metadata parsing** — `source`, `subject_id`, and `label` are inferred from directory names and filename tokens using a configurable alias map, so datasets that follow a naming convention are labeled automatically.

---

## Report: What Gets Created

All outputs are written under the configured output directory (default set in `Config.py`).

| Output | Location | Contents |
|---|---|---|
| **Manifest** | `manifest.csv` | One row per discovered image. Includes path, inferred source / subject / label, validation metrics (width, height, blur score, brightness), face-found flag, landmark count, face count, rejection reason, and error field. |
| **Rejection log** | `rejected_images.csv` | Subset of the manifest containing only rejected images and their reasons. |
| **Geometric features** | `geometric_features.csv` | One row per accepted image: IOD in pixels plus the full set of scale-invariant, roll-corrected geometric features (EAR per eye, EAR asymmetry, MAR, mouth width/height, brow-eye distances, mouth curvature, nose-to-mouth-corner distances, face width/height, nostril width, inner-brow distance, and roll-corrected variants). |
| **Landmark features** | `landmark_features.csv` | One row per accepted image: metadata plus normalized `x_i`, `y_i` (and optionally `z_i`) columns for every landmark index in use. |
| **Landmark index** | `landmark_index.csv` | Mapping from each feature column name (`x_0`, `y_0`, …) to its FaceMesh landmark index and axis. Use this to interpret the landmark feature table. |
| **Raw crops** | `crops/raw/` | Tight bounding-box crop of each accepted face, expanded by the configured margin. Only written if crop saving is enabled. |
| **Aligned crops** | `crops/aligned/` | Eye-aligned, fixed-size canonical face crop for each accepted image. Only written if crop saving is enabled. |

Crop filenames are derived from the image's path relative to the input root, with path separators and unsafe characters replaced, so crops from different subdirectories never collide.

The console audit at the end of the run reports:

- total images found
- accepted (passed validation)
- rejected at ingestion, with a breakdown by reason
- face detection rate among accepted images
- images per source
- images per subject
- label distribution among accepted images
- row-count consistency checks for the geometric and landmark tables

---

## Configuration

Pipeline behavior is controlled by `Config.py`, which is imported by the pipeline. Key knobs include:

- `image_dir` / `output_dir` — input and output roots
- `extensions` — accepted image file extensions
- `blur_threshold`, `brightness_low`, `brightness_high`, `min_resolution` — validation gate thresholds
- `crop_margin`, `align_output_size` — crop and alignment geometry
- `static_image_mode`, `max_num_faces`, `refine_landmarks`, `min_detection_confidence`, `min_tracking_confidence` — FaceMesh settings
- `save_crops`, `include_z` — toggle crop output and depth columns
- `landmark_indices` — subset of landmarks to emit in the landmark table (`None` = all)
- `CLASS_ALIASES`, `GENERIC_SUBJECT_TOKENS` — metadata parsing rules for labels and subject IDs

---

## How to Run

This project uses **Poetry**. From the project root:

```bash
poetry install
poetry run python obtain.py