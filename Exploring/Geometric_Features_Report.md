# Geometric Features Analysis & Recommendations Report

**Dataset:** `Model/data/geometric_features.csv` & `Model/data/landmark_features.csv`  
**Samples:** 3,989 accepted images (3,987 complete rows; 2 dropped due to `NaN` in `ear_right`)  
**Class Breakdown:** `smile` (1,708) · `neutral` (1,184) · `sad` (1,097)

---

## 1. Executive Summary

- **Current baseline models** (`Model/ModelGeometrics.py`) trained on the 12 existing geometric features achieve **63.3%–67.4% accuracy** (`0.6038–0.6445` Macro F1) with GridSearchCV, led by RandomForest (`0.6742` accuracy, `0.6445` Macro F1) and LogisticRegression (`0.6729` accuracy, `0.6396` Macro F1).
- **Where the models succeed:** `smile` is well separated (~83–84% recall in RF/LR) because mouth-opening and mouth-stretching features (`mouth_width`, `mouth_height`, `mouth_curvature`, `mar`) have large effect sizes for `smile` vs `neutral` ($|d| = 1.08\text{ to }1.86$).
- **Primary bottleneck:** **`sad` vs `neutral` confusion.** In RandomForest, **42.5% of `sad` samples (93/219)** are misclassified as `neutral`, and **25.7% of `neutral` samples (61/237)** are misclassified as `sad`. None of the current 12 features have a strong `sad`-vs-`neutral` effect size (largest $|d| = 0.201$).
- **Redundancy & noise:** `mar` and `mouth_height` are nearly collinear ($r = +0.9780$), while `face_width` ($p = 0.262$) and `nose_to_mouth_corner_right` ($p = 0.277$) show no statistically significant difference across classes.
- **Roll-alignment & ablation findings:**
  - Raw `y`-difference features (e.g., `mouth_corner_asym`, `inner_brow_eye`) lose ~50% of their apparent `sad`-vs-`neutral` effect after **eye-line roll alignment**—meaning unaligned `y` differences partly leak head-tilt artifacts rather than pure expression.
  - True rotation-invariant / roll-aligned features (`mouth_corner_vs_lower_lip_rot`, `mouth_curvature_iod_rot`, `nostril_width`, `eye_to_mouth_corner_rot`, `ear_asym`) **improve** after alignment and lift **LogisticRegression Macro F1 by +1.57%** (`0.6356` → `0.6513`, `sad` recall `0.443` → `0.498`) and **RandomForest Macro F1** (`0.6561` → `0.6611`).
  - Even with 22 geometric features, accuracy plateaus around **68.8%**, showing that sparse 2D landmark distances alone cannot fully separate subtle `sad` vs `neutral` expressions on 48×48 images.

---

## 2. Current 12 Geometric Features (`Obtain/Obtainer.py`)

All linear distances (except dimensionless ratios `ear_*`, `mar`, `mouth_curvature`) are normalized by the **inter-ocular distance (`iod_px`)**—the Euclidean distance between the right and left 6-point eye centers.

| Feature | Definition / Landmarks (`Config.py`) | Normalization |
| :--- | :--- | :--- |
| `ear_left`, `ear_right` | 6-point Eye Aspect Ratio: $\frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2\|p_1 - p_4\|}$ | Eye width (dimensionless) |
| `mar` | Mouth Aspect Ratio: `mouth_height / mouth_width` | Mouth width (dimensionless) |
| `mouth_width` | Distance between mouth corners (`61`, `291`) | IOD |
| `mouth_height` | Distance between inner lips (`13`, `14`) | IOD |
| `mouth_curvature` | `(mean_corner_y - lip_center_y) / mouth_width` | Mouth width |
| `brow_eye_distance_left`, `_right` | Mid upper-brow (`334`/`105`) to eye center | IOD |
| `nose_to_mouth_corner_left`, `_right` | Nose tip (`1`) to mouth corner (`291`/`61`) | IOD |
| `face_width` | Face-oval side-to-side (`234` to `454`) | IOD |
| `face_height` | Forehead (`10`) to chin (`152`) | IOD |

---

## 3. Quantitative Evaluation on `geometric_features.csv`

### 3.1 Class Separability (ANOVA $F$ & Cohen's $d$)

| Feature | 3-Class ANOVA $F$ | $d$ (`smile` vs `neutral`) | $d$ (`sad` vs `neutral`) | $p$ (`sad` vs `neutral`) | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`mouth_width`** | **1655.44** | **+1.857** | +0.009 | 0.826 | Dominant `smile` detector; blind to `sad` vs `neutral` |
| **`mouth_height`** | **735.75** | **+1.275** | +0.193 | $6.0\times 10^{-6}$ | Strong `smile` cue; weak `sad` cue |
| **`mouth_curvature`** | **512.57** | **-1.122** | **-0.201** | $2.0\times 10^{-6}$ | Best current `sad`-vs-`neutral` feature, still modest |
| **`mar`** | **500.16** | **+1.076** | +0.152 | $3.4\times 10^{-4}$ | Redundant with `mouth_height` ($r = +0.9780$) |
| `brow_eye_distance_right` | 31.10 | -0.280 | -0.017 | 0.688 | Weak `smile` cue; no `sad` vs `neutral` signal |
| `brow_eye_distance_left` | 30.52 | -0.288 | -0.030 | 0.479 | Redundant with right ($r = +0.7437$) |
| `ear_right` | 21.49 | -0.262 | -0.195 | $4.0\times 10^{-6}$ | Modest eye narrowing in both `smile` and `sad` |
| `ear_left` | 18.40 | -0.249 | -0.187 | $1.2\times 10^{-5}$ | Same as `ear_right` |
| `nose_to_mouth_corner_left` | 9.45 | +0.174 | +0.107 | 0.012 | Weak |
| `face_height` | 9.39 | +0.006 | +0.142 | $8.4\times 10^{-4}$ | Weak; sensitive to pitch/jaw drop |
| `face_width` | 1.34 | +0.019 | -0.043 | 0.313 | **Not significant** ($p = 0.262$) |
| `nose_to_mouth_corner_right` | 1.29 | +0.063 | +0.046 | 0.279 | **Not significant** ($p = 0.277$) |

### 3.2 Key Issues Identified

1. **Redundancy:** `mar` ↔ `mouth_height` ($r = +0.9780$) and `brow_eye_distance_left` ↔ `brow_eye_distance_right` ($r = +0.7437$).
2. **Missing Upper-Face & Cheek Action Units:** Mid-brow distance (`105`/`334`) misses inner-brow raise/furrow (AU1/AU4), and no current feature measures cheek raise (AU6) or nostril flaring.
3. **Real-Time Considerations (for Felipe's live test):**
   - `ear_right` produced **2 `NaN`s** on edge-case detections; real-time inference should guard against `NaN`s instead of dropping frames.
   - Unaligned `y`-coordinate differences are sensitive to **head roll** (tilting the head).

---

## 4. Roll-Aligned Candidate Features (`landmark_features.csv`)

To avoid head-tilt artifacts in live webcam inference, all landmarks were **roll-aligned to the horizontal eye line** before computing coordinate differences:

| Candidate Feature (Roll-Aligned) | FaceMesh Landmarks (IOD-normalized) | ANOVA $F$ | $d$ (`smile` vs `neut`) | $d$ (`sad` vs `neut`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`ear_asym`** | $\|\text{ear}_{\text{left}} - \text{ear}_{\text{right}}\|$ | 39.07 | -0.072 | **+0.236** | Rotation-invariant; strongest pure `sad`-vs-`neutral` cue |
| **`eye_to_mouth_corner_rot`** | $\frac{1}{2}(\text{dist}(33,61) + \text{dist}(263,291))$ | **375.05** | **-0.835** | **+0.204** | Rotation-invariant cheek-raise (AU6) & face-elongation cue |
| **`mouth_corner_asym_rot`** | $\|y'_{61} - y'_{291}\|$ | 8.17 | +0.073 | **+0.170** | Dropped from $F=66.08$ unaligned (proving unaligned was mostly head roll) |
| **`inner_brow_eye_rot`** | $\frac{1}{2}[(y'_{133}-y'_{107}) + (y'_{362}-y'_{336})]$ | 12.62 | -0.201 | **-0.142** | Captures inner-brow movement |
| **`mouth_curvature_iod_rot`** | $\frac{y'_{61}+y'_{291}}{2} - \frac{y'_{13}+y'_{14}}{2}$ | **797.43** | **-1.280** | **-0.128** | Much stronger than `mouth_curvature` ($F=512.57$) |
| **`mouth_corner_vs_lower_lip_rot`** | $\frac{y'_{61}+y'_{291}}{2} - y'_{17}$ | **1010.53** | **-1.449** | -0.101 | Strongest non-width `smile` feature |
| **`nostril_width`** | $\text{dist}(98, 327)$ | **688.92** | **+1.224** | +0.020 | Rotation-invariant `smile` cue (alare widening) |
| **`upper_lip_to_nose_rot`** | $y'_0 - y'_2$ | **307.37** | **-0.855** | -0.013 | Upper-lip raise (AU10/AU12) |

---

## 5. Model Ablation Benchmark (80/20 Stratified Split)

Evaluated on the exact same 80/20 split (`random_state=42`, $N_{\text{clean}} = 3,987$) using `scikit-learn`:

| Feature Set | Model | Accuracy | Macro F1 | `sad` Recall | `sad`→`neutral` Errors |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A: Baseline (12)** | RF (`n=200`) | 0.6842 | 0.6561 | 0.466 | 86 |
| | LR (`C=10`) | 0.6667 | 0.6356 | 0.443 | 88 |
| | KNN (`k=9, p=1`) | 0.6466 | 0.6129 | 0.384 | 105 |
| **B: Pruned (9)** *(drop `face_width`, `nose_to_mouth_corner_right`, `mar`)* | RF | 0.6767 | 0.6515 | **0.502** | 82 |
| | LR | 0.6479 | 0.6173 | 0.447 | 88 |
| | KNN | 0.6341 | 0.6026 | 0.388 | 107 |
| **C: Baseline + 10 New (22)** | **RF** | **0.6880** | **0.6611** | 0.484 | **79** |
| | LR | 0.6742 | 0.6451 | 0.470 | 88 |
| | KNN | 0.6429 | 0.6039 | 0.333 | 116 |
| **D: Pruned + 10 New (19)** | RF | 0.6742 | 0.6443 | 0.461 | 85 |
| | **LR** | **0.6779** | **0.6513** | **0.498** | **79** |
| | **KNN** | **0.6516** | **0.6187** | 0.379 | 110 |

---

## 6. Recommendations

1. **Add roll-aligned / rotation-invariant geometric features** to `Geometric.computeGeom()` in `Obtain/Obtainer.py`:
   - `ear_asym`, `eye_to_mouth_corner_rot`, `mouth_curvature_iod_rot`, `nostril_width`, `mouth_corner_vs_lower_lip_rot`, and `upper_lip_to_nose_rot`.
2. **Always roll-align landmarks to the eye line** before computing vertical (`y`) differences—this prevents head tilt from masquerading as facial expression in live webcam testing.
3. **Prune weak/redundant features for distance/linear models** (`KNN`, `LogisticRegression`), while keeping the full set for tree ensembles (`RandomForest`).
4. **Recognize the ceiling of sparse 2D geometry (~69%):** Improving `sad` vs `neutral` significantly beyond ~69% will likely require **full normalized landmarks** (Approach B) or **image-based CNN/appearance features** (Approach C on aligned 224×224 crops) that capture texture (nasolabial folds, lip press, brow furrowing).

---

## 7. Progress Summary & Deliverables

Everything completed in this cycle and included in the handoff package:

1. **Feature Audit & Statistical Analysis:** Evaluated all 12 baseline features on 3,989 accepted images, identifying `sad`-vs-`neutral` confusion as the main bottleneck and flagging `mar`/`mouth_height` collinearity ($r = +0.9780$) plus non-significant `face_width` and `nose_to_mouth_corner_right`.
2. **Head-Roll Normalization & Feature Expansion:** Tested candidate FaceMesh features with eye-line roll alignment to eliminate head-tilt artifacts and added 10 new roll-aligned / rotation-invariant features to `Obtain/Config.py` and `Obtain/Obtainer.py` (22 geometric features total).
3. **Dataset Regeneration:** Re-ran `Obtain/Obtainer.py` (`4,254` images → `3,989` accepted, `265` rejected) and synced the updated 22-feature `geometric_features.csv` to `Model/data/geometric_features.csv`.
4. **2-Stage Hierarchical Model & Export (`Model/train_hierarchical.py`):** Implemented and trained the `smile` vs `non-smile` → `sad` vs `neutral` soft-probability RandomForest pipeline (`0.6830` test accuracy, `0.6526` Macro F1, `0.8247` `smile` F1) and exported the deployment bundle to `Model/artifacts/fer_2stage.joblib`.
5. **Real-Time Recognizer & Webcam Demo (`Model/fer_recognizer.py`, `Model/webcam_demo.py`):** Wrapped the exported model behind `FERModel.recognize(img)` (with persistent `FaceMesh(static_image_mode=False)`, `NaN`-safe fallback, and optional rolling-window smoothing) ready for webcam integration.

