# Saved Models & Real-Time Input Specification

This document summarizes all feature/model combinations in the project, the corresponding saved model files, and the exact input format and preprocessing pipeline required for real-time inference (`RealTesting`).

---

## Quick Reference

| Category | Saved Model(s) | Raw Input | Model Input Dim | Ready for RealTesting? |
| :--- | :--- | :--- | :---: | :--- |
| **1A. 12 Geometric** | `models/randomforest_model.pkl`<br>`RealTesting/models/randomforest_model.pkl` | 12 geometric features | 12 | Yes (`RealTesting/observableMediaPipe.py`) |
| **1B. 22 Geometric (2-Stage)** | `models/fer_2stage.joblib` | 22 roll-aligned geometric features | 22 | Yes (`Model/fer_recognizer.py`, preset `"best_geometric"`) |
| **2. 478 Landmarks PCA + 22 Geo** | `models/best/top1_Combined_2stage_PCA_k60_SVC.joblib`<br>`models/best/top2_Combined_PCA_k60_SVC.joblib`<br>`models/best/top3_Combined_PCA_k100_SVC.joblib` | 478 `(x, y)` landmarks + 22 geometric features | 82 (`k=60`)<br>122 (`k=100`) | Yes (all scalers & PCA bundled; needs custom wrapper) |
| **3. 468 Landmarks PCA(90) + 19 Geo** | `models/overall_best.joblib` | 468 `(x, y)` landmarks + 19 geometric features | 109 | Yes (`Model/fer_recognizer.py`, preset `"overall_best"`) |
| **4. Early Combined+PCA (No Scaler/PCA)** | `models/combined+pca/LogisticRegression.pkl`<br>`models/combined+pca/SVC.pkl` | 190 PCA + 22 geometric features | 212 | **No** (missing `scaler` & `pca_result` objects) |

---

## 1. Geometric Features Only

### 1A. 12 Baseline Geometric Features (Single-Stage RandomForest)
* **Saved files**:
  * `models/randomforest_model.pkl`
  * `RealTesting/models/randomforest_model.pkl` (default used by `RealTesting/observableMediaPipe.py`)
* **Bundle keys**: `model`, `feature_cols`, `classes` (`['neutral', 'sad', 'smile']`)
* **Input format**: `pandas.DataFrame` or `np.ndarray` of shape `(1, 12)` (no `StandardScaler`).
* **Feature order** (defined in `RealTesting/Config.py`):
  ```text
  ear_left, ear_right, mar, mouth_width, mouth_height,
  brow_eye_distance_left, brow_eye_distance_right, mouth_curvature,
  nose_to_mouth_corner_left, nose_to_mouth_corner_right,
  face_width, face_height
  ```

### 1B. 22 Roll-Aligned Geometric Features (2-Stage MLP)
* **Saved file**: `models/fer_2stage.joblib` (`Best geometric`, Test Acc `0.7493`, Macro F1 `0.6841`)
* **Bundle keys**: `model_label`, `mode` (`"best_geometric"`), `scaler`, `stage1`, `stage2`, `feature_cols`, `classes`, `test_accuracy`, `test_macro_f1`
* **Input format**: `np.ndarray` of shape `(1, 22)`.
* **Preprocessing**:
  1. Extract 478 FaceMesh landmarks (`refine_landmarks=True`) and compute `geom = Geometric.computeGeom(landmarks_px)` from `Obtain/Obtainer.py`.
  2. Build `vec` in the exact order of `bundle["feature_cols"]` (22 features) and replace `NaN`/`inf` with `0.0`.
  3. Scale with `x_in = bundle["scaler"].transform(vec)`.
  4. Combine `stage1` (`smile` vs `non-smile`) and `stage2` (`sad` vs `neutral`) using soft probabilities:
     * `P(smile) = P_s1(smile)`
     * `P(neutral) = (1 - P_s1(smile)) * P_s2(neutral | non-smile)`
     * `P(sad) = (1 - P_s1(smile)) * P_s2(sad | non-smile)`
* **Existing inference wrapper**: `FERModel(model_name="best_geometric")` in `Model/fer_recognizer.py`.

---

## 2. 478 Landmarks + PCA + 22 Geometric Features (`models/best/`)

* **Saved files**:
  * `models/best/top1_Combined_2stage_PCA_k60_SVC.joblib` — **2-Stage SVC** (`k=60`, input dim `82`, Acc `0.7922`, Macro F1 `0.7429`, supports `predict_proba`)
  * `models/best/top2_Combined_PCA_k60_SVC.joblib` — **Single-Stage SVC** (`k=60`, input dim `82`, Acc `0.7917`, Macro F1 `0.7428`, `predict()` only)
  * `models/best/top3_Combined_PCA_k100_SVC.joblib` — **Single-Stage SVC** (`k=100`, input dim `122`, Acc `0.7892`, Macro F1 `0.7394`, `predict()` only)
* **Bundle keys**: `mode` (`"2stage"` or `"single"`), `feature_type`, `stage1` & `stage2` (or `model`), `scaler_lm`, `scaler_geo`, `pca_result`, `lm_feature_cols`, `geo_feature_cols`, `classes`, `metrics`, `best_params`
* **Raw inputs required from FaceMesh (`refine_landmarks=True`, 478 points)**:
  1. **Landmarks (`956` dims)**: `(x, y)` coordinates of all 478 points flattened in interleaved order `x_0, y_0, x_1, y_1, ..., x_477, y_477` (`bundle["lm_feature_cols"]`).
  2. **Geometric features (`22` dims)**: `Geometric.computeGeom(landmarks_px)` ordered by `bundle["geo_feature_cols"]`.
* **Preprocessing pipeline**:
  1. **Similarity-align landmarks** using outer eye corners (`33`, `263`): translate midpoint to origin, rotate eye line to horizontal, and divide by inter-ocular distance (`align_landmarks`).
  2. **Standardize & PCA-project landmarks**:
     ```python
     lm_s = bundle["scaler_lm"].transform(lm_aligned)
     pc = bundle["pca_result"].transform(lm_s)  # shape (1, 60) or (1, 100)
     ```
  3. **Standardize geometric features**:
     ```python
     g_s = bundle["scaler_geo"].transform(geo_vec)  # shape (1, 22)
     ```
  4. **Equal-variance block concatenation**:
     ```python
     X = np.hstack([pc / np.sqrt(pc.shape[1]), g_s / np.sqrt(g_s.shape[1])])
     ```
  5. **Predict**:
     * `top1` (`mode == "2stage"`): combine `stage1` and `stage2` via soft probability multiplication (`predict_hierarchical_soft`).
     * `top2` / `top3` (`mode == "single"`): `bundle["model"].predict(X)`.

---

## 3. 468 Landmarks PCA(90) + 19 Geometric Features (`Overall best`)

* **Saved file**: `models/overall_best.joblib` (Single-Stage SVC, Test Acc `0.7917`, Macro F1 `0.7416`)
* **Bundle keys**: `model_label`, `mode` (`"overall_best"`), `geom_cols`, `sc_geom`, `sc_lm`, `pca`, `sc_comb`, `svc`, `classes`, `test_accuracy`, `test_macro_f1`
* **Raw inputs required**:
  1. **468 landmarks (`936` dims)**: first 468 FaceMesh `(x, y)` points (excluding the 10 iris landmarks), concatenated as `[x_0..x_467, y_0..y_467]` after outer-eye-corner (`33`, `263`) roll/scale alignment.
  2. **19 pruned geometric features**: 22 geometric features excluding `face_width`, `nose_to_mouth_corner_right`, and `mar` (ordered by `bundle["geom_cols"]`).
* **Preprocessing pipeline**:
  ```python
  x_comb = np.hstack([
      bundle["sc_geom"].transform(g_vec),
      bundle["pca"].transform(bundle["sc_lm"].transform(lm_aligned_468)),
  ])
  probs = bundle["svc"].predict_proba(bundle["sc_comb"].transform(x_comb))
  ```
* **Existing inference wrapper**: `FERModel(model_name="overall_best")` (default) in `Model/fer_recognizer.py`.

---

## 4. Legacy `combined+pca` Models (Not Ready for RealTesting)

* **Saved files**:
  * `models/combined+pca/LogisticRegression.pkl` (expects `212` dims)
  * `models/combined+pca/SVC.pkl` (expects `212` dims)
* **Note**: These `.pkl` files only store the final classifier (`model`, `feature_cols`, `classes`) without `scaler_lm`, `scaler_geo`, or `pca_result (k=190)`. Use `models/best/` or `models/overall_best.joblib` for `RealTesting` instead.
