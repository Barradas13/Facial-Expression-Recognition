# AI Usage Disclosure Report

This document provides an explicit and transparent disclosure of AI tool usage across the **Facial Expression Recognition** project, in accordance with team accountability and academic/project transparency guidelines.

---

## 1. AI Tools Used and Their Purposes

| AI Tool | Primary Purposes |
| :--- | :--- |
| **Antigravity** (Gemini & Claude coding assistants) | Codebase comprehension across team modules, repository restructuring, relative path refactoring, automated experiment pipeline scripting, PCA real-time inference wrapper scaffolding, debugging, and Markdown documentation (`models/README.md`, `AI_USAGE.md`). |
| *Additional Team Tools (if any)* | *Teammates (Felipe, Tony) may append any other IDE/LLM tools used during data acquisition, EDA, or modeling prior to final submission.* |

---

## 2. Estimated Percentages of AI Usage

Across the submitted codebase, approximately **50%** of the code was touched, reviewed, or produced with AI involvement, while the remaining **50%** was independently written by team members:

| Category | Estimated Share | Definition & Scope |
| :--- | :---: | :--- |
| **AI-Generated Code** | **~15%** | Self-contained scripts and documentation generated from explicit human specifications (e.g., `Model/train_hierarchical_landmarks.py`, `Model/run_experiments.py`, `RealTesting/fer_recognizer_pca.py`, `RealTesting/webcam_demo_pca.py`, `models/README.md`). |
| **AI-Assisted Code** | **~35%** | Human-designed algorithms, notebooks, and pipelines refactored, debugged, or reviewed with AI assistance (e.g., repository reorganization, `ROOT_DIR` path updates, feature/model diagnostics, and minor edits). |
| **Total AI-Reviewed / AI-Involved Code** | **~50%** | Combined share of AI-generated and AI-assisted code across the project. |
| **Independently Human-Authored Code** | **~50%** | Core computer vision, data acquisition, EDA, geometric feature engineering, custom PCA, and baseline modeling logic written directly by team members. |

---

## 3. AI Usage Details by Major Module

### 3.1 `Obtain/` — Data Acquisition & Feature Extraction (`Obtainer.py`, `Config.py`)
* **Human Contribution:** Designed the OSEMN data ingestion pipeline, image quality gating (blur, brightness, resolution), MediaPipe FaceMesh 478-landmark extraction, initial 12 geometric features, and subsequent eye-line roll alignment expanding to 22 geometric features.
* **AI Involvement:** AI-assisted code review and comprehension; no automated logic replacement of the core extraction equations.

### 3.2 `Exploring/` & `TEST/` — Exploratory Data Analysis (`explore_fer.ipynb`, `obtain_fer.ipynb`)
* **Human Contribution:** Authored the exploratory notebooks, statistical summaries, class-balance audits, and 15 diagnostic figures under `TEST/outputs/figures/`.
* **AI Involvement:** Minimal/AI-reviewed only where needed for inspecting outputs and aligning dataset schemas.

### 3.3 `Model/` — Core Modeling & Feature Engineering
* **Files:** `ModelGeometrics.py`, `ModelLandmarks.py`, `ModelLandmarks_2model.py`, `Combined.py`, `pca.py`, `train_hierarchical.py`, `train_overall_best.py`, `fer_recognizer.py`, `webcam_demo.py`.
* **Human Contribution:** Formulated the 478-landmark outer-eye-corner similarity alignment (`33`, `263`), implemented custom SVD/eigendecomposition PCA (`pca.py`), designed variance-balanced feature fusion (`pc / sqrt(k)` + `geo / sqrt(22)`), built the 2-stage hierarchical (`smile` vs `non-smile` → `sad` vs `neutral`) architecture, and analyzed geometric feature separability (`Model/Geometric_Features_Report.md`).
* **AI Involvement (AI-Assisted):** Refactored hardcoded/local paths to `ROOT_DIR`-relative paths when reorganizing `Model/`, `models/`, and `Result/`, and assisted with cross-module consistency checks.

### 3.4 `Model/` — Automated Experimentation (`train_hierarchical_landmarks.py`, `run_experiments.py`)
* **AI Involvement (AI-Generated under Human Specification):** Generated the experiment orchestration and 2-stage landmark evaluation scripts based on human-defined experimental design (restricting to the 5 existing classifiers—`DecisionTree`, `RandomForest`, `LogisticRegression`, `KNN`, `SVC`—sweeping PCA `k ∈ {30, 60, 100, 150, 250}`, comparing 2-stage vs single-stage, logging `Result/experiment_summary.csv`, and saving only the Top-3 models to `models/best/`).

### 3.5 `RealTesting/` — Real-Time Inference (`observableMediaPipe.py`, `fer_recognizer_pca.py`, `webcam_demo_pca.py`)
* **`observableMediaPipe.py` & `Config.py`:** Human-authored multi-face webcam inference pipeline for the 12-feature baseline RandomForest model.
* **`fer_recognizer_pca.py` & `webcam_demo_pca.py` (AI-Generated):** Created a standalone English-documented inference wrapper (`FERPCAModel`) and webcam demo matching `Model/fer_recognizer.py`'s API so the `models/best/` PCA + geometric SVC bundles can run in real time from `RealTesting/`.

### 3.6 Documentation & Repository Organization (`models/README.md`, `Result/`, `models/`)
* **AI-Assisted / AI-Generated:** Reorganized saved artifacts into `models/` and confusion matrices into `Result/`, and generated `models/README.md` documenting exact model bundle schemas and real-time preprocessing steps.

---

## 4. Verification, Review, and Accountability

All AI-generated and AI-assisted code in this repository was explicitly reviewed and verified by the team before submission:
1. **Syntax & Static Checks:** Verified all new and modified Python modules with `py_compile`.
2. **Reproducibility Checks:** Confirmed that the documented real-time preprocessing pipeline reproduces the saved test metrics on the RAF-DB test split (`top1_Combined_2stage_PCA_k60_SVC.joblib`: Accuracy `0.7922`, Macro F1 `0.7429`; `top2_Combined_PCA_k60_SVC.joblib`: Accuracy `0.7917`, Macro F1 `0.7428`).
3. **End-to-End Inference Verification:** Tested `FERPCAModel` inside the `RealTesting/` Poetry environment on sample images to confirm FaceMesh extraction, alignment, PCA projection, and prediction run cleanly.
4. **Team Understanding:** Every team member understands the mathematical formulation, feature pipelines, and implementation details of all submitted code, including segments generated or modified with AI assistance.
