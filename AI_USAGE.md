# AI Usage Disclosure Report

This report documents AI tool usage across our **Facial Expression Recognition** project. Throughout development, AI was used selectively as a productivity aid—handling repetitive boilerplate, path refactoring, schema adaptation, and review—while all problem framing, feature engineering, experimental design, and architectural decisions remained human-led.

---

## 1. AI Tools Used and Their Purposes

| AI Tool | Primary Purposes |
| :--- | :--- |
| **Antigravity** (Gemini & Claude) | Codebase comprehension, workspace reorganization, path refactoring, repetitive experiment-loop and real-time inference scaffolding, debugging, and technical documentation. |
| **Cline** (DeepSeek API) | Code review, debugging, repository organization, and compiling the team's existing implementation into a unified library interface. |
| **ChatGPT** | Revising project reports, refining technical explanations, and improving clarity. |

---

## 2. Estimated Percentages of AI Usage

| Category | Share | Scope |
| :--- | :---: | :--- |
| **AI-Generated Code** | **~15%** | Primarily repetitive boilerplate whose design and interfaces were already defined by the team—such as adapting real-time inference/webcam demos and batch experiment loops—plus technical model documentation. |
| **AI-Assisted Code** | **~35%** | Existing team code migrated from prior work or written for this project that received AI-assisted adaptation, path refactoring, debugging, or review. |
| **Total AI-Reviewed / AI-Involved** | **~50%** | Combined share of code generated, adapted, or reviewed with AI assistance (reflecting tool involvement rather than independent AI authorship of core logic). |

---

## 3. AI Usage by OSEMN Stage

### 3.1 Obtain
* **AI-Assisted Review:** Used for comprehension, debugging, and consistency checks on the MediaPipe extraction pipeline migrated from a prior team project.
* **Scope Boundary:** Core image-processing logic and feature-extraction equations remained untouched by AI.

### 3.2 Scrub
* **AI-Assisted Verification:** Used to check landmark similarity alignment, eye-line roll normalization, inter-ocular scaling, and missing-value handling across merged datasets.

### 3.3 Explore
* **AI-Assisted Adaptation:** Used to adapt exploratory-analysis code migrated from a prior project to the current dataset paths, feature schemas, and plots.
* **Diagnostic Review:** Assisted with reviewing class-separability findings (such as `sad` vs. `neutral` confusion) to inform feature choices.

### 3.4 Model
* **AI-Assisted Refactoring:** Used for updating hardcoded paths during workspace reorganization and checking cross-validation/preprocessing isolation to prevent data leakage.
* **AI-Generated Boilerplate (~15% overall):** Delegated repetitive batch-experiment loops—sweeping PCA dimensions (`k ∈ {30, 60, 100, 150, 250}`) across the 5 classifiers, comparing single-stage vs. 2-stage soft-probability pipelines, and exporting top model bundles—to execute the team's already-defined modeling plan.

### 3.5 iNterpret
* **Real-Time Inference:** The `observableMediaPipe` baseline is human-made (AI-reviewed/debugged), while the other real-time inference wrappers and webcam demos were AI-adapted/generated from the established interface to avoid rewriting repetitive boilerplate.
* **Library Compilation:** **Cline** organized and compiled the team's existing implementation into a unified library interface without altering core algorithms.
* **Documentation & Reports:** **Antigravity** and **ChatGPT** assisted with technical model documentation and report polishing.

---

## 4. Verification & Team Accountability

1. **Static Checks:** Verified all new and modified Python modules with `py_compile`.
2. **Reproducibility & Runtime Testing:** Confirmed that the real-time preprocessing pipeline reproduces offline RAF-DB test metrics (top-1: Acc `0.7922` / Macro F1 `0.7429`; top-2: Acc `0.7917` / Macro F1 `0.7428`) and runs end-to-end on sample facial images.
3. **Library & Code Understanding:** Verified that the compiled library preserves the team's original logic; every member understands all submitted math, features, and code and takes full responsibility for the final submission.
