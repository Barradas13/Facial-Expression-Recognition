# Facial Expression Recognition

**Facial Expression Recognition Using Facial Landmarks and Machine Learning**

A computer vision and machine learning project developed at Westlake University to classify visible facial expressions from images and real-time webcam input.

The project investigates how facial geometry and facial landmark representations can be used to distinguish three expression classes: **smile, sad, and neutral**. Instead of relying directly on raw image pixels, the system extracts facial landmarks, derives geometric measurements, and applies machine learning models to these structured representations.

The repository contains the complete workflow, from facial image processing and feature extraction to model training, evaluation, and real-time testing.

---

## Project Workflow

The project follows a data science workflow inspired by the **OSEMN methodology**: Obtain, Scrub, Explore, Model, and iNterpret. These activities are implemented across several independent folders rather than through a single centralized pipeline.

### 1. Obtain — Facial Data Processing

**Folder:** [`Obtain/`](Obtain/)

The first stage transforms raw facial images into structured data suitable for machine learning.

The pipeline:
- Discovers and loads images from the configured input directory.
- Checks image quality, including sharpness, brightness, and resolution.
- Uses MediaPipe FaceMesh to detect faces and extract facial landmarks.
- Selects the largest detected face when an image contains multiple faces.
- Computes geometric facial features, such as eye and mouth measurements.
- Normalizes facial landmarks to reduce the influence of face position and scale.
- Optionally generates raw and eye-aligned face crops.

The resulting data includes image manifests, rejection logs, geometric feature tables, and normalized landmark tables. These outputs are used by the subsequent stages.

The data validation, cleaning, and normalization activities are incorporated into this stage; they are not currently implemented as a separate `Scrub/` folder.

**Documentation:** [`Obtain/README.md`](Obtain/README.md)

### 2. Explore — Exploratory Data Analysis

**Folder:** [`Exploring/`](Exploring/)

This stage investigates the features generated during Obtain.

The exploratory notebook:
- Loads the generated CSV files.
- Analyzes the distribution of geometric facial features.
- Examines relationships between features and expression classes.
- Produces diagnostic plots to help understand the dataset.

The resulting visualizations support decisions about feature representation and model development.

**Documentation:** [`Exploring/README.md`](Exploring/README.md)

### 3. Model — Training and Model Selection

**Folder:** [`Model/`](Model/)

This stage experiments with different feature representations and supervised machine learning algorithms.

The project investigates:
- Geometric facial features.
- Raw and aligned facial landmark representations.
- Combined geometric and landmark features.
- Principal Component Analysis (PCA) for dimensionality reduction.
- Different classification approaches, including Random Forest, Logistic Regression, Support Vector Machines, K-Nearest Neighbors, Decision Trees, and Multi-Layer Perceptrons.

Models are trained and evaluated using the available datasets. The experiments compare their classification performance using metrics such as accuracy and macro F1-score.

Selected trained models are exported as serialized artifacts for later inference.

**Documentation:** [`Model/README.md`](Model/README.md)

### 4. Evaluate — Results and Model Artifacts

**Folders:** [`Result/`](Result/) and [`models/`](models/)

These folders contain the outputs of the modeling experiments.

- `Result/` stores evaluation results, including experiment summaries and confusion matrices.
- `models/` stores serialized trained models and documents their required input representations and preprocessing pipelines.

Keeping the evaluation outputs and trained model artifacts separate from the training scripts makes it easier to inspect experimental results and reuse selected models.

**Documentation:**
- [`Result/README.md`](Result/README.md)
- [`models/README.md`](models/README.md)

### 5. RealTesting — Real-Time Inference

**Folder:** [`RealTesting/`](RealTesting/)

The final stage tests trained models outside the training workflow.

Using MediaPipe FaceMesh, the system extracts facial landmarks from webcam frames, derives the required features, applies the corresponding preprocessing, and passes the resulting representation to a trained classifier.

The real-time implementation can display the predicted expression and provides a practical way to test model behavior on live input.

**Documentation:** [`RealTesting/README.md`](RealTesting/README.md)

---

## Repository Structure

```text
Facial-Expression-Recognition/
│
├── Obtain/                 # Image processing and feature extraction
│   ├── README.md
│   ├── pyproject.toml
│   └── ...
│
├── Exploring/              # Exploratory data analysis
│   ├── README.md
│   ├── pyproject.toml
│   └── ...
│
├── Model/                  # Model training and experiments
│   ├── README.md
│   ├── pyproject.toml
│   └── ...
│
├── RealTesting/            # Real-time inference and testing
│   ├── README.md
│   ├── pyproject.toml
│   └── ...
│
├── data/                   # Processed datasets and feature tables
│
├── models/                 # Exported trained models
│   └── README.md
│
├── Result/                 # Evaluation results and experiment summaries
│   └── README.md
│
├── README/                 # Additional project documentation
│   ├── OVERVIEW.md
│   ├── METHODOLOGY.md
│   └── tools.md
│
├── Documents/              # Project documents
├── References/             # Reference material
│
├── LICENSE
└── README.md               # Main project documentation
```

Each major executable stage has its own README containing more detailed information about its implementation, dependencies, configuration, and execution.

The `data/`, `models/`, and `Result/` directories are shared data and artifact locations, not independent Python projects.

---

## Installation and Environment Setup

### Requirements

- Python **3.12**
- [Poetry](https://python-poetry.org/) **2.0 or later**
- Git

The project uses Poetry to manage dependencies and virtual environments. Each executable stage has its own `pyproject.toml` and `poetry.lock`, meaning that each stage has an **independent Poetry environment**.

This separation allows the stages to maintain their own dependencies without requiring one shared environment for the entire repository.

### Setting up an environment

Clone the repository:

```bash
git clone https://github.com/Barradas13/Facial-Expression-Recognition.git
cd Facial-Expression-Recognition
```

To install the dependencies for a stage, navigate to its directory and execute:

```bash
cd Obtain

poetry env use 3.12
poetry install
```

The same procedure applies independently to `Exploring/`, `Model/`, and `RealTesting/`.

**Important:** Installing dependencies in one directory does not install them in the other environments. Each stage must be installed separately before it can be executed.

Python 3.12 is the recommended interpreter for all four environments. The Obtain, Exploring, and RealTesting configurations explicitly require Python 3.12; the Model configuration requires Python 3.12 or newer.

---

## Executing Each Stage

All commands below should be executed from the corresponding folder.

### Obtain

```bash
cd Obtain

poetry install
poetry run python Obtainer.py
```

This processes the configured image directory and generates the feature tables and other outputs described in `Obtain/README.md`.

### Exploring

```bash
cd Exploring

poetry install
poetry run jupyter notebook explore_fer.ipynb
```

Alternatively, execute the notebook without opening the interactive interface:

```bash
poetry run jupyter nbconvert --to notebook --execute --inplace explore_fer.ipynb
```

Make sure the outputs generated by Obtain are available in the configured data directory before running the notebook.

### Model

```bash
cd Model

poetry install
```

To train the principal models:

```bash
poetry run python train_overall_best.py
```

```bash
poetry run python train_hierarchical.py
```

Other experiments and model implementations are available in the same directory. Refer to [`Model/README.md`](Model/README.md) for the available scripts, model configurations, and exported artifacts.

The training scripts require the corresponding processed datasets to be available in the repository's `data/` directory.

### RealTesting

```bash
cd RealTesting

poetry install
poetry run python observableMediaPipe.py
```

The real-time implementation requires the trained model to be available at the path configured in `Config.py`. Refer to [`RealTesting/README.md`](RealTesting/README.md) for model requirements and additional setup instructions.

---

## Important Notes

- **Independent environments:** Always run scripts through the Poetry environment belonging to their respective folder.
- **Execution directory:** Run commands from the relevant stage directory, since some scripts use relative paths to locate data, models, and outputs.
- **Data dependencies:** The stages share files through the repository's `data/`, `models/`, and `Result/` directories. Ensure the required inputs and trained models are available before running a stage.
- **Detailed documentation:** Each executable stage and the main artifact directories have their own README. Consult those documents for implementation details, configuration options, and troubleshooting.
- **Model compatibility:** Real-time inference must use the same feature definitions, ordering, and preprocessing transformations used during model training. The `models/README.md` documents the input requirements for the exported models.

---

## Authors

Developed by students at **Westlake University**.

**Repository:** [github.com/Barradas13/Facial-Expression-Recognition](https://github.com/Barradas13/Facial-Expression-Recognition)

