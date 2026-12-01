# RealTesting

Real-time facial expression recognition using MediaPipe FaceMesh landmarks,
geometric facial features and a scikit-learn model loaded with `joblib`.

## Requirements

- Python **3.12** (3.13/3.14 are rejected by `requires-python` because
  `mediapipe==0.10.21` and `numpy<2` only ship CPython 3.12 wheels)
- [Poetry](https://python-poetry.org/) >= 2.0

## Dependencies

Declared in `pyproject.toml` and pinned through `poetry.lock`:

| Package | Version | Purpose |
| --- | --- | --- |
| `mediapipe` | `0.10.21` | FaceMesh landmark extraction |
| `opencv-python` | `>=4.11,<5` | Webcam capture and frame drawing (`cv2`) |
| `numpy` | `>=1.26,<2` | Numerical operations (required by mediapipe) |
| `pandas` | `>=2.3,<3` | Feature frame passed to the model |
| `joblib` | `>=1.6,<2` | Loading the trained `.pkl` model |
| `scikit-learn` | `>=1.9.1,<2` | Required to unpickle the `RandomForestClassifier` |

> `mediapipe==0.10.21` requires `numpy<2`, which in turn caps `pandas` below 3.0
> and `opencv-python` below 5.0.

## Install

```powershell
# Make sure the env is built on Python 3.12 before installing.
poetry env use "$env:LOCALAPPDATA\Python\pythoncore-3.12-64\python.exe"
poetry install
```

If `poetry run python -c "import cv2"` reports `ModuleNotFoundError`, the
declared virtualenv is empty or was created with the wrong interpreter. Check
it and reinstall:

```powershell
poetry env list --full-path   # must end in -py3.12
poetry env use <path-to-python-3.12.exe>
poetry install
```

## Run

Place the trained model at the path configured in `Config.py`
(`MODEL_PATH = "./models/randomforest_model.pkl"`), then run from this folder:

```powershell
poetry run python observableMediaPipe.py
```

Press `q` in the preview window to exit.

## Notes

- The webcam settings, landmark indices and feature order live in `Config.py`
  and must stay aligned with the order used while training the model.
- `models/randomforest_model.pkl` is a pickled dict with the keys `model`,
  `feature_cols` and `classes`; the script unpacks `saved_data["model"]`.
- Use `poetry run python ...` (not a bare `python`) so the script runs inside the
  Poetry virtualenv, and run it from `RealTesting/` so `./models/...` resolves.

