# RealTesting

Real-time facial expression recognition using MediaPipe FaceMesh landmarks,
geometric facial features and a scikit-learn model loaded with `joblib`.

## Requirements

- Python >= 3.12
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

> `mediapipe==0.10.21` requires `numpy<2`, which in turn caps `pandas` below 3.0
> and `opencv-python` below 5.0.

## Install

```powershell
poetry install
```

## Run

Place the trained model at the path configured in `Config.py`
(`MODEL_PATH = "./models/expression_model.pkl"`), then:

```powershell
poetry run python observableMediaPipe.py
```

Press `q` in the preview window to exit.

## Notes

- The webcam settings, landmark indices and feature order live in `Config.py`
  and must stay aligned with the order used while training the model.
- The repository currently ships `models/randomforest_model.pkl`; point
  `MODEL_PATH` at it if you are not using `expression_model.pkl`.

