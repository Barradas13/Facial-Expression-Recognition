# fer_recognizer

Facial Expression Recognition (**smile / neutral / sad**) packaged as a Python
library. It bundles MediaPipe FaceMesh landmark extraction, the geometric feature
engineering of the research pipeline and the trained scikit-learn models, so the
whole inference stack installs with a single wheel.

```python
import cv2
from fer_recognizer import *

model = FERModel(model_name="overall_best")
img = cv2.imread(r"C:\path\to\face.jpg")
print(model.recognize(img))          # "smile", "neutral", "sad" or None
```

## Installation

```powershell
python -m pip install fer_recognizer-0.1.0-py3-none-any.whl
```

## Quickstart

```python
import cv2
import fer_recognizer
from fer_recognizer import FERModel

model = FERModel(model_name="overall_best")   # or "random_forest"
img = cv2.imread(r"C:\path\to\face.jpg")

print(model.recognize(img))                   # label only
print(model.recognize_with_details(img))      # label + probabilities + landmarks
```

`recognize_with_details` returns:

| key | description |
| :--- | :--- |
| `label` | `"smile"`, `"neutral"`, `"sad"` or `None` when no face is found |
| `raw_label` | label before applying `label_map` |
| `probabilities` | `{"neutral": 0.27, "sad": 0.41, "smile": 0.32}` |
| `face_found` | `bool` |
| `landmarks_px` | `(478, 2)` FaceMesh landmarks in pixels |
| `n_faces` | number of detected faces |
| `model` | model label stored in the bundle |
| `error` | detection error (`"no face detected"`, ...) or `None` |

### High-level API (`FER`)

`FER` implements the interface sketched in `Library/basisClass.py` and works with
images, video files and webcams:

```python
from fer_recognizer import FER

fer = FER(model="overall_best", show=True, show_confidence=True)

print(fer.run_image(r"C:\path\to\face.jpg"))   # label for one image
fer.run_video(r"C:\path\to\clip.mp4")          # list of per-frame results
fer.run_webcam()                               # live webcam ('q' / 'Esc' to stop)

fer.close()
```

Use it as a context manager (`with FER(...) as fer:`) to release MediaPipe
resources automatically. Useful options: `max_faces`, `largest_face_only`,
`frame_skip`, `draw_landmarks`, `show_confidence`, `camera_index`, `model_path`.

## Bundled models

`get_available_models()` / `FER.get_available_models()` lists the presets that
ship inside the wheel:

| Preset | Model | Test accuracy | Macro F1 | Dataset |
| :--- | :--- | :---: | :---: | :--- |
| `overall_best` *(default for `FERModel`)* | 19 geometric features + PCA(90) of 468 roll-aligned landmarks + SVC (RBF, C=2.0) | **0.7917** | **0.7416** | RAF-DB (10,129) |
| `random_forest` *(default for `FER`)* | 12 geometric features + RandomForest | 0.6742 | 0.6445 | Kaggle (3,989) |

Aliases: `overall` / `best` → `overall_best`, `rf` / `randomforest` → `random_forest`.

### Using other trained artifacts

Any compatible `joblib` bundle can be loaded explicitly; the preprocessing
pipeline is auto-detected from the keys stored in the artifact:

```python
model = FERModel(model_path=r"C:\repo\models\best\top1_Combined_2stage_PCA_k60_SVC.joblib")
```

Supported layouts: `overall_best`, combined PCA + geometric (single or 2-stage,
`models/best/top*.joblib`), geometric 2-stage (`models/fer_2stage.joblib`) and
geometric-only classifiers (`models/randomforest_model.pkl`).

> **Note:** `models/fer_2stage.joblib` was serialised with **numpy >= 2**. It can
> only be loaded in an environment with numpy >= 2, while `mediapipe==0.10.21`
> requires numpy < 2. Re-export that artifact in a numpy < 2 environment to use it
> through `model_path`. The top-1/2/3 bundles are loadable out of the box
> (a `pca` compatibility shim is registered during loading).

## Requirements

- Python **3.10 – 3.12** (tested on 3.12)
- `numpy>=1.26,<2`
- `mediapipe==0.10.21` (legacy `mp.solutions.face_mesh` API, required)
- `opencv-python>=4.11,<5`
- `scikit-learn>=1.9.1,<2`
- `joblib>=1.6,<2`

All dependencies are declared in `pyproject.toml` and installed by `pip`.

## Building the wheel

From the `Library/` folder:

```powershell
python -m pip install build
python -m build --wheel
# wheel written to dist/fer_recognizer-0.1.0-py3-none-any.whl
```

Without the `build` package:

```powershell
python -m pip wheel . --no-deps -w dist
```

The trained artifacts live in `fer_recognizer/artifacts/` and are declared as
package data, so they are embedded in the wheel.

## Package layout

```text
Library/
├── fer_recognizer/
│   ├── __init__.py          # public exports (FER, FERModel, get_available_models)
│   ├── constants.py         # FaceMesh indices, feature order, artifact paths
│   ├── detector.py          # MediaPipe FaceMesh wrapper
│   ├── features.py          # geometric features + landmark alignment
│   ├── backend.py           # artifact loading + per-model preprocessing
│   ├── model.py             # FERModel (single model / single image)
│   ├── fer.py               # FER (image, video, webcam - basisClass.py API)
│   ├── _compat/pca.py       # `pca` shim for the models/best/* bundles
│   └── artifacts/           # overall_best.joblib, randomforest_model.pkl
├── examples/                # quickstart.py, webcam_demo.py
├── tests/test_smoke.py      # end-to-end smoke test
├── pyproject.toml
└── README.md
```

## Limitations

- The classifiers are three-class (**smile / neutral / sad**) scikit-learn
  estimators; inference runs on CPU (`device` is accepted for API parity only).
- `mediapipe==0.10.21` pins `numpy<2`; newer MediaPipe releases removed
  `mp.solutions` and are not supported.
- Model quality depends on the training data (RAF-DB / Kaggle subsets). FaceMesh
  must detect a face; otherwise the API returns `None` (never raises).
- Windows must use raw strings for paths (`r"C:\..."`), otherwise `\n`, `\t` etc.
  are interpreted as escape sequences.
