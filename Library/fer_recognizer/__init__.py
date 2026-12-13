"""Facial Expression Recognition (smile / neutral / sad).

``fer_recognizer`` bundles MediaPipe FaceMesh landmark extraction, the geometric
feature engineering of the research pipeline and the exported scikit-learn
models, so expression recognition is a two-liner::

    import cv2
    from fer_recognizer import *

    model = FERModel(model_name="overall_best")
    img = cv2.imread("face.jpg")
    print(model.recognize(img))          # "smile" / "neutral" / "sad" / None

Public API
----------
:class:`FERModel`
    Single-model recognizer for one frame/image (recommended entry point).
:class:`FER`
    Higher level interface with image, video and webcam helpers
    (implements ``Library/basisClass.py``).
:class:`ModelBackend`
    Low level bundle loader + preprocessing/prediction pipeline.
:func:`get_available_models`
    Names of the model presets shipped inside the wheel.
"""

from __future__ import annotations

from .backend import BUNDLED_MODELS, ModelBackend, get_available_models, resolve_model_path
from .constants import CLASS_NAMES, DEFAULT_MODEL, GEOMETRIC_FEATURE_ORDER
from .detector import FaceLandmarks, FaceMeshDetector
from .features import FeatureVector, align_landmarks, compute_geometric_features
from .fer import FER
from .model import FERModel

__version__ = "0.1.0"

__all__ = [
    "BUNDLED_MODELS",
    "CLASS_NAMES",
    "DEFAULT_MODEL",
    "FACE_MODELS",
    "FER",
    "FERModel",
    "FaceLandmarks",
    "FaceMeshDetector",
    "FeatureVector",
    "GEOMETRIC_FEATURE_ORDER",
    "ModelBackend",
    "__version__",
    "align_landmarks",
    "compute_geometric_features",
    "get_available_models",
    "resolve_model_path",
]

#: Convenient alias for the bundled preset names.
FACE_MODELS = tuple(get_available_models())
