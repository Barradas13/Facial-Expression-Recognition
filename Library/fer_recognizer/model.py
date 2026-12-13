"""Single-model facial expression recognizer (the library's main entry point).

``FERModel`` mirrors ``RealTesting/fer_recognizer.py`` from the research
repository but loads its artifacts from inside the installed wheel::

    import cv2
    from fer_recognizer import FERModel

    model = FERModel(model_name="overall_best")
    img = cv2.imread("face.jpg")
    print(model.recognize(img))       # "smile" / "neutral" / "sad" (or None)

The returned labels are always ``"smile"``, ``"neutral"`` or ``"sad"`` (use
``label_map`` to rename them).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Union

import cv2
import numpy as np

from .backend import ModelBackend, get_available_models
from .detector import FaceMeshDetector
from .features import compute_geometric_features

__all__ = ["FERModel"]

_Frame = np.ndarray
_PathLike = Union[str, Path]


class FERModel:
    """Detect the largest face in a frame and classify its expression.

    Parameters
    ----------
    model_path:
        Path to a ``joblib`` bundle. When given it takes precedence over
        ``model_name``.
    model_name:
        Bundled preset, see :meth:`get_available_models` (default
        ``"overall_best"``).
    static_image_mode:
        ``True`` (default) treats every frame independently, which is what
        single-image recognition needs. Pass ``False`` for video/webcam loops so
        MediaPipe tracks the face between frames (``FER`` does this automatically).
    smooth_window:
        Number of consecutive frames averaged for the probabilities. ``1``
        disables smoothing.
    label_map:
        Optional mapping applied to the raw labels, e.g.
        ``{"smile": "happy", "sad": "unhappy"}``.
    max_faces:
        Maximum number of faces detected per frame.
    min_detection_confidence, min_tracking_confidence:
        MediaPipe thresholds.
    device:
        Accepted for API parity with :class:`fer_recognizer.FER`. The exported
        models are scikit-learn estimators, so inference always runs on CPU.
    detector:
        Optional pre-built :class:`fer_recognizer.detector.FaceMeshDetector` to
        share between models. The instance is not closed by :meth:`close` in
        that case.
    """

    def __init__(
        self,
        model_path: Optional[_PathLike] = None,
        model_name: str = "overall_best",
        static_image_mode: bool = True,
        smooth_window: int = 1,
        label_map: Optional[Dict[str, str]] = None,
        max_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        device: str = "cpu",
        detector: Optional[FaceMeshDetector] = None,
    ) -> None:
        self.device = device
        self.label_map = dict(label_map or {})
        self.smooth_window = max(1, int(smooth_window))
        self._prob_history: Deque[np.ndarray] = deque(maxlen=self.smooth_window)

        self.backend: ModelBackend = ModelBackend.load(model_name, model_path)

        self._owns_detector = detector is None
        self.face_mesh: Optional[FaceMeshDetector] = detector or FaceMeshDetector(
            static_image_mode=static_image_mode,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ------------------------------------------------------------- properties
    @property
    def classes(self) -> tuple[str, ...]:
        """Raw class labels of the loaded model."""
        return self.backend.classes

    @property
    def model_label(self) -> str:
        """Human readable label stored in the bundle (e.g. ``"Overall best"``)."""
        return self.backend.model_label

    @property
    def model_name(self) -> str:
        """Bundle family: ``overall_best``, ``geometric``, ``combined_single``..."""
        return self.backend.kind

    @property
    def model_info(self) -> Dict[str, Any]:
        """Metadata advertised by the bundle (metrics, feature list, source path)."""
        return self.backend.info()

    @staticmethod
    def get_available_models() -> list[str]:
        """Return the names of the bundled model presets."""
        return get_available_models()

    # -------------------------------------------------------------- inference
    @staticmethod
    def _to_bgr(image: _Frame, bgr: bool) -> _Frame:
        """Normalise cv2 input (gray/BGRA/float) to a contiguous 8-bit BGR image."""
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"unsupported image shape {image.shape}")
        if image.dtype != np.uint8:
            image = np.clip(image * 255.0 if image.dtype.kind == "f" and image.max() <= 1.0
                            else image, 0, 255).astype(np.uint8)
        if not bgr:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(image)

    def _empty_result(self, error: Optional[str] = None, n_faces: int = 0) -> Dict[str, Any]:
        return {
            "label": None,
            "raw_label": None,
            "probabilities": None,
            "face_found": False,
            "landmarks_px": None,
            "n_faces": n_faces,
            "model": self.model_label,
            "error": error,
        }

    def recognize_with_details(self, image: _Frame, bgr: bool = True) -> Dict[str, Any]:
        """Classify the largest face in ``image`` and return every intermediate result.

        Returns
        -------
        dict
            ``label`` (mapped label or ``None``), ``raw_label``, ``probabilities``
            (dict), ``face_found``, ``landmarks_px`` (``(N, 2)`` array),
            ``n_faces``, ``model`` and ``error``.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return self._empty_result("empty image")

        if self.face_mesh is None:
            raise RuntimeError("FERModel is closed; create a new instance.")

        frame = self._to_bgr(image, bgr)
        detection = self.face_mesh.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face = self.face_mesh.find_largest(detection["faces"])
        if face is None:
            self._prob_history.clear()
            return self._empty_result(detection["error"], detection["n_faces"])

        geometry = compute_geometric_features(face.landmarks_px)
        probs = self.backend.predict_proba(geometry, face.landmarks_px)

        if self.smooth_window > 1:
            self._prob_history.append(probs)
            probs = np.mean(self._prob_history, axis=0)

        raw_label = self.classes[int(np.argmax(probs))]
        label = self.label_map.get(raw_label, raw_label)
        probabilities = {
            self.label_map.get(name, name): float(prob)
            for name, prob in zip(self.classes, probs)
        }
        return {
            "label": label,
            "raw_label": raw_label,
            "probabilities": probabilities,
            "face_found": True,
            "landmarks_px": face.landmarks_px,
            "n_faces": detection["n_faces"],
            "model": self.model_label,
            "error": None,
        }

    def recognize(self, image: _Frame, bgr: bool = True) -> Optional[str]:
        """Return the expression label of ``image`` (``None`` when no face is found)."""
        return self.recognize_with_details(image, bgr=bgr)["label"]

    def predict(self, frame: _Frame) -> Optional[str]:
        """Alias of :meth:`recognize` for an already loaded BGR frame."""
        return self.recognize(frame, bgr=True)

    # ------------------------------------------------------------- management
    def load_model(self, path: _PathLike) -> None:
        """Replace the loaded artifact with a custom ``joblib``/``pickle`` bundle."""
        self.backend = ModelBackend.from_path(path)
        self._prob_history.clear()

    @classmethod
    def from_preset(cls, model_name: str, **kwargs: Any) -> "FERModel":
        """Create a model from a bundled preset name."""
        return cls(model_name=model_name, **kwargs)

    def close(self) -> None:
        """Release the MediaPipe FaceMesh resources."""
        if self.face_mesh is not None and self._owns_detector:
            self.face_mesh.close()
        self.face_mesh = None

    def __enter__(self) -> "FERModel":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"FERModel(model_name={self.model_name!r}, label={self.model_label!r}, "
            f"classes={self.classes!r})"
        )

