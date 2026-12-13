"""High-level Facial Expression Recognition interface.

``FER`` implements the public API sketched in ``Library/basisClass.py``::

    from fer_recognizer import FER

    fer = FER(model="overall_best")
    print(fer.run_image("face.jpg"))
    fer.run_video("clip.mp4")
    fer.run_webcam()

The class orchestrates the pipeline in the same order as the research code:
load frame -> detect faces (FaceMesh) -> pick a face -> extract landmarks ->
compute geometric features -> preprocess -> classify.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from .backend import ModelBackend, get_available_models
from .detector import FaceLandmarks, FaceMeshDetector
from .features import FeatureVector, compute_geometric_features

__all__ = ["FER"]

_Frame = np.ndarray
_PathLike = Union[str, Path]

_QUIT_KEYS = (ord("q"), 27)  # 'q' or ESC


class FER:
    """Facial Expression Recognition for images, videos and webcams.

    Parameters
    ----------
    model:
        Bundled preset name (see :meth:`get_available_models`) or a model name
        resolvable by :func:`fer_recognizer.get_available_models`. Defaults to
        ``"random_forest"`` to match ``basisClass.py``; ``"overall_best"`` is the
        most accurate preset (79.2% accuracy on RAF-DB).
    model_path:
        Explicit ``joblib``/``pickle`` artifact; takes precedence over ``model``.
    device:
        Kept for API parity. The exported scikit-learn models always run on CPU.
    max_faces:
        Maximum number of faces detected per frame.
    largest_face_only:
        Classify the largest detected face (``True``) or the first one (``False``).
    min_detection_confidence, min_tracking_confidence:
        MediaPipe FaceMesh thresholds.
    show:
        Display an annotated OpenCV window for image/video/webcam runs.
    draw_landmarks:
        Draw all 478 FaceMesh points on the displayed frame.
    show_confidence:
        Append the winning probability to the on-screen label.
    camera_index:
        OpenCV camera index used by :meth:`run_webcam`.
    frame_skip:
        Process one every ``frame_skip + 1`` frames (``0`` processes every frame).
    """

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        model: str = "random_forest",
        model_path: Optional[_PathLike] = None,
        device: str = "cpu",
        # Face detection
        max_faces: int = 2,
        largest_face_only: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        # Processing
        show: bool = True,
        draw_landmarks: bool = False,
        show_confidence: bool = False,
        camera_index: int = 0,
        frame_skip: int = 0,
    ) -> None:
        if int(max_faces) < 1:
            raise ValueError("max_faces must be >= 1")
        if int(frame_skip) < 0:
            raise ValueError("frame_skip must be >= 0")

        self.model = str(model)
        self.model_path: Optional[Path] = Path(model_path).expanduser() if model_path else None
        self.device = device
        self.max_faces = int(max_faces)
        self.largest_face_only = bool(largest_face_only)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self.show = bool(show)
        self.draw_landmarks = bool(draw_landmarks)
        self.show_confidence = bool(show_confidence)
        self.camera_index = int(camera_index)
        self.frame_skip = int(frame_skip)

        self._backend: Optional[ModelBackend] = None
        self._detector: Optional[FaceMeshDetector] = None
        self._closed = False
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_probabilities: Dict[str, float] = {}

        self._initialize_model()

    # ------------------------------------------------------------ properties
    @property
    def classes(self) -> tuple[str, ...]:
        """Raw class labels of the loaded model."""
        return self._require_backend().classes

    @property
    def model_label(self) -> str:
        """Human readable model label stored in the bundle."""
        return self._require_backend().model_label

    @property
    def model_info(self) -> Dict[str, Any]:
        """Metadata advertised by the bundle (metrics, feature list, source path)."""
        return self._require_backend().info()

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        """Result of the most recent :meth:`_process_frame` call."""
        return self._last_result

    @property
    def last_probabilities(self) -> Dict[str, float]:
        """Class probabilities of the most recent successfully classified frame."""
        return dict(self._last_probabilities)

    def _require_backend(self) -> ModelBackend:
        if self._backend is None:
            raise RuntimeError("FER model is not initialized; call load_model() first.")
        return self._backend

    # ========================================================
    # PUBLIC METHODS
    # ========================================================

    def run_webcam(self) -> List[Dict[str, Any]]:
        """Run facial expression recognition using a webcam.

        Returns
        -------
        list of dict
            One entry per processed frame with ``frame_index``, ``label``,
            ``probabilities``, ``face_found`` and ``n_faces``.

        Notes
        -----
        Press ``q`` or ``Esc`` in the preview window to stop the loop.
        """
        self._ensure_open()
        self._initialize_detector(static_image_mode=False)
        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open webcam (camera_index={self.camera_index}).")
        try:
            if self.show:
                print("Facial Expression Recognition - press 'q' or 'Esc' to stop.")
            return self._process_webcam(capture)
        finally:
            capture.release()
            if self.show:
                self._destroy_windows()

    def run_video(self, path: _PathLike) -> List[Dict[str, Any]]:
        """Recognize facial expressions in a video file.

        Returns
        -------
        list of dict
            One entry per processed frame (see :meth:`run_webcam`).
        """
        self._ensure_open()
        self._initialize_detector(static_image_mode=False)
        video_path = Path(path).expanduser()
        if not video_path.is_file():
            raise FileNotFoundError(f"video not found: {video_path}")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video: {video_path}")
        try:
            if self.show:
                print("Facial Expression Recognition - press 'q' or 'Esc' to stop.")
            return self._process_video(capture)
        finally:
            capture.release()
            if self.show:
                self._destroy_windows()

    def run_image(self, path: _PathLike) -> Optional[str]:
        """Recognize the facial expression in an image.

        Parameters
        ----------
        path:
            Path of a picture readable by OpenCV.

        Returns
        -------
        str or None
            ``"smile"``, ``"neutral"``, ``"sad"`` or ``None`` when no face is found.
        """
        self._ensure_open()
        frame = self._load_frame(path)
        self._initialize_detector(static_image_mode=True)
        label = self._process_frame(frame)

        if self.show or self.draw_landmarks or self.show_confidence:
            canvas = self._draw_results(frame, self._last_result)
            if self.show:
                self._show_image("FER - image", canvas, delay=0)
                self._destroy_windows()
        return label

    def predict(self, frame: _Frame) -> Optional[str]:
        """Predict the expression in an already loaded BGR frame.

        No window is shown and the frame is never modified.
        """
        self._ensure_open()
        self._initialize_detector(static_image_mode=True)
        return self._process_frame(frame)

    def load_model(self, path: _PathLike) -> None:
        """Load a custom trained model (``joblib``/``pickle`` bundle)."""
        self.model_path = Path(path).expanduser()
        self._backend = ModelBackend.from_path(self.model_path)
        self._last_result = None
        self._last_probabilities = {}

    @staticmethod
    def get_available_models() -> List[str]:
        """Return available predefined models."""
        return get_available_models()

    def close(self) -> None:
        """Release all resources."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._destroy_windows()
        self._closed = True

    def __enter__(self) -> "FER":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        label = self._backend.model_label if self._backend is not None else None
        return f"FER(model={self.model!r}, label={label!r})"

    # ========================================================
    # INTERNAL METHODS
    # ========================================================

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("FER instance is closed; create a new one.")

    def _initialize_detector(
        self, static_image_mode: Optional[bool] = None
    ) -> FaceMeshDetector:
        """Create (or reuse) the MediaPipe FaceMesh detector.

        ``static_image_mode`` switches between single-image and video tracking.
        Calling this with the current mode is a no-op, which keeps MediaPipe's
        temporal tracking alive inside video/webcam loops.
        """
        self._ensure_open()
        wanted_static = True if static_image_mode is None else bool(static_image_mode)

        if self._detector is not None and not self._detector.closed:
            if self._detector.static_image_mode == wanted_static:
                return self._detector
            self._detector.close()

        self._detector = FaceMeshDetector(
            static_image_mode=wanted_static,
            max_num_faces=max(self.max_faces, 1),
            refine_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        return self._detector

    def _initialize_model(self) -> ModelBackend:
        """Load the configured model preset/artifact."""
        self._backend = ModelBackend.load(self.model, self.model_path)
        return self._backend

    def _load_frame(self, frame: Any) -> _Frame:
        """Accept a path or a numpy frame and return a contiguous 8-bit BGR image."""
        if frame is None:
            raise ValueError("frame is None")

        if isinstance(frame, (str, Path)):
            path = Path(frame).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"image not found: {path}")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"could not decode image: {path}")
            return image

        if isinstance(frame, np.ndarray):
            if frame.size == 0:
                raise ValueError("empty frame")
            image = frame
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"unsupported frame shape {image.shape}")
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            return np.ascontiguousarray(image)

        raise TypeError(f"frame must be a path or numpy array, got {type(frame).__name__}")

    def _detect_faces(self, frame: _Frame) -> Dict[str, Any]:
        """Run FaceMesh on a BGR frame (convert to RGB first)."""
        detector = self._detector
        if detector is None or detector.closed:
            detector = self._initialize_detector(static_image_mode=True)
        return detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def _select_largest_face(self, faces: Any) -> Optional[FaceLandmarks]:
        """Pick the largest face (or the first one when ``largest_face_only=False``)."""
        faces = list(faces or [])
        if not faces:
            return None
        if self.largest_face_only:
            return FaceMeshDetector.find_largest(faces)
        return faces[0]

    def _extract_landmarks(self, frame: _Frame, face: Optional[FaceLandmarks]) -> Optional[np.ndarray]:
        """Return the pixel landmarks of ``face`` as a float array."""
        if face is None:
            return None
        if frame is None:
            raise ValueError("frame is None")
        return np.asarray(face.landmarks_px, dtype=float)

    def _extract_features(self, landmarks: Any) -> FeatureVector:
        """Compute the 22 geometric features and keep the landmarks for the model."""
        points = np.asarray(landmarks, dtype=float)
        return FeatureVector(
            geometry=compute_geometric_features(points),
            landmarks_px=points,
        )

    def _preprocess_features(self, features: FeatureVector) -> FeatureVector:
        """Replace ``nan``/``inf`` values with ``0.0`` (training-time behaviour)."""
        if not isinstance(features, FeatureVector):
            raise TypeError("expected a FeatureVector from _extract_features()")
        return features.clean()

    def _predict_expression(self, features: FeatureVector) -> str:
        """Classify preprocessed features and cache the probabilities."""
        backend = self._require_backend()
        probs = backend.predict_proba(features.geometry, features.landmarks_px)
        self._last_probabilities = {
            label: float(prob) for label, prob in zip(backend.classes, probs)
        }
        return backend.classes[int(np.argmax(probs))]

    def _process_frame(self, frame: _Frame) -> Optional[str]:
        """Run the full pipeline on one BGR frame and store the result."""
        self._ensure_open()
        image = self._load_frame(frame)
        detection = self._detect_faces(image)
        face = self._select_largest_face(detection["faces"])

        if face is None:
            self._last_probabilities = {}
            self._last_result = {
                "label": None,
                "probabilities": None,
                "face_found": False,
                "landmarks_px": None,
                "n_faces": int(detection["n_faces"]),
                "error": detection["error"],
            }
            return None

        landmarks = self._extract_landmarks(image, face)
        features = self._preprocess_features(self._extract_features(landmarks))
        label = self._predict_expression(features)

        self._last_result = {
            "label": label,
            "probabilities": dict(self._last_probabilities),
            "face_found": True,
            "landmarks_px": landmarks,
            "n_faces": int(detection["n_faces"]),
            "error": None,
        }
        return label

    def _process_video(self, source: Any) -> List[Dict[str, Any]]:
        """Iterate over an opened ``cv2.VideoCapture`` and classify its frames."""
        results: List[Dict[str, Any]] = []
        frame_index = -1
        step = self.frame_skip + 1
        last_summary: Optional[Dict[str, Any]] = None

        while True:
            ok, frame = source.read()
            if not ok:
                break
            frame_index += 1

            processed = frame_index % step == 0
            if processed:
                self._process_frame(frame)
                summary = self._summarize(frame_index)
                results.append(summary)
                last_summary = summary
            else:
                summary = last_summary

            if self.show:
                result = self._last_result
                if not processed and result is not None:
                    result = dict(result, landmarks_px=None)
                canvas = self._draw_results(frame, result)
                if self._show_image("FER - video", canvas, delay=1) in _QUIT_KEYS:
                    break

        return results

    def _process_webcam(self, camera: Any) -> List[Dict[str, Any]]:
        """Iterate over an opened webcam capture (same loop as :meth:`_process_video`)."""
        return self._process_video(camera)

    def _summarize(self, frame_index: int) -> Dict[str, Any]:
        """Build the compact per-frame entry stored in ``run_*`` result lists."""
        result = self._last_result or {}
        return {
            "frame_index": int(frame_index),
            "label": result.get("label"),
            "probabilities": result.get("probabilities"),
            "face_found": bool(result.get("face_found", False)),
            "n_faces": int(result.get("n_faces", 0)),
        }

    def _draw_results(self, frame: _Frame, prediction: Any) -> _Frame:
        """Return an annotated copy of ``frame`` with the face box and label."""
        canvas = frame.copy()
        if isinstance(prediction, dict):
            result = prediction
        else:
            result = {
                "label": prediction,
                "probabilities": None,
                "landmarks_px": None,
                "face_found": prediction is not None,
            }

        label = result.get("label")
        landmarks = result.get("landmarks_px")
        color = self._label_color(label)

        if landmarks is not None:
            points = np.asarray(landmarks)
            x_min, y_min = int(points[:, 0].min()), int(points[:, 1].min())
            x_max, y_max = int(points[:, 0].max()), int(points[:, 1].max())
            pad = int(0.05 * max(x_max - x_min, y_max - y_min, 1))
            x0, y0 = max(0, x_min - pad), max(0, y_min - pad)
            x1, y1 = x_max + pad, y_max + pad
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)

            if self.draw_landmarks:
                for x, y in points[:, :2]:
                    cv2.circle(canvas, (int(x), int(y)), 1, (0, 255, 0), -1, cv2.LINE_AA)

            text = (label or "unknown").upper()
            probabilities = result.get("probabilities")
            if self.show_confidence and probabilities:
                text = f"{text} ({max(probabilities.values()):.0%})"
            cv2.putText(
                canvas,
                text,
                (x0, max(20, y0 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )
        elif self.show:
            cv2.putText(
                canvas,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (128, 128, 128),
                2,
                cv2.LINE_AA,
            )

        return canvas

    # ------------------------------------------------------------- UI helpers
    @staticmethod
    def _label_color(label: Optional[str]) -> tuple[int, int, int]:
        """BGR colour associated with each expression."""
        colors = {"smile": (0, 200, 0), "neutral": (255, 180, 0), "sad": (0, 100, 255)}
        return colors.get((label or "").lower(), (200, 200, 200))

    def _show_image(self, window_name: str, frame: _Frame, delay: int = 1) -> int:
        """Show a frame; returns the pressed key (255 when no key/headless)."""
        try:
            cv2.imshow(window_name, frame)
            return cv2.waitKey(delay) & 0xFF
        except cv2.error as exc:  # pragma: no cover - depends on the display server
            self.show = False
            warnings.warn(
                f"OpenCV could not open a window ({exc}); running headless.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 255

    @staticmethod
    def _destroy_windows() -> None:
        try:
            cv2.destroyAllWindows()
        except cv2.error:  # pragma: no cover - headless OpenCV
            pass
