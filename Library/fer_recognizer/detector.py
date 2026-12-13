"""MediaPipe FaceMesh detection wrapper.

The project depends on the legacy ``mediapipe.solutions.face_mesh`` API, which is
available in ``mediapipe==0.10.21`` (the only version validated by the exported
models). Newer releases dropped ``mp.solutions``, so a clear error is raised when
an incompatible version is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:  # pragma: no cover - exercised only when mediapipe is missing
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "fer_recognizer requires mediapipe==0.10.21 (with numpy<2). "
        "Install it with: python -m pip install \"mediapipe==0.10.21\" \"numpy<2\""
    ) from exc

__all__ = ["FaceLandmarks", "FaceMeshDetector"]


@dataclass(frozen=True)
class FaceLandmarks:
    """A single detected face.

    Attributes
    ----------
    landmarks_px:
        ``(N, 2)`` integer landmarks in pixel coordinates.
    landmarks_norm:
        ``(N, 3)`` normalised ``(x, y, z)`` landmarks as produced by MediaPipe.
    """

    landmarks_px: np.ndarray
    landmarks_norm: np.ndarray

    @property
    def n_landmarks(self) -> int:
        """Number of landmarks of this face (478 with iris refinement)."""
        return int(self.landmarks_px.shape[0])

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box ``(x_min, y_min, x_max, y_max)`` of the face in pixels."""
        x_min, y_min = self.landmarks_px.min(axis=0)
        x_max, y_max = self.landmarks_px.max(axis=0)
        return float(x_min), float(y_min), float(x_max), float(y_max)

    @property
    def bbox_area(self) -> float:
        """Area (in pixels²) of the face bounding box, used to pick the largest face."""
        x_min, y_min, x_max, y_max = self.bbox
        return float((x_max - x_min) * (y_max - y_min))


class FaceMeshDetector:
    """Thin, reusable wrapper around ``mp.solutions.face_mesh.FaceMesh``.

    Parameters
    ----------
    static_image_mode:
        ``True`` for still images, ``False`` for video streams (MediaPipe then
        tracks the face between frames).
    max_num_faces:
        Maximum number of faces to detect.
    refine_landmarks:
        Adds the 10 iris landmarks (478 points). Required by every exported model.
    min_detection_confidence, min_tracking_confidence:
        MediaPipe thresholds.
    """

    def __init__(
        self,
        static_image_mode: bool = True,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.static_image_mode = bool(static_image_mode)
        self.max_num_faces = int(max_num_faces)
        self.refine_landmarks = bool(refine_landmarks)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self._mesh = self._create_mesh()

    # ------------------------------------------------------------------ setup
    def _create_mesh(self) -> Any:
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe has no 'solutions' API. "
                "Install mediapipe==0.10.21 (with numpy<2) as required by fer_recognizer."
            )
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=self.static_image_mode,
            max_num_faces=self.max_num_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    # --------------------------------------------------------------- detection
    def detect(self, image_rgb: np.ndarray) -> Dict[str, Any]:
        """Detect faces in an RGB frame.

        Returns
        -------
        dict
            ``{"faces": list[FaceLandmarks], "n_faces": int, "error": str | None}``.
            Detection failures are reported through ``error`` instead of raising.
        """
        result: Dict[str, Any] = {"faces": [], "n_faces": 0, "error": None}

        if self._mesh is None:
            result["error"] = "detector closed"
            return result
        if image_rgb is None or image_rgb.size == 0:
            result["error"] = "empty image"
            return result

        try:
            outputs = self._mesh.process(np.ascontiguousarray(image_rgb))
        except Exception as exc:  # noqa: BLE001 - never kill the caller's loop
            result["error"] = f"facemesh failure: {exc}"
            return result

        multi = list(outputs.multi_face_landmarks or [])
        result["n_faces"] = len(multi)
        if not multi:
            result["error"] = "no face detected"
            return result

        height, width = image_rgb.shape[:2]
        faces: List[FaceLandmarks] = []
        for face in multi:
            landmarks_px = np.array(
                [(int(round(lm.x * width)), int(round(lm.y * height))) for lm in face.landmark],
                dtype=np.int32,
            )
            landmarks_norm = np.array([(lm.x, lm.y, lm.z) for lm in face.landmark], dtype=float)
            faces.append(FaceLandmarks(landmarks_px=landmarks_px, landmarks_norm=landmarks_norm))

        result["faces"] = faces
        return result

    @staticmethod
    def find_largest(faces: Sequence[FaceLandmarks]) -> Optional[FaceLandmarks]:
        """Return the detected face with the largest bounding box."""
        if not faces:
            return None
        return max(faces, key=lambda face: face.bbox_area)

    # ------------------------------------------------------------- life cycle
    def close(self) -> None:
        """Release the underlying MediaPipe graph."""
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None

    @property
    def closed(self) -> bool:
        """``True`` once :meth:`close` has been called."""
        return self._mesh is None

    def __enter__(self) -> "FaceMeshDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
