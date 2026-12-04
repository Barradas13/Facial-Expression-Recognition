"""Real-time and single-image facial expression recognizer wrapper.

Example usage:
    import cv2
    from fer_recognizer import FERModel

    model = FERModel()  # or FERModel(smooth_window=5, label_map={"smile": "happy"})
    img = cv2.imread("path/to/face.jpg")
    label = model.recognize(img)  # returns "smile" / "neutral" / "sad" (or None if no face)
"""

from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, Optional

import cv2
import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
OBTAIN_DIR = MODEL_DIR.parent / "Obtain"
if str(OBTAIN_DIR) not in sys.path:
    sys.path.insert(0, str(OBTAIN_DIR))

from Obtainer import Face, Geometric  # noqa: E402

DEFAULT_ARTIFACT = MODEL_DIR.parent / "models" / "fer_2stage.joblib"


class FERModel:
    """Two-stage hierarchical facial expression recognizer for images and webcam streams."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        static_image_mode: bool = False,
        smooth_window: int = 1,
        label_map: Optional[Dict[str, str]] = None,
    ) -> None:
        artifact = Path(model_path) if model_path is not None else DEFAULT_ARTIFACT
        bundle = joblib.load(artifact)

        self.stage1 = bundle["stage1"]
        self.stage2 = bundle["stage2"]
        self.feature_cols = list(bundle["feature_cols"])
        self.label_map = label_map or {}
        self.smooth_window = max(1, int(smooth_window))
        self._prob_history: Deque[np.ndarray] = deque(maxlen=self.smooth_window)

        self._s1_smile_idx = list(self.stage1.classes_).index(1)
        s2_classes = list(self.stage2.classes_)
        self._s2_sad_idx = s2_classes.index("sad")
        self._s2_neut_idx = s2_classes.index("neutral")
        self._class_names = ("neutral", "sad", "smile")

        self.face_mesh = Face.initMesh(
            staticImg=static_image_mode,
            maxFaces=1,
            refineLandmarks=True,
            minDetectionConfidence=0.5,
            minTrackingConfidence=0.5,
        )

    def _predict_probs(self, feat_vec: np.ndarray) -> np.ndarray:
        p_s1 = self.stage1.predict_proba(feat_vec)[0]
        p_smile = float(p_s1[self._s1_smile_idx])
        p_non_smile = 1.0 - p_smile

        p_s2 = self.stage2.predict_proba(feat_vec)[0]
        p_neut = p_non_smile * float(p_s2[self._s2_neut_idx])
        p_sad = p_non_smile * float(p_s2[self._s2_sad_idx])
        return np.array([p_neut, p_sad, p_smile], dtype=float)

    def recognize_with_details(self, image: np.ndarray, bgr: bool = True) -> Dict[str, Any]:
        """Run FaceMesh + 2-stage classification and return label, probabilities, and landmarks."""
        if image is None or image.size == 0:
            return {"label": None, "probabilities": None, "face_found": False, "landmarks_px": None}

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if bgr else image
        lm_res = Face.extractLandmarks(image_rgb, self.face_mesh)
        if not lm_res["face_found"]:
            self._prob_history.clear()
            return {"label": None, "probabilities": None, "face_found": False, "landmarks_px": None}

        geom = Geometric.computeGeom(lm_res["landmarks_px"])
        vec = np.array([[geom.get(col, 0.0) for col in self.feature_cols]], dtype=float)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

        probs = self._predict_probs(vec)
        if self.smooth_window > 1:
            self._prob_history.append(probs)
            probs = np.mean(self._prob_history, axis=0)

        raw_label = self._class_names[int(np.argmax(probs))]
        label = self.label_map.get(raw_label, raw_label)
        prob_dict = {
            self.label_map.get(name, name): float(prob)
            for name, prob in zip(self._class_names, probs)
        }
        return {
            "label": label,
            "probabilities": prob_dict,
            "face_found": True,
            "landmarks_px": lm_res["landmarks_px"],
        }

    def recognize(self, image: np.ndarray, bgr: bool = True) -> Optional[str]:
        """Predict expression label ('smile', 'neutral', or 'sad') for a single frame/image."""
        return self.recognize_with_details(image, bgr=bgr)["label"]

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None

    def __enter__(self) -> "FERModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
