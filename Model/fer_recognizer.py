"""Real-time and single-image facial expression recognizer wrapper.

Supports two exported models:
    - "Overall best"   (Model/artifacts/overall_best.joblib): 19 pruned geom + PCA(90) landmarks + SVC
    - "Best geometric" (Model/artifacts/fer_2stage.joblib):   22 geom + 2-Stage Soft MLP (128, 64)

Example usage:
    import cv2
    from fer_recognizer import FERModel

    model = FERModel(model_name="overall_best")  # or "best_geometric"
    img = cv2.imread("path/to/face.jpg")
    label = model.recognize(img)  # returns "smile" / "neutral" / "sad" (or None if no face)
"""

from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, Optional, Sequence

import cv2
import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
OBTAIN_DIR = MODEL_DIR.parent / "Obtain"
if str(OBTAIN_DIR) not in sys.path:
    sys.path.insert(0, str(OBTAIN_DIR))

from Obtainer import Face, Geometric  # noqa: E402

MODEL_PRESETS = {
    "overall_best": MODEL_DIR.parent / "models" / "overall_best.joblib",
    "best_geometric": MODEL_DIR.parent / "models" / "fer_2stage.joblib",
}


def _align_468_single(landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
    """Center, roll-align, and scale 468 (x, y) landmarks using outer eye corners (33, 263)."""
    pts = np.asarray(landmarks_px[:468], dtype=float)[:, :2]
    cx, cy = (pts[33, 0] + pts[263, 0]) / 2.0, (pts[33, 1] + pts[263, 1]) / 2.0
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy
    dx, dy = x[263] - x[33], y[263] - y[33]
    d = float(np.hypot(dx, dy)) or 1.0
    cos, sin = dx / d, dy / d
    x_rot = (x * cos + y * sin) / d
    y_rot = (-x * sin + y * cos) / d
    return np.concatenate([x_rot, y_rot])[None, :]


class FERModel:
    """Facial expression recognizer for single images and real-time webcam streams."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        model_name: str = "overall_best",
        static_image_mode: bool = False,
        smooth_window: int = 1,
        label_map: Optional[Dict[str, str]] = None,
    ) -> None:
        if model_path is not None:
            artifact = Path(model_path)
        elif model_name in MODEL_PRESETS:
            artifact = MODEL_PRESETS[model_name]
        else:
            raise ValueError(f"Unknown model_name {model_name!r}; choose from {list(MODEL_PRESETS)}")

        bundle = joblib.load(artifact)
        self.mode = bundle.get("mode", "best_geometric")
        self.model_label = bundle.get("model_label", model_name)
        self.label_map = label_map or {}
        self.smooth_window = max(1, int(smooth_window))
        self._prob_history: Deque[np.ndarray] = deque(maxlen=self.smooth_window)

        if self.mode == "overall_best":
            self.geom_cols = list(bundle["geom_cols"])
            self.sc_geom = bundle["sc_geom"]
            self.sc_lm = bundle["sc_lm"]
            self.pca = bundle["pca"]
            self.sc_comb = bundle["sc_comb"]
            self.svc = bundle["svc"]
            self._class_names = tuple(bundle["classes"])
        else:
            self.scaler = bundle.get("scaler")
            self.stage1 = bundle["stage1"]
            self.stage2 = bundle["stage2"]
            self.feature_cols = list(bundle["feature_cols"])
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

    def _predict_probs(self, geom: Dict[str, float], landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
        if self.mode == "overall_best":
            g_vec = np.array([[geom.get(col, 0.0) for col in self.geom_cols]], dtype=float)
            g_vec = np.nan_to_num(g_vec, nan=0.0, posinf=0.0, neginf=0.0)
            lm_vec = _align_468_single(landmarks_px)
            x_comb = np.hstack([
                self.sc_geom.transform(g_vec),
                self.pca.transform(self.sc_lm.transform(lm_vec)),
            ])
            return self.svc.predict_proba(self.sc_comb.transform(x_comb))[0]

        vec = np.array([[geom.get(col, 0.0) for col in self.feature_cols]], dtype=float)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        x_in = self.scaler.transform(vec) if self.scaler is not None else vec
        p_s1 = self.stage1.predict_proba(x_in)[0]
        p_smile = float(p_s1[self._s1_smile_idx])
        p_non_smile = 1.0 - p_smile

        p_s2 = self.stage2.predict_proba(x_in)[0]
        p_neut = p_non_smile * float(p_s2[self._s2_neut_idx])
        p_sad = p_non_smile * float(p_s2[self._s2_sad_idx])
        return np.array([p_neut, p_sad, p_smile], dtype=float)

    def recognize_with_details(self, image: np.ndarray, bgr: bool = True) -> Dict[str, Any]:
        """Run FaceMesh + classification and return label, probabilities, and landmarks."""
        if image is None or image.size == 0:
            return {"label": None, "probabilities": None, "face_found": False, "landmarks_px": None}

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if bgr else image
        lm_res = Face.extractLandmarks(image_rgb, self.face_mesh)
        if not lm_res["face_found"]:
            self._prob_history.clear()
            return {"label": None, "probabilities": None, "face_found": False, "landmarks_px": None}

        geom = Geometric.computeGeom(lm_res["landmarks_px"])
        probs = self._predict_probs(geom, lm_res["landmarks_px"])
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
