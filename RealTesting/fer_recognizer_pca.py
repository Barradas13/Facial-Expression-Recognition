"""Real-time and single-image facial expression recognizer for Combined PCA models."""

from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, Optional, Sequence

import cv2
import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "Model"
OBTAIN_DIR = ROOT_DIR / "Obtain"
for path in (MODEL_DIR, OBTAIN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from Obtainer import Face, Geometric  # noqa: E402

BEST_DIR = ROOT_DIR / "models" / "best"
MODEL_PRESETS: Dict[str, Path] = {
    "top1": BEST_DIR / "top1_Combined_2stage_PCA_k60_SVC.joblib",
    "top2": BEST_DIR / "top2_Combined_PCA_k60_SVC.joblib",
    "top3": BEST_DIR / "top3_Combined_PCA_k100_SVC.joblib",
}


def _align_478_interleaved(landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
    """Center, roll-align, and scale 478 landmarks by outer eye corners in interleaved order."""
    pts = np.asarray(landmarks_px[:478], dtype=float)[:, :2]
    cx = (pts[33, 0] + pts[263, 0]) / 2.0
    cy = (pts[33, 1] + pts[263, 1]) / 2.0
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy
    dx = x[263] - x[33]
    dy = y[263] - y[33]
    d = float(np.hypot(dx, dy)) or 1.0
    cos, sin = dx / d, dy / d
    x_rot = (x * cos + y * sin) / d
    y_rot = (-x * sin + y * cos) / d
    return np.column_stack([x_rot, y_rot]).reshape(1, -1)


class FERPCAModel:
    """Facial expression recognizer for Combined PCA + geometric SVC bundles."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        model_name: str = "top1",
        static_image_mode: bool = False,
        smooth_window: int = 1,
        label_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """Load the model bundle, preprocessing transforms, and MediaPipe FaceMesh."""
        if model_path is not None:
            artifact = Path(model_path)
        elif model_name in MODEL_PRESETS:
            artifact = MODEL_PRESETS[model_name]
        else:
            raise ValueError(f"Unknown model_name {model_name!r}; choose from {list(MODEL_PRESETS)}")

        bundle = joblib.load(artifact)
        self.mode = bundle["mode"]
        self.scaler_lm = bundle["scaler_lm"]
        self.scaler_geo = bundle["scaler_geo"]
        self.pca_result = bundle["pca_result"]
        self.geo_feature_cols = list(bundle["geo_feature_cols"])
        self._class_names = tuple(bundle["classes"])
        self.label_map = label_map or {}
        self.smooth_window = max(1, int(smooth_window))
        self._prob_history: Deque[np.ndarray] = deque(maxlen=self.smooth_window)

        if self.mode == "2stage":
            self.stage1 = bundle["stage1"]
            self.stage2 = bundle["stage2"]
            self._s1_smile_idx = list(self.stage1.classes_).index(1)
            s2_classes = list(self.stage2.classes_)
            self._s2_neut_idx = s2_classes.index("neutral")
            self._s2_sad_idx = s2_classes.index("sad")
        else:
            self.model = bundle["model"]

        self.face_mesh = Face.initMesh(
            staticImg=static_image_mode,
            maxFaces=1,
            refineLandmarks=True,
            minDetectionConfidence=0.5,
            minTrackingConfidence=0.5,
        )

    def _build_features(self, geom: Dict[str, float], landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
        """Build the variance-balanced PCA landmark + geometric feature vector."""
        lm_aligned = _align_478_interleaved(landmarks_px)
        pc = self.pca_result.transform(self.scaler_lm.transform(lm_aligned))

        g_vec = np.array([[geom.get(col, 0.0) for col in self.geo_feature_cols]], dtype=float)
        g_vec = np.nan_to_num(g_vec, nan=0.0, posinf=0.0, neginf=0.0)
        g_s = self.scaler_geo.transform(g_vec)
        return np.hstack([pc / np.sqrt(pc.shape[1]), g_s / np.sqrt(g_s.shape[1])])

    def _predict_probs(self, feat: np.ndarray) -> np.ndarray:
        """Compute class probabilities for either 2-stage or single-stage models."""
        if self.mode == "2stage":
            p_s1 = self.stage1.predict_proba(feat)[0]
            p_smile = float(p_s1[self._s1_smile_idx])
            p_non_smile = 1.0 - p_smile
            p_s2 = self.stage2.predict_proba(feat)[0]
            p_neut = p_non_smile * float(p_s2[self._s2_neut_idx])
            p_sad = p_non_smile * float(p_s2[self._s2_sad_idx])
            return np.array([p_neut, p_sad, p_smile], dtype=float)

        pred = self.model.predict(feat)[0]
        probs = np.zeros(len(self._class_names), dtype=float)
        probs[self._class_names.index(pred)] = 1.0
        return probs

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
        feat = self._build_features(geom, lm_res["landmarks_px"])
        probs = self._predict_probs(feat)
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
        """Release the underlying MediaPipe FaceMesh resource."""
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None

    def __enter__(self) -> "FERPCAModel":
        """Enter the context manager and return this recognizer instance."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context manager and release FaceMesh resources."""
        self.close()
