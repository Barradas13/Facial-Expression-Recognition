"""Model bundle loading and per-model preprocessing/inference.

A *backend* wraps one ``joblib`` artifact and knows how to turn
``(geometric features, landmarks)`` into class probabilities. All preprocessing
mirrors the training scripts in ``Model/`` and the wrapper in ``RealTesting/``.

Supported bundle kinds (auto-detected from the stored keys):

===================================  ==============================================
``overall_best``                     19 geom + PCA(90) 468 landmarks + SVC
``combined_2stage`` / ``combined_single``  478 landmarks PCA + 22 geom (models/best)
``geometric_2stage``                 22 geom + 2-Stage MLP (fer_2stage.joblib)
``geometric``                        12 geom + RandomForest (randomforest_model.pkl)
===================================  ==============================================
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np

from . import constants as C
from .features import align_landmarks

__all__ = ["BUNDLED_MODELS", "ModelBackend", "get_available_models", "resolve_model_path"]

#: Model presets shipped inside the wheel (``fer_recognizer/artifacts``).
BUNDLED_MODELS: Dict[str, Path] = {
    "overall_best": C.ARTIFACTS_DIR / "overall_best.joblib",
    "random_forest": C.ARTIFACTS_DIR / "randomforest_model.pkl",
}

#: Convenience aliases accepted by ``model_name``.
MODEL_ALIASES: Dict[str, str] = {
    "overall": "overall_best",
    "best": "overall_best",
    "rf": "random_forest",
    "randomforest": "random_forest",
}

#: Bundles that exist in the repository but are not bundled in the wheel.
_EXTERNAL_HINTS: Dict[str, str] = {
    "best_geometric": "models/fer_2stage.joblib (requires numpy>=2)",
    "top1": "models/best/top1_Combined_2stage_PCA_k60_SVC.joblib",
    "top2": "models/best/top2_Combined_PCA_k60_SVC.joblib",
    "top3": "models/best/top3_Combined_PCA_k100_SVC.joblib",
}


def get_available_models() -> List[str]:
    """Return the names of the model presets bundled with the package."""
    return sorted(BUNDLED_MODELS)


def resolve_model_path(
    model_name: Optional[str] = None, model_path: Optional[str | Path] = None
) -> Path:
    """Resolve ``model_name``/``model_path`` into an existing artifact path.

    ``model_path`` always wins. ``model_name`` accepts a bundled preset
    (see :func:`get_available_models`) or one of the aliases in
    :data:`MODEL_ALIASES`.
    """
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"model artifact not found: {path}")
        return path

    name = (model_name or C.DEFAULT_MODEL).strip()
    key = MODEL_ALIASES.get(name.lower(), name.lower())

    if key in BUNDLED_MODELS:
        path = BUNDLED_MODELS[key]
        if not path.is_file():  # pragma: no cover - broken installation
            raise FileNotFoundError(
                f"bundled model artifact missing: {path}. Reinstall fer-recognizer."
            )
        return path

    available = ", ".join(get_available_models())
    hint = _EXTERNAL_HINTS.get(key)
    detail = (
        f" '{key}' is shipped in the repository as {hint}; pass it explicitly with "
        f"FERModel(model_path=r'...\\{Path(hint.split(' ')[0]).name}')."
        if hint
        else ""
    )
    raise ValueError(
        f"Unknown model_name {model_name!r}. Bundled presets: {available}.{detail}"
    )


def _is_interleaved(columns: Sequence[Any]) -> bool:
    """``True`` when landmark columns are ordered ``x_0, y_0, x_1, y_1, ...``."""
    if len(columns) < 4:
        return False
    axes = [str(col).split("_")[0] for col in columns[:4]]
    return axes == ["x", "y", "x", "y"]


def _load_bundle(path: Path) -> Dict[str, Any]:
    """Load a ``joblib`` artifact, adding actionable context on failure."""
    added_pca_shim = False
    if "pca" not in sys.modules:
        try:
            from ._compat import pca as legacy_pca

            sys.modules["pca"] = legacy_pca
            added_pca_shim = True
        except Exception:  # noqa: BLE001 - shim is best effort
            added_pca_shim = False

    try:
        bundle = joblib.load(path)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Could not load '{path}': missing module {exc.name!r}. "
            "This artifact is not self-contained; use a bundle exported by the "
            "current repository (overall_best / random_forest / models/best)."
        ) from exc
    except ValueError as exc:
        if "BitGenerator" in str(exc) or "MT19937" in str(exc):
            raise RuntimeError(
                f"Could not load '{path}': the artifact was serialised with numpy>=2, "
                "but fer_recognizer requires numpy<2 (mediapipe==0.10.21). "
                "Re-export the model inside a numpy<2 environment."
            ) from exc
        raise RuntimeError(f"Could not load model artifact '{path}': {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - keep a single, clear error type
        raise RuntimeError(f"Could not load model artifact '{path}': {exc}") from exc
    finally:
        if added_pca_shim:
            sys.modules.pop("pca", None)

    if not isinstance(bundle, dict):
        raise ValueError(
            f"Unsupported model artifact '{path}': expected a dict bundle, "
            f"got {type(bundle).__name__}."
        )
    return bundle


class ModelBackend:
    """Loads one exported artifact and predicts class probabilities.

    Examples
    --------
    >>> backend = ModelBackend.from_preset("overall_best")
    >>> backend.classes
    ('neutral', 'sad', 'smile')
    """

    #: Class order produced by the hierarchical (2-stage) models.
    _HIER_CLASSES: Tuple[str, ...] = ("neutral", "sad", "smile")

    def __init__(self, bundle: Dict[str, Any], source: Optional[str | Path] = None) -> None:
        self._bundle = bundle
        self.source: Optional[Path] = Path(source) if source is not None else None
        self.kind = self._detect_kind(bundle)
        self.model_label = str(bundle.get("model_label", self.kind))
        self.geom_cols: List[str] = []
        self.classes: Tuple[str, ...] = C.CLASS_NAMES
        self.n_landmarks: int = C.LANDMARK_COUNT
        self.interleaved: bool = False
        self._setup()

    # ------------------------------------------------------------- factories
    @classmethod
    def from_path(cls, path: str | Path) -> "ModelBackend":
        """Load a backend from an arbitrary ``joblib``/``pickle`` artifact."""
        resolved = resolve_model_path(model_path=path)
        return cls(_load_bundle(resolved), source=resolved)

    @classmethod
    def from_preset(cls, model_name: str = C.DEFAULT_MODEL) -> "ModelBackend":
        """Load a bundled preset by name (see :func:`get_available_models`)."""
        resolved = resolve_model_path(model_name=model_name)
        return cls(_load_bundle(resolved), source=resolved)

    @classmethod
    def load(
        cls,
        model_name: Optional[str] = None,
        model_path: Optional[str | Path] = None,
    ) -> "ModelBackend":
        """Load ``model_path`` when given, otherwise the ``model_name`` preset."""
        resolved = resolve_model_path(model_name, model_path)
        return cls(_load_bundle(resolved), source=resolved)

    # ---------------------------------------------------------------- schema
    @staticmethod
    def _detect_kind(bundle: Mapping[str, Any]) -> str:
        keys = set(bundle)
        if {"sc_geom", "sc_lm", "pca", "sc_comb", "svc"} <= keys:
            return "overall_best"
        if {"scaler_lm", "scaler_geo", "pca_result"} <= keys:
            return "combined_2stage" if {"stage1", "stage2"} <= keys else "combined_single"
        if {"stage1", "stage2"} <= keys:
            return "geometric_2stage"
        if "model" in keys and "feature_cols" in keys:
            return "geometric"
        raise ValueError(
            "Unsupported model bundle. Recognised layouts: overall_best, "
            "combined_2stage/combined_single (scaler_lm + scaler_geo + pca_result), "
            "geometric_2stage (stage1 + stage2) and geometric (model + feature_cols)."
        )

    def _setup(self) -> None:
        bundle = self._bundle

        if self.kind == "overall_best":
            self.geom_cols = list(bundle["geom_cols"])
            self.sc_geom = bundle["sc_geom"]
            self.sc_lm = bundle["sc_lm"]
            self.pca = bundle["pca"]
            self.sc_comb = bundle["sc_comb"]
            self.svc = bundle["svc"]
            self.classes = tuple(bundle.get("classes", self.svc.classes_))
            self.n_landmarks = int(self.sc_lm.n_features_in_) // 2
            self.interleaved = False  # training stacked [x_0..x_n, y_0..y_n]
            return

        if self.kind in ("combined_2stage", "combined_single"):
            self.scaler_lm = bundle["scaler_lm"]
            self.scaler_geo = bundle["scaler_geo"]
            self.pca_result = bundle["pca_result"]
            self.geom_cols = list(bundle.get("geo_feature_cols") or [])
            lm_cols = bundle.get("lm_feature_cols")
            n_lm_features = getattr(self.scaler_lm, "n_features_in_", None)
            if lm_cols:
                self.n_landmarks = len(lm_cols) // 2
                self.interleaved = _is_interleaved(lm_cols)
            elif n_lm_features:
                self.n_landmarks = int(n_lm_features) // 2
                self.interleaved = self.n_landmarks == C.LANDMARK_COUNT_WITH_IRIS
            if self.kind == "combined_2stage":
                self.stage1 = bundle["stage1"]
                self.stage2 = bundle["stage2"]
                self._setup_stages()
                # _hierarchical() always emits (neutral, sad, smile) probabilities.
                self.classes = self._HIER_CLASSES
            else:
                self.model = bundle["model"]
                self.classes = tuple(bundle.get("classes", self.model.classes_))
            return

        if self.kind == "geometric_2stage":
            self.scaler = bundle.get("scaler")
            self.stage1 = bundle["stage1"]
            self.stage2 = bundle["stage2"]
            self.geom_cols = list(bundle["feature_cols"])
            self._setup_stages()
            self.classes = self._HIER_CLASSES
            return

        # kind == "geometric": flat classifier over geometric features only
        self.model = bundle["model"]
        self.geom_cols = list(bundle["feature_cols"])
        self.classes = tuple(getattr(self.model, "classes_", bundle.get("classes", C.CLASS_NAMES)))

    def _setup_stages(self) -> None:
        """Resolve the class-index layout of the two hierarchical stages."""
        s1_classes = list(self.stage1.classes_)
        self._s1_smile_idx = s1_classes.index(1) if 1 in s1_classes else len(s1_classes) - 1
        s2_classes = list(self.stage2.classes_)
        self._s2_neut_idx = s2_classes.index("neutral") if "neutral" in s2_classes else 0
        self._s2_sad_idx = s2_classes.index("sad") if "sad" in s2_classes else 1

    # ------------------------------------------------------------------ info
    def info(self) -> Dict[str, Any]:
        """Return metadata advertised by the bundle (label, kind, metrics...)."""
        info: Dict[str, Any] = {
            "model_label": self.model_label,
            "kind": self.kind,
            "classes": list(self.classes),
            "source": str(self.source) if self.source is not None else None,
            "n_landmarks": self.n_landmarks,
            "geometric_features": list(self.geom_cols),
        }
        for key in ("test_accuracy", "test_macro_f1", "mode", "feature_type"):
            if key in self._bundle:
                info[key] = self._bundle[key]
        metrics = self._bundle.get("metrics")
        if isinstance(metrics, Mapping):
            info["metrics"] = dict(metrics)
        return info

    # ---------------------------------------------------------- preprocessing
    def _geom_vector(self, geometry: Mapping[str, float]) -> np.ndarray:
        """Build the ``(1, len(geom_cols))`` vector expected by the scaler/model."""
        vec = np.array([[geometry.get(col, 0.0) for col in self.geom_cols]], dtype=float)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def _aligned_landmarks(self, landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
        return align_landmarks(landmarks_px, self.n_landmarks, interleaved=self.interleaved)

    def _align_probs(self, probs: np.ndarray, order: Sequence[str]) -> np.ndarray:
        """Reorder ``probs`` so they follow :attr:`classes`."""
        probs = np.asarray(probs, dtype=float)
        order = [str(label) for label in order]
        if tuple(order) == self.classes:
            return probs
        try:
            index = [order.index(label) for label in self.classes]
        except ValueError:  # pragma: no cover - inconsistent artifact
            return probs
        return probs[index]

    def _one_hot(self, prediction: Any) -> np.ndarray:
        """Wrap a hard prediction into a probability vector over :attr:`classes`."""
        labels = list(self.classes)
        try:
            index = labels.index(str(prediction))
        except ValueError:
            index = next(
                (i for i, label in enumerate(labels) if label == prediction), 0
            )
        probs = np.zeros(len(labels), dtype=float)
        probs[index] = 1.0
        return probs

    def _hierarchical(self, features: np.ndarray) -> np.ndarray:
        """Combine the smile/non-smile and sad/neutral stages into 3 probabilities."""
        p_s1 = self.stage1.predict_proba(features)[0]
        p_smile = float(p_s1[self._s1_smile_idx])
        p_non_smile = 1.0 - p_smile

        p_s2 = self.stage2.predict_proba(features)[0]
        p_neutral = p_non_smile * float(p_s2[self._s2_neut_idx])
        p_sad = p_non_smile * float(p_s2[self._s2_sad_idx])
        # Order matches :attr:`_HIER_CLASSES` == ("neutral", "sad", "smile").
        return np.array([p_neutral, p_sad, p_smile], dtype=float)

    # ------------------------------------------------------------ prediction
    def predict_proba(
        self,
        geometry: Mapping[str, float],
        landmarks_px: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Return class probabilities ordered like :attr:`classes`."""
        if self.kind == "overall_best":
            geom = self._geom_vector(geometry)
            lm = self._aligned_landmarks(landmarks_px)
            x_comb = np.hstack(
                [self.sc_geom.transform(geom), self.pca.transform(self.sc_lm.transform(lm))]
            )
            probs = self.svc.predict_proba(self.sc_comb.transform(x_comb))[0]
            return self._align_probs(probs, self.svc.classes_)

        if self.kind in ("combined_2stage", "combined_single"):
            lm = self._aligned_landmarks(landmarks_px)
            pc = self.pca_result.transform(self.scaler_lm.transform(lm))
            geom_scaled = self.scaler_geo.transform(self._geom_vector(geometry))
            features = np.hstack(
                [pc / np.sqrt(pc.shape[1]), geom_scaled / np.sqrt(geom_scaled.shape[1])]
            )
            if self.kind == "combined_2stage":
                return self._hierarchical(features)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                try:
                    probs = self.model.predict_proba(features)[0]
                except AttributeError:  # SVC trained without probability=True
                    probs = self._one_hot(self.model.predict(features)[0])
            return self._align_probs(probs, self.model.classes_)

        if self.kind == "geometric_2stage":
            geom = self._geom_vector(geometry)
            features_in = self.scaler.transform(geom) if self.scaler is not None else geom
            return self._hierarchical(features_in)

        geom = self._geom_vector(geometry)
        with warnings.catch_warnings():
            # RandomForest was fitted with a DataFrame; ndarray input is equivalent.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            try:
                probs = self.model.predict_proba(geom)[0]
            except AttributeError:  # pragma: no cover - classifiers without proba
                probs = self._one_hot(self.model.predict(geom)[0])
        return self._align_probs(probs, self.model.classes_)

    def predict(
        self,
        geometry: Mapping[str, float],
        landmarks_px: Sequence[Sequence[float]],
    ) -> str:
        """Return the most likely expression label."""
        probs = self.predict_proba(geometry, landmarks_px)
        return self.classes[int(np.argmax(probs))]

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"ModelBackend(kind={self.kind!r}, label={self.model_label!r}, "
            f"classes={self.classes!r})"
        )
