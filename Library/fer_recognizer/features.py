"""Geometric feature extraction and landmark alignment.

Everything in this module reproduces, step by step, the preprocessing used while
training the exported models (``Obtain/Obtainer.py`` and ``Model/`` scripts).
Changing any formula or index here would silently break inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from . import constants as C

__all__ = [
    "FeatureVector",
    "align_landmarks",
    "compute_geometric_features",
    "distance",
    "eye_aspect_ratio",
    "normalize_landmarks",
]


def distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Euclidean distance between two ``(x, y)`` points."""
    return float(math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1])))


def eye_aspect_ratio(points: Sequence[Sequence[float]], eye: Mapping[str, int]) -> float:
    """Eye openness ratio ``(|p2,p6| + |p3,p5|) / (2 * |p1,p4|)``.

    Returns ``nan`` when the horizontal eye distance degenerates to zero.
    """
    p1, p2, p3, p4, p5, p6 = (points[eye[k]] for k in ("p1", "p2", "p3", "p4", "p5", "p6"))
    vertical = distance(p2, p6) + distance(p3, p5)
    horizontal = distance(p1, p4)
    if horizontal <= 0:
        return float("nan")
    return vertical / (2.0 * horizontal)


def compute_geometric_features(landmarks_px: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Compute the 22 geometric features (plus ``iod_px``) from FaceMesh landmarks.

    Parameters
    ----------
    landmarks_px:
        Pixel-space FaceMesh landmarks, either ``(478, 2)``/``(478, 3)`` (iris
        included) or ``(468, 2)``. Only ``x`` and ``y`` are used.

    Returns
    -------
    dict
        Mapping with the keys of
        :data:`fer_recognizer.constants.GEOMETRIC_FEATURE_ORDER` plus ``iod_px``.
        Features that cannot be computed are ``nan``.

    Raises
    ------
    ValueError
        If fewer than :data:`fer_recognizer.constants.MAX_USED_INDEX` + 1
        landmarks are supplied.
    """
    pts = [(float(p[0]), float(p[1])) for p in landmarks_px]

    if len(pts) <= C.MAX_USED_INDEX:
        raise ValueError(
            f"expected >= {C.MAX_USED_INDEX + 1} FaceMesh landmarks, got {len(pts)}"
        )

    eye_right_center = np.mean([pts[i] for i in C.EYE_RIGHT_IDXS], axis=0)
    eye_left_center = np.mean([pts[i] for i in C.EYE_LEFT_IDXS], axis=0)
    iod = float(np.linalg.norm(eye_left_center - eye_right_center))

    def by_iod(value: float) -> float:
        return value / iod if iod > 0 else float("nan")

    corner_right, corner_left = pts[C.MOUTH_CORNER_RIGHT], pts[C.MOUTH_CORNER_LEFT]
    mouth_width = distance(corner_right, corner_left)
    mouth_height = distance(pts[C.LIP_UPPER_INNER], pts[C.LIP_LOWER_INNER])

    lip_center_y = (pts[C.LIP_UPPER_INNER][1] + pts[C.LIP_LOWER_INNER][1]) / 2.0
    corners_mean_y = (corner_right[1] + corner_left[1]) / 2.0
    mouth_curvature = (
        (corners_mean_y - lip_center_y) / mouth_width if mouth_width > 0 else float("nan")
    )

    ear_left = eye_aspect_ratio(pts, C.EYE_LEFT)
    ear_right = eye_aspect_ratio(pts, C.EYE_RIGHT)
    ear_asym = abs(ear_left - ear_right)

    # Eye-line roll alignment in IOD units for pose-robust vertical differences.
    if iod > 0:
        pts_arr = np.asarray(pts, dtype=float)
        origin = (eye_right_center + eye_left_center) / 2.0
        eye_vec = eye_left_center - eye_right_center
        angle = math.atan2(eye_vec[1], eye_vec[0])
        cos_a, sin_a = math.cos(-angle), math.sin(-angle)
        centered = pts_arr - origin
        rot_x = centered[:, 0] * cos_a - centered[:, 1] * sin_a
        rot_y = centered[:, 0] * sin_a + centered[:, 1] * cos_a
        pts_rot = np.column_stack([rot_x, rot_y]) / iod

        ry = pts_rot[:, 1]
        mouth_corner_asym_rot = float(
            abs(ry[C.MOUTH_CORNER_RIGHT] - ry[C.MOUTH_CORNER_LEFT])
        )
        inner_brow_eye_rot = float(
            0.5
            * (
                (ry[C.EYE_RIGHT_INNER] - ry[C.BROW_INNER_RIGHT])
                + (ry[C.EYE_LEFT_INNER] - ry[C.BROW_INNER_LEFT])
            )
        )
        brow_slope_rot = float(
            0.5
            * (
                (ry[C.BROW_OUTER_RIGHT] - ry[C.BROW_INNER_RIGHT])
                + (ry[C.BROW_OUTER_LEFT] - ry[C.BROW_INNER_LEFT])
            )
        )
        rot_corners_mean_y = 0.5 * (ry[C.MOUTH_CORNER_RIGHT] + ry[C.MOUTH_CORNER_LEFT])
        rot_lip_center_y = 0.5 * (ry[C.LIP_UPPER_INNER] + ry[C.LIP_LOWER_INNER])
        mouth_curvature_iod_rot = float(rot_corners_mean_y - rot_lip_center_y)
        mouth_corner_vs_lower_lip_rot = float(rot_corners_mean_y - ry[C.LIP_LOWER_OUTER])
        upper_lip_to_nose_rot = float(ry[C.LIP_UPPER_OUTER] - ry[C.NOSE_SUBNASALE])
    else:
        mouth_corner_asym_rot = float("nan")
        inner_brow_eye_rot = float("nan")
        brow_slope_rot = float("nan")
        mouth_curvature_iod_rot = float("nan")
        mouth_corner_vs_lower_lip_rot = float("nan")
        upper_lip_to_nose_rot = float("nan")

    eye_to_mouth_corner_rot = by_iod(
        0.5
        * (
            distance(pts[C.EYE_RIGHT_OUTER], corner_right)
            + distance(pts[C.EYE_LEFT_OUTER], corner_left)
        )
    )
    nostril_width = by_iod(distance(pts[C.NOSTRIL_RIGHT], pts[C.NOSTRIL_LEFT]))
    inner_brow_dist = by_iod(distance(pts[C.BROW_INNER_RIGHT], pts[C.BROW_INNER_LEFT]))

    return {
        "iod_px": iod,
        "ear_left": ear_left,
        "ear_right": ear_right,
        "mar": mouth_height / mouth_width if mouth_width > 0 else float("nan"),
        "mouth_width": by_iod(mouth_width),
        "mouth_height": by_iod(mouth_height),
        "brow_eye_distance_left": by_iod(distance(pts[C.BROW_LEFT], eye_left_center)),
        "brow_eye_distance_right": by_iod(distance(pts[C.BROW_RIGHT], eye_right_center)),
        "mouth_curvature": mouth_curvature,
        "nose_to_mouth_corner_left": by_iod(distance(pts[C.NOSE_TIP], corner_left)),
        "nose_to_mouth_corner_right": by_iod(distance(pts[C.NOSE_TIP], corner_right)),
        "face_width": by_iod(distance(pts[C.FACE_SIDE_RIGHT], pts[C.FACE_SIDE_LEFT])),
        "face_height": by_iod(distance(pts[C.FOREHEAD_TOP], pts[C.CHIN_BOTTOM])),
        "ear_asym": ear_asym,
        "eye_to_mouth_corner_rot": eye_to_mouth_corner_rot,
        "mouth_corner_asym_rot": mouth_corner_asym_rot,
        "inner_brow_eye_rot": inner_brow_eye_rot,
        "brow_slope_rot": brow_slope_rot,
        "mouth_curvature_iod_rot": mouth_curvature_iod_rot,
        "mouth_corner_vs_lower_lip_rot": mouth_corner_vs_lower_lip_rot,
        "nostril_width": nostril_width,
        "upper_lip_to_nose_rot": upper_lip_to_nose_rot,
        "inner_brow_dist": inner_brow_dist,
    }


def align_landmarks(
    landmarks_px: Sequence[Sequence[float]],
    n_landmarks: int = C.LANDMARK_COUNT,
    interleaved: bool = False,
) -> np.ndarray:
    """Center, roll-align and scale landmarks using the outer eye corners (33, 263).

    Parameters
    ----------
    landmarks_px:
        Pixel-space FaceMesh landmarks.
    n_landmarks:
        How many landmarks to use (``468`` for the overall-best model, ``478``
        for the ``models/best`` bundles that include the iris points).
    interleaved:
        ``False`` returns ``[x_0, ..., x_n, y_0, ..., y_n]`` (936/956 dims),
        ``True`` returns ``[x_0, y_0, x_1, y_1, ...]``.

    Returns
    -------
    numpy.ndarray
        Row vector of shape ``(1, 2 * n_landmarks)`` ready for the landmark
        ``StandardScaler``/``PCA`` stored in the model bundles.
    """
    pts = np.asarray(landmarks_px, dtype=float)[:n_landmarks, :2]
    if pts.shape[0] < n_landmarks:
        raise ValueError(
            f"expected at least {n_landmarks} landmarks for alignment, got {pts.shape[0]}"
        )

    cx = (pts[33, 0] + pts[263, 0]) / 2.0
    cy = (pts[33, 1] + pts[263, 1]) / 2.0
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy

    dx, dy = x[263] - x[33], y[263] - y[33]
    d = float(np.hypot(dx, dy)) or 1.0
    cos, sin = dx / d, dy / d

    x_rot = (x * cos + y * sin) / d
    y_rot = (-x * sin + y * cos) / d

    if interleaved:
        return np.column_stack([x_rot, y_rot]).reshape(1, -1)
    return np.concatenate([x_rot, y_rot])[None, :]


def normalize_landmarks(
    landmarks: Sequence[Sequence[float]],
    return_z: bool = False,
    z_values: Optional[Sequence[float]] = None,
) -> Optional[np.ndarray]:
    """Translate landmarks to the mid-eyes point and divide them by the IOD.

    Mirrors ``Obtain/Obtainer.py::Landmark.normalize``. Returns ``None`` when the
    inter-ocular distance is zero (degenerate face).
    """
    arr = np.asarray(landmarks, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError("landmarks must be an (N, 2) or (N, 3) array-like with N > 0")

    xy = arr[:, :2]
    origin = xy[list(C.ALL_EYE_IDXS)].mean(axis=0)
    eye_right_center = xy[list(C.EYE_RIGHT_IDXS)].mean(axis=0)
    eye_left_center = xy[list(C.EYE_LEFT_IDXS)].mean(axis=0)
    scale = float(np.linalg.norm(eye_left_center - eye_right_center))

    if scale <= 0:
        return None

    normalized = (xy - origin) / scale
    if return_z:
        if arr.shape[1] >= 3:
            z = arr[:, 2]
        elif z_values is not None:
            z = np.asarray(z_values, dtype=float)
        else:
            raise ValueError("return_z=True requires (N, 3) landmarks or explicit z_values")
        if z.shape[0] != arr.shape[0]:
            raise ValueError("z_values length does not match the number of landmarks")
        normalized = np.column_stack([normalized, (z - z.mean()) / scale])

    return normalized


@dataclass
class FeatureVector:
    """Preprocessed model input: geometric features + roll-aligned landmarks.

    The exported models consume *both* representations (the geometric feature
    dict and the raw landmarks used for PCA), so a single flat vector is not
    enough to describe the input. :meth:`fer_recognizer.FER._extract_features`
    returns this object and :meth:`fer_recognizer.FER._preprocess_features`
    cleans it (``nan``/``inf`` -> ``0.0``).
    """

    geometry: Dict[str, float]
    landmarks_px: np.ndarray

    def as_vector(self, columns: Sequence[str]) -> np.ndarray:
        """Return the ``(1, len(columns))`` geometric vector for ``columns``."""
        vec = np.array([[self.geometry.get(col, 0.0) for col in columns]], dtype=float)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def clean(self) -> "FeatureVector":
        """Return a copy with ``nan``/``inf`` values replaced by ``0.0``."""
        geometry = {
            key: (float(value) if math.isfinite(float(value)) else 0.0)
            for key, value in self.geometry.items()
        }
        landmarks = np.nan_to_num(
            np.asarray(self.landmarks_px, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
        )
        return FeatureVector(geometry=geometry, landmarks_px=landmarks)
