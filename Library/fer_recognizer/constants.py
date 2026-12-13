"""Landmark indices, feature order and package-wide constants.

The landmark indices mirror ``Obtain/Config.py`` in the research repository and
must never change: every exported model was trained on the feature definitions
and ordering encoded here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

__all__ = [
    "ARTIFACTS_DIR",
    "CLASS_NAMES",
    "DEFAULT_MODEL",
    "EYE_LEFT",
    "EYE_LEFT_IDXS",
    "EYE_RIGHT",
    "EYE_RIGHT_IDXS",
    "ALL_EYE_IDXS",
    "GEOMETRIC_FEATURE_ORDER",
    "LANDMARK_COUNT",
    "LANDMARK_COUNT_WITH_IRIS",
    "MAX_USED_INDEX",
]

# Directory that ships the trained model bundles inside the wheel.
ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"

#: Default preset used when the user does not pick a model.
DEFAULT_MODEL: str = "overall_best"

#: Expression classes produced by the exported models.
CLASS_NAMES: Tuple[str, ...] = ("smile", "neutral", "sad")

#: FaceMesh landmarks without the 10 iris points (``refine_landmarks=False``).
LANDMARK_COUNT: int = 468
#: FaceMesh landmarks including the 10 iris points (``refine_landmarks=True``).
LANDMARK_COUNT_WITH_IRIS: int = 478

# ---------------------------------------------------------------------------
# 6-point Eye Aspect Ratio rings. Correspondence with the dlib 68-point model:
#   right eye: dlib 36,37,38,39,40,41  ->  FaceMesh 33,160,158,133,153,144
#   left  eye: dlib 42,43,44,45,46,47  ->  FaceMesh 362,385,387,263,373,380
# Naming is anatomical: the subject's right eye appears image-left.
# ---------------------------------------------------------------------------
EYE_RIGHT: Dict[str, int] = {"p1": 33, "p2": 160, "p3": 158, "p4": 133, "p5": 153, "p6": 144}
EYE_LEFT: Dict[str, int] = {"p1": 362, "p2": 385, "p3": 387, "p4": 263, "p5": 373, "p6": 380}
EYE_RIGHT_IDXS: Tuple[int, ...] = tuple(EYE_RIGHT.values())
EYE_LEFT_IDXS: Tuple[int, ...] = tuple(EYE_LEFT.values())
ALL_EYE_IDXS: Tuple[int, ...] = EYE_RIGHT_IDXS + EYE_LEFT_IDXS

MOUTH_CORNER_RIGHT = 61    # image-left corner
MOUTH_CORNER_LEFT = 291    # image-right corner
LIP_UPPER_INNER = 13
LIP_LOWER_INNER = 14
LIP_UPPER_OUTER = 0
LIP_LOWER_OUTER = 17

NOSE_TIP = 1
CHIN_BOTTOM = 152
FOREHEAD_TOP = 10
FACE_SIDE_RIGHT = 234      # image-left face-oval boundary
FACE_SIDE_LEFT = 454       # image-right face-oval boundary

BROW_RIGHT = 105           # mid upper-brow point, subject's right
BROW_LEFT = 334            # mid upper-brow point, subject's left
BROW_INNER_RIGHT = 107
BROW_INNER_LEFT = 336
BROW_OUTER_RIGHT = 70
BROW_OUTER_LEFT = 300

EYE_RIGHT_OUTER = 33
EYE_RIGHT_INNER = 133
EYE_LEFT_INNER = 362
EYE_LEFT_OUTER = 263

NOSE_SUBNASALE = 2
NOSTRIL_RIGHT = 98
NOSTRIL_LEFT = 327

IRIS_RIGHT_CENTER = 468    # present only when refine_landmarks=True
IRIS_LEFT_CENTER = 473

#: Highest landmark index referenced by any geometric feature (bounds check).
MAX_USED_INDEX = max(
    *EYE_RIGHT_IDXS,
    *EYE_LEFT_IDXS,
    MOUTH_CORNER_RIGHT,
    MOUTH_CORNER_LEFT,
    LIP_UPPER_INNER,
    LIP_LOWER_INNER,
    LIP_UPPER_OUTER,
    LIP_LOWER_OUTER,
    NOSE_TIP,
    NOSE_SUBNASALE,
    NOSTRIL_RIGHT,
    NOSTRIL_LEFT,
    CHIN_BOTTOM,
    FOREHEAD_TOP,
    FACE_SIDE_RIGHT,
    FACE_SIDE_LEFT,
    BROW_RIGHT,
    BROW_LEFT,
    BROW_INNER_RIGHT,
    BROW_INNER_LEFT,
    BROW_OUTER_RIGHT,
    BROW_OUTER_LEFT,
    EYE_RIGHT_OUTER,
    EYE_RIGHT_INNER,
    EYE_LEFT_INNER,
    EYE_LEFT_OUTER,
)

#: Canonical order of the 22 geometric features (``Obtain/Config.py`` schema).
GEOMETRIC_FEATURE_ORDER: Tuple[str, ...] = (
    "ear_left",
    "ear_right",
    "mar",
    "mouth_width",
    "mouth_height",
    "brow_eye_distance_left",
    "brow_eye_distance_right",
    "mouth_curvature",
    "nose_to_mouth_corner_left",
    "nose_to_mouth_corner_right",
    "face_width",
    "face_height",
    "ear_asym",
    "eye_to_mouth_corner_rot",
    "mouth_corner_asym_rot",
    "inner_brow_eye_rot",
    "brow_slope_rot",
    "mouth_curvature_iod_rot",
    "mouth_corner_vs_lower_lip_rot",
    "nostril_width",
    "upper_lip_to_nose_rot",
    "inner_brow_dist",
)
