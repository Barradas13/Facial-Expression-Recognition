
from typing import Dict, Tuple

# ============================================================
# WEBCAM CONFIGURATION
# ============================================================

WEBCAM_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

WINDOW_NAME = "Facial Expression Recognition"

EXIT_KEY = "q"


# ============================================================
# MEDIAPIPE FACEMESH CONFIGURATION
# ============================================================

STATIC_IMAGE_MODE = False
MAX_NUM_FACES = 10
REFINE_LANDMARKS = True

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5


# ============================================================
# FACIAL EXPRESSION CLASSES
# ============================================================

CLASS_NAMES: Tuple[str, ...] = (
    "smile",
    "neutral",
    "sad",
)

DISPLAY_NAMES: Dict[str, str] = {
    "smile": "Happy",
    "neutral": "Neutral",
    "sad": "Sad",
}


# ============================================================
# GEOMETRIC FEATURE CONFIGURATION
# ============================================================

# Feature order MUST match the order used during model training.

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
)


# ============================================================
# FACEMESH LANDMARK INDICES
# ============================================================

# Subject's right eye (appears on image-left).

EYE_RIGHT: Dict[str, int] = {
    "p1": 33,
    "p2": 160,
    "p3": 158,
    "p4": 133,
    "p5": 153,
    "p6": 144,
}

# Subject's left eye (appears on image-right).

EYE_LEFT: Dict[str, int] = {
    "p1": 362,
    "p2": 385,
    "p3": 387,
    "p4": 263,
    "p5": 373,
    "p6": 380,
}

EYE_RIGHT_IDXS = tuple(EYE_RIGHT.values())
EYE_LEFT_IDXS = tuple(EYE_LEFT.values())


# Mouth landmarks.

MOUTH_CORNER_RIGHT = 61
MOUTH_CORNER_LEFT = 291

LIP_UPPER_INNER = 13
LIP_LOWER_INNER = 14


# Nose and face landmarks.

NOSE_TIP = 1

CHIN_BOTTOM = 152
FOREHEAD_TOP = 10

FACE_SIDE_RIGHT = 234
FACE_SIDE_LEFT = 454


# Eyebrow landmarks.

BROW_RIGHT = 105
BROW_LEFT = 334


# ============================================================
# LANDMARK VALIDATION
# ============================================================

MAX_USED_INDEX = max(
    *EYE_RIGHT_IDXS,
    *EYE_LEFT_IDXS,
    MOUTH_CORNER_RIGHT,
    MOUTH_CORNER_LEFT,
    LIP_UPPER_INNER,
    LIP_LOWER_INNER,
    NOSE_TIP,
    CHIN_BOTTOM,
    FOREHEAD_TOP,
    FACE_SIDE_RIGHT,
    FACE_SIDE_LEFT,
    BROW_RIGHT,
    BROW_LEFT,
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_PATH = "./models/randomforest_model.pkl"


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

FONT_SCALE = 1.0
FONT_THICKNESS = 2

FACE_DETECTED_COLOR = (0, 255, 0)
NO_FACE_COLOR = (0, 0, 255)
