
import cv2
import mediapipe as mp
import math
import numpy as np
import pandas as pd
import joblib

from typing import Sequence, Dict, Any
import Config as cnf


# ============================================================
# FACE DETECTION
# ============================================================

class Face:
    """Detect faces and extract MediaPipe landmarks."""

    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=cnf.STATIC_IMAGE_MODE,
            max_num_faces=cnf.MAX_NUM_FACES,
            refine_landmarks=cnf.REFINE_LANDMARKS,
            min_detection_confidence=cnf.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cnf.MIN_TRACKING_CONFIDENCE,
        )

    @staticmethod
    def boundingBox(
        landmarks_px: Sequence[Sequence[float]],
        width: int,
        height: int,
    ):
        """Return the face rectangle (x1, y1, x2, y2) clipped to the frame."""

        xs = [p[0] for p in landmarks_px]
        ys = [p[1] for p in landmarks_px]

        x1 = max(int(min(xs)), 0)
        y1 = max(int(min(ys)), 0)
        x2 = min(int(max(xs)), width - 1)
        y2 = min(int(max(ys)), height - 1)

        return x1, y1, x2, y2

    def extractLandmarks(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """Extract normalized and pixel coordinates of every face in a frame."""

        result = {
            "face_found": False,
            "landmarks_norm": [],   # one list of landmarks per face
            "landmarks_px": [],     # one list of landmarks per face
            "n_faces": 0,
            "error": None,
        }

        if image_bgr is None or image_bgr.size == 0:
            result["error"] = "empty image"
            return result

        # OpenCV uses BGR; MediaPipe expects RGB.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        try:
            outputs = self.mesh.process(image_rgb)

        except Exception as exc:
            result["error"] = f"FaceMesh failure: {exc}"
            return result

        multi = outputs.multi_face_landmarks or []
        result["n_faces"] = len(multi)

        if not multi:
            result["error"] = "no face detected"
            return result

        height, width = image_bgr.shape[:2]

        for face in multi:
            result["landmarks_norm"].append([
                (lm.x, lm.y, lm.z)
                for lm in face.landmark
            ])

            result["landmarks_px"].append([
                (lm.x * width, lm.y * height)
                for lm in face.landmark
            ])

        result["face_found"] = True

        return result

    def close(self):
        self.mesh.close()

# ============================================================
# GEOMETRIC FEATURE EXTRACTION
# ============================================================

class Geometric:
    """Calculate geometric facial-expression features."""

    @staticmethod
    def dist(
        p: Sequence[float],
        q: Sequence[float],
    ) -> float:

        return float(
            math.hypot(
                float(p[0]) - float(q[0]),
                float(p[1]) - float(q[1]),
            )
        )

    @staticmethod
    def eyeAspect(
        points: Sequence[Sequence[float]],
        eye: Dict[str, int],
    ) -> float:
        """Calculate Eye Aspect Ratio (EAR)."""

        p1, p2, p3, p4, p5, p6 = (
            points[eye[k]]
            for k in ("p1", "p2", "p3", "p4", "p5", "p6")
        )

        vertical = (
            Geometric.dist(p2, p6)
            + Geometric.dist(p3, p5)
        )

        horizontal = Geometric.dist(p1, p4)

        if horizontal <= 0:
            return float("nan")

        return vertical / (2.0 * horizontal)

    @staticmethod
    def computeGeom(
        landmarks_px: Sequence[Sequence[float]],
    ) -> Dict[str, float]:
        """Calculate the geometric features used by the classifier."""

        pts = [
            (float(p[0]), float(p[1]))
            for p in landmarks_px
        ]

        if len(pts) <= cnf.MAX_USED_INDEX:
            raise ValueError(
                f"Expected at least {cnf.MAX_USED_INDEX + 1} "
                f"landmarks, got {len(pts)}"
            )

        # Eye centers and interocular distance.
        eye_right_center = np.mean(
            [pts[i] for i in cnf.EYE_RIGHT_IDXS],
            axis=0,
        )

        eye_left_center = np.mean(
            [pts[i] for i in cnf.EYE_LEFT_IDXS],
            axis=0,
        )

        iod = float(
            np.linalg.norm(eye_left_center - eye_right_center)
        )

        if iod <= 0:
            raise ValueError("Invalid interocular distance.")

        # Normalize distances by interocular distance.
        def by_iod(value: float) -> float:
            return value / iod

        # Mouth geometry.
        corner_right = pts[cnf.MOUTH_CORNER_RIGHT]
        corner_left = pts[cnf.MOUTH_CORNER_LEFT]

        mouth_width = Geometric.dist(
            corner_right,
            corner_left,
        )

        mouth_height = Geometric.dist(
            pts[cnf.LIP_UPPER_INNER],
            pts[cnf.LIP_LOWER_INNER],
        )

        lip_center_y = (
            pts[cnf.LIP_UPPER_INNER][1]
            + pts[cnf.LIP_LOWER_INNER][1]
        ) / 2.0

        corners_mean_y = (
            corner_right[1]
            + corner_left[1]
        ) / 2.0

        mouth_curvature = (
            (corners_mean_y - lip_center_y) / mouth_width
            if mouth_width > 0
            else float("nan")
        )

        return {
            "iod_px": iod,

            "ear_left": Geometric.eyeAspect(
                pts, cnf.EYE_LEFT
            ),

            "ear_right": Geometric.eyeAspect(
                pts, cnf.EYE_RIGHT
            ),

            "mar": (
                mouth_height / mouth_width
                if mouth_width > 0
                else float("nan")
            ),

            "mouth_width": by_iod(mouth_width),

            "mouth_height": by_iod(mouth_height),

            "brow_eye_distance_left": by_iod(
                Geometric.dist(
                    pts[cnf.BROW_LEFT],
                    eye_left_center,
                )
            ),

            "brow_eye_distance_right": by_iod(
                Geometric.dist(
                    pts[cnf.BROW_RIGHT],
                    eye_right_center,
                )
            ),

            "mouth_curvature": mouth_curvature,

            "nose_to_mouth_corner_left": by_iod(
                Geometric.dist(
                    pts[cnf.NOSE_TIP],
                    corner_left,
                )
            ),

            "nose_to_mouth_corner_right": by_iod(
                Geometric.dist(
                    pts[cnf.NOSE_TIP],
                    corner_right,
                )
            ),

            "face_width": by_iod(
                Geometric.dist(
                    pts[cnf.FACE_SIDE_RIGHT],
                    pts[cnf.FACE_SIDE_LEFT],
                )
            ),

            "face_height": by_iod(
                Geometric.dist(
                    pts[cnf.FOREHEAD_TOP],
                    pts[cnf.CHIN_BOTTOM],
                )
            ),
        }


# ============================================================
# REAL-TIME FACIAL EXPRESSION RECOGNITION
# ============================================================

class ObservableMediaPipe:
    """Run real-time geometric facial-expression classification."""

    def __init__(self, video=cnf.WEBCAM_INDEX, model=None):

        self.cap = cv2.VideoCapture(video)
        self.face = Face()
        self.model = model

        if not self.cap.isOpened():
            self.face.close()
            raise RuntimeError("Could not open the webcam.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cnf.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cnf.FRAME_HEIGHT)

        if self.model is None:
            raise ValueError("A trained classification model is required.")

    def predictExpression(self, landmarks_px):
        """Extract geometric features and predict the expression."""

        geometry = Geometric.computeGeom(landmarks_px)

        # Keep exactly the same feature order used during training.
        features = pd.DataFrame(
            [[
                geometry[name]
                for name in cnf.GEOMETRIC_FEATURE_ORDER
            ]],
            columns=cnf.GEOMETRIC_FEATURE_ORDER,
        )

        if not np.isfinite(features.to_numpy()).all():
            return "Invalid features"

        prediction = self.model.predict(features)[0]

        # Convert the model label into a display-friendly name.
        expression = cnf.DISPLAY_NAMES.get(
            str(prediction).lower(),
            str(prediction),
        )

        return expression

    def drawFace(self, frame, landmarks_px, expression, color, person_id):
        """Draw a square around a face with its expression above it."""

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = Face.boundingBox(landmarks_px, width, height)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            cnf.FONT_THICKNESS,
        )

        cv2.putText(
            frame,
            expression + f" (person {person_id})",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            cnf.FONT_SCALE,
            color,
            cnf.FONT_THICKNESS,
        )

    def run(self):
        """Start webcam inference."""

        # person_id -> list of expressions over time
        results = {}

        try:
            while self.cap.isOpened():

                success, frame = self.cap.read()

                if not success:
                    print("Could not read webcam frame.")
                    break

                result = self.face.extractLandmarks(frame)

                if result["face_found"]:

                    # Faces are labelled by their order in the frame:
                    # first face = "person1", second = "person2", ...
                    for i, landmarks in enumerate(result["landmarks_px"], start=1):

                        try:
                            expression = self.predictExpression(landmarks)
                            color = cnf.FACE_DETECTED_COLOR

                        except Exception as exc:
                            expression = "Prediction error"
                            color = cnf.NO_FACE_COLOR
                            print(f"Prediction error: {exc}")

                        results.setdefault(f"person{i}", []).append(expression)

                        self.drawFace(frame, landmarks, expression, color, i)

                else:
                    # Keep every person's timeline aligned with the frames.
                    for expressions in results.values():
                        expressions.append("NO FACE")

                    cv2.putText(
                        frame,
                        "No face detected",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        cnf.FONT_SCALE,
                        cnf.NO_FACE_COLOR,
                        cnf.FONT_THICKNESS,
                    )

                cv2.imshow(cnf.WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord(cnf.EXIT_KEY):
                    break

        finally:
            self.cap.release()
            self.face.close()
            cv2.destroyAllWindows()

        return results
# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    # Load saved model package.
    saved_data = joblib.load(cnf.MODEL_PATH)

    # Extract the actual trained pipeline.
    model = saved_data["model"]

    # Initialize webcam application.
    app = ObservableMediaPipe(
        video=cnf.WEBCAM_INDEX,
        model=model,
    )

    results = app.run()


    for person, expressions in results.items():
        print(f"{person}: {expressions}")