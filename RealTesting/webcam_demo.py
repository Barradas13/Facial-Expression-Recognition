"""Real-time webcam facial expression demo using FERModel.

Run:
    python3 webcam_demo.py
Press 'q' or 'Esc' to quit.
"""

import cv2
from RealTesting.fer_recognizer import FERModel


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture(0)).")

    with FERModel(smooth_window=5, label_map={"smile": "happy"}) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            res = model.recognize_with_details(frame, bgr=True)
            if res["face_found"]:
                label = res["label"]
                conf = res["probabilities"][label]
                text = f"{label.upper()} ({conf:.0%})"
                color = (0, 200, 0) if label == "happy" else (255, 180, 0) if label == "neutral" else (0, 100, 255)
            else:
                text = "No face detected"
                color = (128, 128, 128)

            cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
            cv2.imshow("Facial Expression Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
