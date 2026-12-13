"""End-to-end smoke test for the installed ``fer_recognizer`` package.

Run with ``python tests/test_smoke.py [face.jpg]``. Without an argument the test
looks for one of the sample faces shipped in the research repository and skips
face-dependent assertions when none is available.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from fer_recognizer import FER, FERModel, get_available_models

CANDIDATES = [
    "Obtain/data/Happy/image2.png",
    "Obtain/data/Sad/image.png",
]


def find_face_image() -> Path | None:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
    for root in roots:
        for relative in CANDIDATES:
            candidate = root / relative
            if candidate.is_file():
                return candidate
    return None


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    models = get_available_models()
    check("overall_best" in models, f"overall_best missing from {models}")
    check("random_forest" in models, f"random_forest missing from {models}")

    image_path = find_face_image()
    if image_path is None:
        print("SKIP: no sample face image found; pass one as the first argument.")
        return 0

    image = cv2.imread(str(image_path))
    check(image is not None, f"could not read {image_path}")

    with FERModel(model_name="overall_best") as model:
        details = model.recognize_with_details(image)
        check(details["face_found"], f"no face detected in {image_path}")
        check(details["label"] in model.classes, "label outside model classes")
        check(details["landmarks_px"].shape[0] >= 468, "landmarks missing")
        total = sum(details["probabilities"].values())
        check(abs(total - 1.0) < 1e-6, f"probabilities do not sum to 1 ({total})")

    with FERModel(model_name="random_forest", label_map={"smile": "happy"}) as model:
        details = model.recognize_with_details(image)
        check(details["face_found"], "random_forest: no face detected")
        check("happy" in details["probabilities"], "label_map was not applied")

    # A frame without a face must return None instead of raising.
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    with FERModel(model_name="overall_best") as model:
        check(model.recognize(blank) is None, "blank frame should have no face")

    try:
        FERModel(model_name="does_not_exist")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown model_name should raise ValueError")

    with FER(model="overall_best", show=False) as fer:
        check(fer.predict(image) in fer.classes, "FER.predict returned an invalid label")

        class FakeCapture:
            """Minimal stand-in for ``cv2.VideoCapture`` (no codec dependency)."""

            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = list(frames)
                self._index = 0

            def read(self):
                if self._index >= len(self._frames):
                    return False, None
                frame = self._frames[self._index]
                self._index += 1
                return True, frame

        results = fer._process_video(FakeCapture([image, image, image]))
        check(len(results) == 3, f"expected 3 processed frames, got {len(results)}")
        check(all(item["face_found"] for item in results), "video frames lost the face")

    closed = FER(model="overall_best", show=False)
    closed.close()
    try:
        closed.predict(image)
    except RuntimeError:
        pass
    else:
        raise AssertionError("closed FER should raise RuntimeError")

    print("OK: all smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
