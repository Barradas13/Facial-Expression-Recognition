"""Minimal example: classify one image.

Run from the repository root (or anywhere after installing the wheel)::

    python examples/quickstart.py path/to/face.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from fer_recognizer import FERModel, get_available_models


def main() -> None:
    if len(sys.argv) < 2:
        print(f"usage: python {Path(__file__).name} <image>")
        print("available models:", ", ".join(get_available_models()))
        raise SystemExit(2)

    image = cv2.imread(sys.argv[1])
    if image is None:
        raise SystemExit(f"could not read image: {sys.argv[1]}")

    with FERModel(model_name="overall_best") as model:
        details = model.recognize_with_details(image)
        if not details["face_found"]:
            print("no face detected:", details["error"])
            return
        print("label:", details["label"])
        print("probabilities:", details["probabilities"])


if __name__ == "__main__":
    main()
