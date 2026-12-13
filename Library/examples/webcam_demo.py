"""Real-time webcam demo using the high-level :class:`fer_recognizer.FER` API.

Run::

    python examples/webcam_demo.py

Press ``q`` or ``Esc`` in the preview window to stop.
"""

from __future__ import annotations

from fer_recognizer import FER


def main() -> None:
    with FER(
        model="random_forest",
        show=True,
        show_confidence=True,
        max_faces=2,
        largest_face_only=True,
    ) as fer:
        results = fer.run_webcam()

    known = [item["label"] for item in results if item["face_found"]]
    print(f"processed {len(results)} frames, {len(known)} with a face")
    if known:
        print("last label:", known[-1])


if __name__ == "__main__":
    main()
