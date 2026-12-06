"""Exercise shipped models on synthetic inputs without opening a webcam."""

import tkinter
import numpy as np
from PIL import Image
from main import DETECTOR_PATH, RECOGNIZER_PATH, YOLO
from preprocessing import create_embedding, load_embedder
from scan import ScanView


def main():
    root = tkinter.Tk()
    root.withdraw()
    root.destroy()
    detector = YOLO(str(DETECTOR_PATH))
    result = detector(np.zeros((320, 320, 3), dtype=np.uint8), device="cpu", verbose=False)[0]
    assert result.orig_img.shape == (320, 320, 3)
    assert detector.task == "pose", "Expected the five-landmark pose detector"
    session = load_embedder(RECOGNIZER_PATH)
    vector = create_embedding(np.full((112, 112, 3), 127, dtype=np.uint8), session)
    assert vector.shape == (512,) and np.isfinite(vector).all()
    assert np.isclose(np.linalg.norm(vector), 1.0)
    print("PASS: Tk, application imports, CPU face detector and normalized 512-value embedding.")
    print("Webcam access and recognition accuracy still need a real-person test.")


if __name__ == "__main__":
    main()
