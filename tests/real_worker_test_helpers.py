from pathlib import Path

import cv2
import numpy as np


def write_mp4(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for idx in range(4):
        frame = np.full((48, 64, 3), 40 + idx * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path
