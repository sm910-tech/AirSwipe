"""Frame preprocessing: resize, mirror, and adaptive low-light enhancement."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

LOW_LIGHT_LUMA = 70.0  # mean grey level (0..255) below which CLAHE is applied


@dataclass(frozen=True)
class Prepared:
    bgr: np.ndarray          # resized (+mirrored) frame used for the preview
    rgb: Optional[np.ndarray]  # frame handed to the hand model (enhanced if dark); None if not requested
    mean_luma: float
    enhanced: bool


def prepare_frame(frame_bgr, target_width: int = 480, mirror: bool = True,
                  low_light_luma: float = LOW_LIGHT_LUMA, model_input: bool = True) -> Prepared:
    """``model_input=False`` skips the RGB copy and low-light enhancement (preview-only frames)."""
    if (frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3 or frame_bgr.size == 0):
        raise ValueError("expected a non-empty HxWx3 BGR frame")
    h, w = frame_bgr.shape[:2]
    img = frame_bgr
    if w > target_width:
        scale = target_width / float(w)
        img = cv2.resize(img, (target_width, max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    if mirror:
        img = cv2.flip(img, 1)
    img = np.ascontiguousarray(img)
    # brightness from a thumbnail: 40x faster than converting the whole frame and just as good for a mean
    thumb = cv2.resize(img, (64, max(1, int(round(64 * img.shape[0] / img.shape[1])))), interpolation=cv2.INTER_AREA)
    luma = float(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).mean())
    if not model_input:
        return Prepared(img, None, luma, False)
    model_bgr, enhanced = img, False
    if luma < low_light_luma:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        model_bgr, enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), True
    rgb = np.ascontiguousarray(cv2.cvtColor(model_bgr, cv2.COLOR_BGR2RGB))
    return Prepared(img, rgb, luma, enhanced)
