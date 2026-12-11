"""Hand skeleton drawing for the live preview."""
from __future__ import annotations

import cv2
import numpy as np

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
LINE_BGR = (238, 211, 34)   # cyan accent (BGR)
POINT_BGR = (153, 211, 52)  # green accent (BGR)


def draw_hand(bgr: np.ndarray, landmarks) -> None:
    """Draw landmarks in place. ``landmarks`` is (21, >=2) normalised."""
    if landmarks is None:
        return
    h, w = bgr.shape[:2]
    pts = [(int(round(float(p[0]) * w)), int(round(float(p[1]) * h))) for p in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(bgr, pts[a], pts[b], LINE_BGR, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(bgr, p, 4, POINT_BGR, -1, cv2.LINE_AA)
