"""Micro-benchmark of everything except MediaPipe inference (which needs the model file)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gesture_engine import GestureClassifier, GestureConfig, HandFrame           # noqa: E402
from gesture_engine.preprocess import prepare_frame                              # noqa: E402
from gesture_engine.simulate import make_hand                                    # noqa: E402


def bench(fn, n):
    t = time.perf_counter()
    for i in range(n):
        fn(i)
    return (time.perf_counter() - t) / n * 1e6


def main():
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    dark = (frame // 6).astype(np.uint8)
    print(f"prepare_frame 640x480 (resize+flip+gray)      {bench(lambda i: prepare_frame(frame), 300):8.0f} us")
    print(f"prepare_frame dark (adds CLAHE)               {bench(lambda i: prepare_frame(dark), 300):8.0f} us")
    for label, kw in (("learned", {}), ("rules  ", {"model": None})):
        clf = GestureClassifier(GestureConfig(), **kw)
        hands = [make_hand(0.5, 0.5 + 0.3 * np.sin(i / 6.0)) for i in range(200)]   # constant motion = worst case
        print(f"classifier.update moving hand ({label})       "
              f"{bench(lambda i: clf.update(HandFrame(i / 30.0, hands[i % 200])), 3000):8.0f} us")
        clf2 = GestureClassifier(GestureConfig(), **kw)
        still = make_hand(0.5, 0.5)
        print(f"classifier.update idle hand   ({label})       "
              f"{bench(lambda i: clf2.update(HandFrame(i / 30.0, still)), 3000):8.0f} us")


if __name__ == "__main__":
    main()
