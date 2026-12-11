"""AirSwipe desktop entry point."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time


def run_smoke_test(out_path: str, skip_model: bool) -> int:
    """Headless launch check used by CI: builds the UI and loads the hand model."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app import paths
    results = {"python": sys.version.split()[0], "frozen": bool(getattr(sys, "frozen", False)), "checks": {}}
    checks = results["checks"]

    def record(name, fn):
        try:
            checks[name] = {"ok": True, "detail": fn()}
        except Exception as exc:  # noqa: BLE001
            checks[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    def ui():
        from ui import theme
        from ui.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(theme.STYLESHEET)
        win = MainWindow()
        win.show(); app.processEvents()
        win.close()
        return "main window built and shown"

    def cv():
        import cv2
        import numpy as np
        from gesture_engine.preprocess import prepare_frame
        prepare_frame(np.zeros((480, 640, 3), np.uint8))
        return f"opencv {cv2.__version__}"

    def model():
        import numpy as np
        from gesture_engine.landmarker import HandTracker
        mp = paths.model_path()
        size = mp.stat().st_size
        tracker = HandTracker(mp)
        try:
            blank = np.zeros((240, 320, 3), np.uint8)
            hands = tracker.detect(blank, 1)
            hands2 = tracker.detect(blank, 2)
        finally:
            tracker.close()
        if hands is not None or hands2 is not None:
            raise RuntimeError("model reported a hand on a black frame")
        return f"model {mp.name} ({size} bytes) loaded; inference on blank frame OK"

    def mp_import():
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="unused.task"),
                                     running_mode=vision.RunningMode.VIDEO)
        return f"mediapipe {mp.__version__} Tasks API importable"

    def motion():
        from gesture_engine import GestureClassifier, default_model
        m = default_model()
        if m is None:
            raise RuntimeError("bundled motion model not found")
        p = m.predict([0.2, 0.2, 0.25, 0.8, 1.0, 3.0, 0.5, 1.5, 1.05, 0.0, 0.01, 0.2])
        return f"learned motion model loaded (p={p:.2f}); classifier uses it: {GestureClassifier().uses_learned_model}"

    def sendinput():
        from gesture_engine.actions import create_dispatcher
        create_dispatcher()
        return "dispatcher created"

    record("opencv_preprocess", cv)
    record("mediapipe_import", mp_import)
    record("motion_model", motion)
    record("ui", ui)
    record("scroll_dispatcher", sendinput)
    if skip_model:
        checks["hand_model"] = {"ok": True, "detail": "skipped by --smoke-skip-model"}
    else:
        record("hand_model", model)
    results["ok"] = all(c["ok"] for c in checks.values())
    text = json.dumps(results, indent=2)
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        pass
    if sys.stdout:
        print(text)
    return 0 if results["ok"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="AirSwipe")
    parser.add_argument("--smoke-test", action="store_true", help="headless launch check, then exit")
    parser.add_argument("--smoke-out", default="smoke_result.json")
    parser.add_argument("--smoke-skip-model", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.smoke_test:
        return run_smoke_test(args.smoke_out, args.smoke_skip_model)

    from PySide6.QtWidgets import QApplication

    from app.settings import load_settings
    from ui import theme
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("AirSwipe")
    app.setStyleSheet(theme.STYLESHEET)
    win = MainWindow(load_settings())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
