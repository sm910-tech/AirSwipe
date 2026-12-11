"""Resource and settings locations (works from source and inside a PyInstaller bundle)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL_NAME = "hand_landmarker.task"


def resource_path(relative: str) -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        base = Path(__file__).resolve().parent.parent
    return base / relative


def model_path() -> Path:
    return resource_path(f"assets/{MODEL_NAME}")


def settings_dir() -> Path:
    root = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(root) / "AirSwipe"


def user_model_path() -> Path:
    return settings_dir() / "motion_model_user.json"
