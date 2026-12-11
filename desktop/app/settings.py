"""Persistent user settings (JSON). Corrupt or partial files fall back to defaults."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from gesture_engine.actions import OutputMode
from gesture_engine.config import GestureConfig

from .paths import settings_dir

log = logging.getLogger("airswipe.settings")


@dataclass
class Settings:
    camera_index: int = 0
    output_mode: OutputMode = OutputMode.WHEEL
    gesture: GestureConfig = field(default_factory=GestureConfig)

    def to_dict(self) -> dict:
        return {"camera_index": self.camera_index, "output_mode": self.output_mode.value,
                "gesture": self.gesture.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        if not isinstance(data, dict):
            return cls()
        try:
            idx = max(0, min(15, int(data.get("camera_index", 0))))
        except (TypeError, ValueError):
            idx = 0
        try:
            mode = OutputMode(data.get("output_mode", "wheel"))
        except ValueError:
            mode = OutputMode.WHEEL
        return cls(idx, mode, GestureConfig.from_dict(data.get("gesture", {})))


def default_path() -> Path:
    return settings_dir() / "settings.json"


def load_settings(path: Optional[Path] = None) -> Settings:
    path = path or default_path()
    try:
        return Settings.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError) as exc:
        log.warning("Ignoring unreadable settings file %s: %s", path, exc)
        return Settings()


def save_settings(settings: Settings, path: Optional[Path] = None) -> bool:
    path = Path(path or default_path())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)
        return True
    except OSError as exc:
        log.warning("Could not save settings: %s", exc)
        return False
