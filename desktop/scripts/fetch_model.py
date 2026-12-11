"""Download the official MediaPipe Hand Landmarker model into assets/ (used by CI and developers).

The model is Google's published ``hand_landmarker.task`` (float16). Its SHA-256 is printed so
that you can pin it in your own pipeline; this script only enforces a sanity check on the size
and on the file format (a .task bundle is a ZIP archive).
"""
import hashlib
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
       "float16/1/hand_landmarker.task")
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "assets" / "hand_landmarker.task"


def fetch(dest: Path, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(URL, timeout=60) as r:
                data = r.read()
            if len(data) < 1_000_000:
                raise RuntimeError(f"download too small ({len(data)} bytes)")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("downloaded file is not a valid .task (zip) bundle")
            tmp.replace(dest)
            print(f"OK {dest} {len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}")
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise SystemExit(f"could not download the model: {last}")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DEST)
