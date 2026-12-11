"""Generate assets/icon.png and assets/icon.ico (numpy + OpenCV only)."""
import struct
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "assets"


def render(size: int) -> np.ndarray:
    s = 4  # supersample
    n = size * s
    img = np.zeros((n, n, 4), np.uint8)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    t = (xx + yy) / 2
    cyan, green = np.array([238, 211, 34]), np.array([153, 211, 52])      # BGR
    grad = (cyan[None, None] * (1 - t[..., None]) + green[None, None] * t[..., None]).astype(np.uint8)
    mask = np.zeros((n, n), np.uint8)
    r = int(n * 0.22)
    cv2.rectangle(mask, (int(n * .04) + r, int(n * .04)), (int(n * .96) - r, int(n * .96)), 255, -1)
    cv2.rectangle(mask, (int(n * .04), int(n * .04) + r), (int(n * .96), int(n * .96) - r), 255, -1)
    for cx, cy in [(.04, .04), (.96, .04), (.04, .96), (.96, .96)]:
        px = int(n * cx) + (r if cx < .5 else -r)
        py = int(n * cy) + (r if cy < .5 else -r)
        cv2.circle(mask, (px, py), r, 255, -1)
    img[..., :3] = grad
    img[..., 3] = mask
    ink = (43, 34, 4, 255)  # dark navy
    w = max(2, int(n * 0.07))
    for dy, up in ((-0.15, True), (0.16, False)):
        cy = n * (0.5 + dy)
        a = n * 0.19
        pts = np.array([[n * .5 - a, cy + (a * .55 if up else -a * .55)], [n * .5, cy + (-a * .55 if up else a * .55)],
                        [n * .5 + a, cy + (a * .55 if up else -a * .55)]], np.int32)
        cv2.polylines(img, [pts], False, ink, w, cv2.LINE_AA)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = [16, 32, 48, 64, 128, 256]
    pngs = [png_bytes(render(sz)) for sz in sizes]
    (OUT / "icon.png").write_bytes(png_bytes(render(256)))
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries, blobs = b"", b""
    for sz, data in zip(sizes, pngs):
        entries += struct.pack("<BBBBHHII", sz % 256, sz % 256, 0, 0, 1, 32, len(data), offset + len(blobs))
        blobs += data
    (OUT / "icon.ico").write_bytes(header + entries + blobs)
    print("wrote", OUT / "icon.png", OUT / "icon.ico")


if __name__ == "__main__":
    main()
