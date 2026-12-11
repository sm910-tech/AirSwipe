# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for AirSwipe (portable one-folder build: dist/AirSwipe/AirSwipe.exe).
# Run from the desktop/ directory:  pyinstaller build_windows.spec --noconfirm
import os
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(SPECPATH)
MODEL = os.path.join(ROOT, "assets", "hand_landmarker.task")
if not os.path.isfile(MODEL) or os.path.getsize(MODEL) == 0:
    raise SystemExit("assets/hand_landmarker.task is missing. Run: python scripts/fetch_model.py")

datas = [
    (MODEL, "assets"),
    (os.path.join(ROOT, "assets", "icon.png"), "assets"),
    (os.path.join(ROOT, "assets", "icon.ico"), "assets"),
    (os.path.join(ROOT, "gesture_engine", "motion_model_default.json"), "gesture_engine"),
]
binaries, hiddenimports = [], []
for pkg in ("mediapipe",):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [os.path.join(ROOT, "airswipe_launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "tkinter", "pytest",   # (unittest must stay: mediapipe imports it)
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtPdf",
        "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts",
        "PySide6.QtDataVisualization", "PySide6.QtSql", "PySide6.QtNetwork", "PySide6.QtSvg",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AirSwipe",
    debug=False,
    strip=False,
    upx=False,                 # UPX corrupts some Qt/MediaPipe DLLs and trips antivirus
    console=False,             # windowed app (no console window)
    icon=os.path.join(ROOT, "assets", "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="AirSwipe")
