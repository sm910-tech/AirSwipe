from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from app import paths
from app.diagnostics import save_summary
from app.settings import Settings, save_settings
from app.worker import VisionWorker
from camera.capture import scan_cameras
from gesture_engine import GestureConfig, MotionModel, OutputMode

from . import theme
from .glass import Aurora
from .widgets import CameraView, Card, ConfidenceBar, LabeledSlider, StatusPill

STATE_UI = {
    "no_hand": ("NO HAND", theme.GREY),
    "invalid": ("NO HAND", theme.GREY),
    "tracking": ("READY", theme.GREEN),
    "cooldown": ("COOLDOWN", theme.CYAN),
    "paused": ("PAUSED", theme.AMBER),
    "proximity_paused": ("SENSOR PAUSED", theme.AMBER),
    "signal_lost": ("TRACKING…", theme.AMBER),
}


class MainWindow(QMainWindow):
    def __init__(self, settings: Optional[Settings] = None,
                 worker_factory: Optional[Callable[..., VisionWorker]] = None):
        super().__init__()
        self.settings = settings or Settings()
        self._worker_factory = worker_factory or VisionWorker
        self.worker: Optional[VisionWorker] = None
        self.setWindowTitle("AirSwipe")
        icon = paths.resource_path("assets/icon.png")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        avail = self.screen().availableGeometry() if self.screen() else None
        w = min(1180, avail.width() - 60) if avail else 1180
        h = min(840, avail.height() - 60) if avail else 840
        self.resize(w, h)
        self.setMinimumSize(900, 560)
        self._build()
        self._toast_timer = QTimer(self, singleShot=True, interval=1600)
        self._toast_timer.timeout.connect(lambda: self.toast.setText(""))

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        root = Aurora()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(20, 20, 20, 12)
        outer.setSpacing(20)

        left = QVBoxLayout(); left.setSpacing(12)
        self.camera_view = CameraView()
        left.addWidget(self.camera_view, 1)
        metrics = QHBoxLayout(); metrics.setSpacing(24)
        self.fps_label = self._metric("FPS", "—", metrics)
        self.latency_label = self._metric("INFERENCE", "—", metrics)
        self.light_label = self._metric("LIGHT", "—", metrics)
        metrics.addStretch()
        self.toast = QLabel(""); self.toast.setObjectName("toast")
        metrics.addWidget(self.toast)
        left.addLayout(metrics)
        outer.addLayout(left, 1)

        right = QVBoxLayout(); right.setSpacing(12)
        header = QVBoxLayout(); header.setSpacing(0)
        t = QLabel("AirSwipe"); t.setObjectName("title")
        st = QLabel("Touchless scrolling · runs fully offline"); st.setObjectName("subtitle")
        header.addWidget(t); header.addWidget(st)
        right.addLayout(header)

        status = Card("Gesture status")
        self.pill = StatusPill()
        status.body.addWidget(self.pill)
        row = QHBoxLayout()
        row.addWidget(QLabel("Recognition confidence"))
        row.addStretch()
        self.conf_value = QLabel("0%"); self.conf_value.setObjectName("value")
        row.addWidget(self.conf_value)
        status.body.addLayout(row)
        self.conf_bar = ConfidenceBar()
        status.body.addWidget(self.conf_bar)
        self.pose_label = QLabel("Hand pose: —"); self.pose_label.setObjectName("muted")
        status.body.addWidget(self.pose_label)
        self.hint_label = QLabel("Hold an open palm to pause · hold a fist to resume")
        self.hint_label.setObjectName("muted"); self.hint_label.setWordWrap(True)
        status.body.addWidget(self.hint_label)
        right.addWidget(status)

        ctrl = Card("Control")
        self.start_btn = QPushButton("Start"); self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.toggle_running)
        ctrl.body.addWidget(self.start_btn)
        cam_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"Camera {self.settings.camera_index}", self.settings.camera_index)
        cam_row.addWidget(self.camera_combo, 1)
        self.scan_btn = QPushButton("Scan"); self.scan_btn.setToolTip(
            "Briefly opens each camera to find the available ones (the camera light will blink).")
        self.scan_btn.clicked.connect(self.scan)
        cam_row.addWidget(self.scan_btn)
        ctrl.body.addLayout(cam_row)
        self.calib_btn = QPushButton("Calibrate"); self.calib_btn.setEnabled(False)
        self.calib_btn.clicked.connect(self.calibrate)
        ctrl.body.addWidget(self.calib_btn)
        self.train_btn = QPushButton("Train on my gestures"); self.train_btn.setEnabled(False)
        self.train_btn.setToolTip("Records a short guided session (about 50 s) and tunes the gesture model to your "
                                  "hand and style. Nothing is saved except the tuned numbers.")
        self.train_btn.clicked.connect(self.train)
        ctrl.body.addWidget(self.train_btn)
        self.reset_btn = QPushButton("Reset training")
        self.reset_btn.clicked.connect(self.reset_training)
        self.reset_btn.setVisible(paths.user_model_path().exists())
        ctrl.body.addWidget(self.reset_btn)
        self.message = QLabel(""); self.message.setObjectName("muted"); self.message.setWordWrap(True)
        ctrl.body.addWidget(self.message)
        right.addWidget(ctrl)

        g = self.settings.gesture
        tune = Card("Tuning")
        self.sens = LabeledSlider("Sensitivity", 0, 100, int(round(g.sensitivity * 100)), lambda v: f"{v}%")
        self.cool = LabeledSlider("Cooldown", 20, 300, int(round(g.cooldown_s * 100)), lambda v: f"{v / 100:.2f} s")
        self.strength = LabeledSlider("Scroll strength", 1, 10, g.scroll_strength, lambda v: f"{v} notch" + ("" if v == 1 else "es"))
        for w in (self.sens, self.cool, self.strength):
            w.slider.valueChanged.connect(self._config_changed)
            tune.body.addWidget(w)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Output"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Mouse wheel (window under pointer)", OutputMode.WHEEL)
        self.mode_combo.addItem("Arrow keys (focused window)", OutputMode.ARROW_KEYS)
        self.mode_combo.setCurrentIndex(0 if self.settings.output_mode == OutputMode.WHEEL else 1)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(self.mode_combo, 1)
        tune.body.addLayout(mode_row)
        self.invert = QCheckBox("Invert direction (hand up = previous)")
        self.invert.setChecked(g.invert_direction)
        self.invert.toggled.connect(self._config_changed)
        tune.body.addWidget(self.invert)
        right.addWidget(tune)

        sensors = Card("Sensors")
        self.prox_label = QLabel("Proximity: not available on this PC")
        self.light_sensor_label = QLabel("Ambient light: not available on this PC")
        for lab in (self.prox_label, self.light_sensor_label):
            lab.setObjectName("muted"); sensors.body.addWidget(lab)
        right.addWidget(sensors)
        right.addStretch(1)

        self.privacy = QLabel("Video is processed on this PC only and is never saved or uploaded.")
        self.privacy.setObjectName("muted"); self.privacy.setWordWrap(True)
        right.addWidget(self.privacy)

        panel = QWidget(); panel.setObjectName("panel"); panel.setLayout(right)
        scroll = QScrollArea()          # keeps every control reachable on small screens
        scroll.setWidget(panel); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(410)
        outer.addWidget(scroll)
        self.statusBar().showMessage("Stopped · camera off")

    def _metric(self, name: str, value: str, layout) -> QLabel:
        box = QVBoxLayout(); box.setSpacing(0)
        n = QLabel(name); n.setObjectName("sectionTitle")
        v = QLabel(value); v.setObjectName("metric")
        box.addWidget(n); box.addWidget(v)
        layout.addLayout(box)
        return v

    # ------------------------------------------------------------------ config
    def current_config(self) -> GestureConfig:
        base = self.settings.gesture
        cfg = GestureConfig.from_dict(base.to_dict())
        cfg.sensitivity = self.sens.value() / 100.0
        cfg.cooldown_s = self.cool.value() / 100.0
        cfg.scroll_strength = self.strength.value()
        cfg.invert_direction = self.invert.isChecked()
        return cfg.validated()

    def _config_changed(self, *_args) -> None:
        self.settings.gesture = self.current_config()
        if self.worker is not None:
            self.worker.update_config(self.settings.gesture)

    def _mode_changed(self, *_args) -> None:
        self.settings.output_mode = self.mode_combo.currentData()
        if self.worker is not None:
            self.worker.set_output_mode(self.settings.output_mode)

    # ------------------------------------------------------------------ actions
    def scan(self) -> None:
        self.scan_btn.setEnabled(False)
        self.message.setText("Scanning cameras…")
        self.repaint()
        try:
            cams = scan_cameras()
        finally:
            self.scan_btn.setEnabled(True)
        self.camera_combo.clear()
        for c in cams:
            self.camera_combo.addItem(c.name, c.index)
        if not cams:
            self.camera_combo.addItem(f"Camera {self.settings.camera_index}", self.settings.camera_index)
            self.message.setText("No camera found. Check that it is connected and that Windows "
                                 "allows desktop apps to use the camera.")
        else:
            self.message.setText(f"Found {len(cams)} camera(s).")

    @property
    def running(self) -> bool:
        return self.worker is not None

    def toggle_running(self) -> None:
        self.stop() if self.running else self.start()

    def start(self) -> None:
        if self.running:
            return
        idx = self.camera_combo.currentData()
        self.settings.camera_index = int(idx if idx is not None else 0)
        user_model = MotionModel.load(paths.user_model_path()) if paths.user_model_path().exists() else None
        self.worker = self._worker_factory(self.settings.camera_index, self.current_config(),
                                           self.settings.output_mode, paths.model_path(),
                                           motion_model=user_model)
        w = self.worker
        w.frame_ready.connect(self.camera_view.set_frame)
        w.status.connect(self.on_status)
        w.error.connect(self.on_error)
        w.action.connect(self.on_action)
        w.notice.connect(self.on_notice)
        w.summary.connect(self.on_summary)
        w.calibration.connect(self.on_calibration)
        w.personalization.connect(self.on_personalization)
        w.started_ok.connect(self._on_started)
        w.finished.connect(self._on_finished)
        self.message.setText("Starting camera…")
        self.start_btn.setEnabled(False)
        w.start()

    def stop(self) -> None:
        w = self.worker
        if w is None:
            return
        w.request_stop()
        w.wait(4000)
        self._on_finished()

    def calibrate(self) -> None:
        if self.worker is not None:
            self.calib_btn.setEnabled(False); self.train_btn.setEnabled(False)
            self.worker.begin_calibration()

    def train(self) -> None:
        if self.worker is not None:
            self.calib_btn.setEnabled(False); self.train_btn.setEnabled(False)
            self.worker.begin_personalization()

    def reset_training(self) -> None:
        try:
            paths.user_model_path().unlink()
        except OSError:
            pass
        self.reset_btn.setVisible(False)
        if self.worker is not None:
            self.worker.set_model(None)
        self.message.setText("Training reset. Using the built-in model.")

    # ------------------------------------------------------------------ slots
    def _on_started(self) -> None:
        self.camera_view.set_live(True)
        self.start_btn.setText("Stop"); self.start_btn.setObjectName("danger")
        self._restyle(self.start_btn)
        self.start_btn.setEnabled(True)
        self.calib_btn.setEnabled(True); self.train_btn.setEnabled(True)
        self.camera_combo.setEnabled(False); self.scan_btn.setEnabled(False)
        self.message.setText("")
        self.statusBar().showMessage("● Active · camera on · processing locally")

    def _on_finished(self) -> None:
        self.worker = None
        self.camera_view.set_live(False)
        self.start_btn.setText("Start"); self.start_btn.setObjectName("primary")
        self._restyle(self.start_btn)
        self.start_btn.setEnabled(True)
        self.calib_btn.setEnabled(False); self.train_btn.setEnabled(False)
        self.camera_combo.setEnabled(True); self.scan_btn.setEnabled(True)
        self.pill.set_state("STOPPED", theme.GREY)
        self.conf_bar.set_value(0); self.conf_value.setText("0%")
        self.fps_label.setText("—"); self.latency_label.setText("—"); self.light_label.setText("—")
        self.statusBar().showMessage("Stopped · camera off")

    def on_error(self, text: str) -> None:
        self.message.setText(text)
        self.message.setObjectName("error"); self._restyle(self.message)
        self.camera_view.set_message("Camera unavailable")
        self.start_btn.setEnabled(True)
        QTimer.singleShot(8000, self._clear_error)

    def _clear_error(self) -> None:
        self.message.setObjectName("muted"); self._restyle(self.message)

    def on_status(self, s: dict) -> None:
        text, color = STATE_UI.get(s["state"], ("…", theme.GREY))
        if s.get("hold", 0) > 0.05 and s["state"] in ("tracking", "paused"):
            text = "HOLD… " + ("RESUMING" if s["paused"] else "PAUSING")
        self.pill.set_state(text, color)
        self.conf_bar.set_value(s["confidence"])
        self.conf_value.setText(f"{int(round(s['confidence'] * 100))}%")
        self.pose_label.setText("Hand pose: " + (s["pose"].replace("_", " ") if s["hand"] else "—"))
        model = "rule-based" if s.get("model") == "rules" else (
            "personalised" if paths.user_model_path().exists() else "built-in learned")
        self.hint_label.setText(f"Model: {model} · hold an open palm to pause, a fist to resume")
        self.fps_label.setText(f"{s['fps']:.0f}")
        low = 0 < s["fps"] < 12
        self.fps_label.setStyleSheet(f"color: {theme.AMBER};" if low else "")
        self.fps_label.setToolTip("Low frame rate: gestures will be missed. Add light or close other camera apps." if low else "")
        self.latency_label.setText(f"{s['infer_ms']:.0f} ms")
        self.light_label.setText(("low · enhanced" if s["enhanced"] else "ok") if s["luma"] else "—")

    def on_summary(self, summary: dict) -> None:
        if summary.get("frames", 0) >= 30:
            try:
                path = save_summary(summary)
                self.statusBar().showMessage(f"Stopped · session report saved: {path}")
            except OSError:
                pass

    def on_notice(self, text: str) -> None:
        self.message.setText(text)
        self.toast.setText("⚠ not sent")
        self._toast_timer.start()

    def on_action(self, label: str) -> None:
        self.toast.setText(("▲ " if label.startswith("Next") else "▼ ") + label)
        self._toast_timer.start()

    def on_calibration(self, info: dict) -> None:
        self.message.setText(info["message"])
        if info.get("done"):
            self.calib_btn.setEnabled(self.running)
            if info.get("ok"):
                self.settings.gesture.calibrated_travel = info["calibrated_travel"]
                self._config_changed()

    def on_personalization(self, info: dict) -> None:
        self.message.setText(info["message"])
        if info.get("done"):
            self.calib_btn.setEnabled(self.running); self.train_btn.setEnabled(self.running)
            model = info.get("model")
            if info.get("ok") and model is not None:
                try:
                    paths.user_model_path().parent.mkdir(parents=True, exist_ok=True)
                    model.save(paths.user_model_path())
                    self.reset_btn.setVisible(True)
                except OSError as exc:
                    self.message.setText(f"Trained, but the result could not be saved: {exc}")

    @staticmethod
    def _restyle(w: QWidget) -> None:
        w.style().unpolish(w); w.style().polish(w)

    def closeEvent(self, event) -> None:
        self.stop()
        self.settings.gesture = self.current_config()
        save_settings(self.settings)
        super().closeEvent(event)
