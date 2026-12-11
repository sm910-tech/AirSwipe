package app.airswipe.ui

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.provider.Settings
import android.view.View
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import app.airswipe.R
import app.airswipe.data.Prefs
import app.airswipe.databinding.ActivityMainBinding
import app.airswipe.gesture.GestureConfig
import app.airswipe.gesture.ProximityMode
import app.airswipe.sensors.SensorMonitor
import app.airswipe.service.AirSwipeAccessibilityService
import app.airswipe.service.GestureService
import app.airswipe.service.SessionStatus

class MainActivity : AppCompatActivity() {
    private lateinit var b: ActivityMainBinding
    private lateinit var prefs: Prefs
    private lateinit var config: GestureConfig
    private lateinit var sensors: SensorMonitor
    private var service: GestureService? = null
    private var bound = false
    private var running = false
    private var applyingUi = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { result ->
        refreshPermissions()
        if (result[Manifest.permission.CAMERA] == true || cameraGranted()) startSession()
        else b.messageText.text = "Camera permission was denied, so AirSwipe cannot see your hand."
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
            val svc = (binder as GestureService.LocalBinder).service
            service = svc
            svc.status.observe(this@MainActivity) { render(it) }
            svc.attachPreview(b.previewView.surfaceProvider)
            svc.updateConfig(config)
        }

        override fun onServiceDisconnected(name: ComponentName) {
            service = null
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)
        prefs = Prefs(this)
        config = prefs.load()
        sensors = SensorMonitor(this)
        sensors.onChange = { runOnUiThread { renderSensors() } }
        setupControls()
        render(SessionStatus())
    }

    override fun onStart() {
        super.onStart()
        sensors.start()
        renderSensors()
        refreshPermissions()
        // Re-attach to a session that is already running (flags = 0: never creates the service).
        bound = bindService(Intent(this, GestureService::class.java), connection, 0)
    }

    override fun onStop() {
        super.onStop()
        sensors.stop()
        service?.attachPreview(null)   // the session keeps running; only the on-screen preview stops
        unbindIfBound()
    }

    private fun unbindIfBound() {
        if (bound) {
            service?.status?.removeObservers(this)
            runCatching { unbindService(connection) }
            bound = false; service = null
        }
    }

    // ------------------------------------------------------------------ setup
    private fun setupControls() {
        applyingUi = true
        b.sensitivitySlider.value = (config.sensitivity * 100).toFloat()
        b.cooldownSlider.value = (config.cooldownS * 100).toFloat()
        b.invertCheck.isChecked = config.invertDirection
        b.proximityModeGroup.check(when (config.proximityMode) {
            ProximityMode.DISABLED -> R.id.proxOff
            ProximityMode.NEAR_PAUSES -> R.id.proxPause
            ProximityMode.NEAR_ACTIVATES -> R.id.proxActivate
        })
        updateLabels()
        applyingUi = false

        b.sensitivitySlider.addOnChangeListener { _, _, _ -> onTuningChanged() }
        b.cooldownSlider.addOnChangeListener { _, _, _ -> onTuningChanged() }
        b.invertCheck.setOnCheckedChangeListener { _, _ -> onTuningChanged() }
        b.proximityModeGroup.setOnCheckedChangeListener { _, _ -> onTuningChanged() }

        b.startStopButton.setOnClickListener { if (running) stopSession() else requestStart() }
        b.calibrateButton.setOnClickListener {
            b.calibrateButton.isEnabled = false
            service?.startCalibration()
        }
        b.a11yButton.setOnClickListener { showAccessibilityDisclosure() }
        b.appInfoButton.setOnClickListener {
            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
        }
        b.a11yOffButton.setOnClickListener {
            AirSwipeAccessibilityService.instance?.turnOff()
            refreshPermissions()
        }
    }

    private fun onTuningChanged() {
        if (applyingUi) return
        config = config.copy(
            sensitivity = b.sensitivitySlider.value / 100.0,
            cooldownS = b.cooldownSlider.value / 100.0,
            invertDirection = b.invertCheck.isChecked,
            proximityMode = when (b.proximityModeGroup.checkedRadioButtonId) {
                R.id.proxPause -> ProximityMode.NEAR_PAUSES
                R.id.proxActivate -> ProximityMode.NEAR_ACTIVATES
                else -> ProximityMode.DISABLED
            },
        ).validated()
        prefs.save(config)
        service?.updateConfig(config)
        updateLabels()
    }

    private fun updateLabels() {
        b.sensitivityLabel.text = "Sensitivity  ·  ${(config.sensitivity * 100).toInt()}%"
        b.cooldownLabel.text = "Cooldown  ·  %.2f s".format(config.cooldownS)
    }

    // ------------------------------------------------------------------ start / stop
    private fun cameraGranted() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun requestStart() {
        if (cameraGranted()) { startSession(); return }
        AlertDialog.Builder(this)
            .setTitle("Camera access")
            .setMessage("AirSwipe uses the front camera to see your hand. Video is analysed on this phone " +
                "in real time and is never recorded, saved or uploaded. Android shows a camera indicator " +
                "while it is on.")
            .setPositiveButton("Continue") { _, _ ->
                val perms = mutableListOf(Manifest.permission.CAMERA)
                if (Build.VERSION.SDK_INT >= 33) perms += Manifest.permission.POST_NOTIFICATIONS
                permissionLauncher.launch(perms.toTypedArray())
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startSession() {
        b.messageText.text = ""
        prefs.save(config)
        GestureService.start(this)
        if (!bound) bound = bindService(Intent(this, GestureService::class.java), connection, Context.BIND_AUTO_CREATE)
    }

    private fun stopSession() {
        service?.stopSession() ?: GestureService.stop(this)
    }

    // ------------------------------------------------------------------ accessibility
    private fun showAccessibilityDisclosure() {
        AlertDialog.Builder(this)
            .setTitle("Allow AirSwipe to scroll for you")
            .setMessage("To scroll other apps, AirSwipe needs Android's Accessibility permission.\n\n" +
                "• It only performs a vertical swipe when you make a gesture.\n" +
                "• It does not read what is on your screen, and it collects no data.\n" +
                "• It does nothing until you switch it on yourself, and you can switch it off here or in " +
                "Settings at any time.\n\nOn the next screen, open \"AirSwipe scrolling\" and turn it on.\n\n" +
                "Installed from a file (not Google Play) on Android 13 or newer? Android greys the switch out until you " +
                "open App info → ⋮ menu → \"Allow restricted settings\". The button below the switch opens App info.")
            .setPositiveButton("Open settings") { _, _ ->
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
            .setNegativeButton("Not now", null)
            .show()
    }

    override fun onResume() {
        super.onResume()
        refreshPermissions()
    }

    // ------------------------------------------------------------------ rendering
    private fun refreshPermissions() {
        b.cameraPermText.text = if (cameraGranted()) "Camera: allowed" else "Camera: not allowed yet"
        val on = AirSwipeAccessibilityService.isEnabled(this)
        b.a11yText.text = if (on) "Scrolling service: ON" else "Scrolling service: OFF (gestures are detected but nothing scrolls)"
        b.a11yOffButton.visibility = if (on) View.VISIBLE else View.GONE
        // Android 13+ blocks accessibility for sideloaded apps until the user allows restricted settings
        b.appInfoButton.visibility = if (!on && Build.VERSION.SDK_INT >= 33) View.VISIBLE else View.GONE
    }

    private fun renderSensors() {
        b.proximityText.text = when {
            !sensors.proximityAvailable -> "Proximity: not available on this phone"
            sensors.near == null -> "Proximity: waiting for reading"
            else -> "Proximity: " + if (sensors.near == true) "NEAR" else "far"
        }
        b.lightText.text = if (!sensors.lightAvailable) "Ambient light: not available on this phone"
        else "Ambient light: " + SensorMonitor.lightLabel(sensors.lux)
        val noProx = !sensors.proximityAvailable
        for (id in intArrayOf(R.id.proxPause, R.id.proxActivate)) findViewById<View>(id).isEnabled = !noProx
    }

    private fun render(s: SessionStatus) {
        val ended = running && !s.running
        running = s.running
        b.startStopButton.text = if (s.running) "Stop" else "Start"
        b.liveBadge.visibility = if (s.running) View.VISIBLE else View.GONE
        b.cameraOffText.visibility = if (s.running) View.GONE else View.VISIBLE
        b.calibrateButton.isEnabled = s.running && (s.calibration == null || s.calibrationDone)
        val (label, color) = when {
            !s.running -> "STOPPED" to R.color.muted
            s.state == "paused" -> "PAUSED" to R.color.amber
            s.state == "proximity_paused" -> "SENSOR PAUSED" to R.color.amber
            s.state == "tracking" -> "READY" to R.color.green
            s.state == "cooldown" -> "COOLDOWN" to R.color.cyan
            s.state == "signal_lost" -> "TRACKING…" to R.color.amber
            else -> "NO HAND" to R.color.muted
        }
        b.stateChip.text = label
        b.stateChip.setTextColor(ContextCompat.getColor(this, color))
        val pct = (s.confidence * 100).toInt().coerceIn(0, 100)
        b.confidenceBar.setProgressCompat(pct, true)
        b.confidenceText.text = "$pct%"
        b.perfText.text = if (s.running) "FPS %.0f · Inference %.0f ms".format(s.fps, s.inferMs) else "FPS — · Inference —"
        b.actionText.text = if (s.running && s.lastAction.isNotEmpty()) "Last: ${s.lastAction}" else ""
        b.messageText.text = s.error ?: s.scrollBlockedReason ?: s.calibration ?: ""
        // Release the binding once a session has ended or failed (never on the initial idle status).
        if ((ended || s.error != null) && bound) unbindIfBound()
    }
}
