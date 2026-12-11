package app.airswipe.service

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.os.Binder
import android.os.IBinder
import android.os.SystemClock
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.LiveData
import androidx.lifecycle.MutableLiveData
import app.airswipe.R
import app.airswipe.data.Prefs
import app.airswipe.gesture.Calibrator
import app.airswipe.gesture.GestureClassifier
import app.airswipe.gesture.GestureConfig
import app.airswipe.gesture.HandFrame
import app.airswipe.gesture.SwipeDirection
import app.airswipe.sensors.SensorMonitor
import app.airswipe.ui.MainActivity
import app.airswipe.vision.HandTracker
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

data class SessionStatus(
    val running: Boolean = false,
    val state: String = "stopped",
    val pose: String = "-",
    val confidence: Double = 0.0,
    val fps: Double = 0.0,
    val inferMs: Double = 0.0,
    val paused: Boolean = false,
    val handPresent: Boolean = false,
    val lastAction: String = "",
    val scrollBlockedReason: String? = null,
    val error: String? = null,
    val calibration: String? = null,
    val calibrationDone: Boolean = false,
)

/**
 * Foreground service (type "camera") that owns the camera + inference for one session.
 * Start it only while the app is visible; Android 14+ refuses camera foreground services
 * started from the background. Frames are processed in memory and never stored or sent.
 */
class GestureService : LifecycleService() {
    inner class LocalBinder : Binder() {
        val service: GestureService get() = this@GestureService
    }

    private val binder = LocalBinder()
    private val _status = MutableLiveData(SessionStatus())
    val status: LiveData<SessionStatus> = _status

    private var executor: ExecutorService? = null
    private var tracker: HandTracker? = null
    private var provider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var analysis: ImageAnalysis? = null
    private var sensors: SensorMonitor? = null
    private var classifier = GestureClassifier()
    private var running = false

    @Volatile private var pendingConfig: GestureConfig? = null
    @Volatile private var surfaceProvider: Preview.SurfaceProvider? = null
    @Volatile private var calibrateRequested = false
    private var calibrator: Calibrator? = null
    private var idleSince = 0.0
    private var errorStreak = 0
    private var firstSensorNs = 0L
    private var lastT = -1.0
    private var idleCount = 0
    private var calT0 = 0.0
    private var scrollEnabled = true
    private var fps = 0.0
    private var lastFrameNs = 0L
    private var frameCount = 0
    private var lastAction = ""
    private var lastActionError: String? = null

    override fun onBind(intent: Intent): IBinder {
        super.onBind(intent)
        return binder
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        if (intent?.action == ACTION_STOP) stopSession() else startSession()
        return START_NOT_STICKY
    }

    // ------------------------------------------------------------------ UI-facing API
    fun updateConfig(config: GestureConfig) { pendingConfig = config }
    fun startCalibration() { calibrateRequested = true }
    fun stopSession() = shutdown()

    fun attachPreview(provider: Preview.SurfaceProvider?) {
        surfaceProvider = provider
        ContextCompat.getMainExecutor(this).execute { preview?.setSurfaceProvider(provider) }
    }

    // ------------------------------------------------------------------ lifecycle
    private fun startSession() {
        if (running) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            publish(SessionStatus(error = "Camera permission is required."))
            stopSelf(); return
        }
        ServiceCompat.startForeground(this, NOTIFICATION_ID, buildNotification(),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        try {
            tracker = HandTracker(this)
        } catch (t: Throwable) {
            publish(SessionStatus(error = "Hand tracking model could not be loaded: ${t.message}"))
            shutdown(keepError = true); return
        }
        running = true
        firstSensorNs = 0L; lastT = -1.0
        classifier = GestureClassifier(Prefs(this).load())
        executor = Executors.newSingleThreadExecutor()
        sensors = SensorMonitor(this).also {
            it.onChange = { classifier.setProximity(it.near) }
            it.start()
        }
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                provider = future.get()
                bindCamera()
                publish(SessionStatus(running = true, state = "no_hand"))
            } catch (t: Throwable) {
                publish(SessionStatus(error = "Could not start the camera: ${t.message}"))
                shutdown(keepError = true)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCamera() {
        val p = provider ?: return
        p.unbindAll()
        val pv = Preview.Builder().build().also { it.setSurfaceProvider(surfaceProvider) }
        val an = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
        an.setAnalyzer(executor!!) { analyze(it) }
        val selector = if (p.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA))
            CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
        p.bindToLifecycle(this, selector, pv, an)
        preview = pv; analysis = an
    }

    private fun shutdown(keepError: Boolean = false) {
        running = false
        runCatching { analysis?.clearAnalyzer() }
        runCatching { provider?.unbindAll() }
        // Release the model and the shared bitmaps only after a frame that is still being analysed has
        // finished: they run on the analysis thread's queue, so they can never race with it.
        val ex = executor
        val trk = tracker
        executor = null; tracker = null
        val release = {
            runCatching { trk?.close() }
            rawBitmap?.recycle(); rawBitmap = null
            uprightBmp?.recycle(); uprightBmp = null
        }
        if (ex != null) {
            runCatching { ex.execute(release) }.onFailure { release() }
            ex.shutdown()
        } else release()
        sensors?.stop(); sensors = null
        preview = null; analysis = null
        if (!keepError) publish(SessionStatus())
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        if (running) shutdown()
        super.onDestroy()
    }

    // ------------------------------------------------------------------ analysis (background thread)
    private fun analyze(image: ImageProxy) {
        try {
            val trk = tracker ?: return
            pendingConfig?.let { classifier.config = it; pendingConfig = null }
            val t0 = SystemClock.elapsedRealtimeNanos()
            // Time stamps come from the camera sensor (relative to the first frame), not from when this
            // thread got round to the frame: processing delays must not distort swipe speed.
            val sensorNs = image.imageInfo.timestamp
            if (firstSensorNs == 0L) firstSensorNs = sensorNs
            var t = (sensorNs - firstSensorNs) / 1e9
            if (t <= lastT) t = lastT + 0.001            // guard against drivers with non-increasing stamps
            lastT = t
            val now = (t * 1000.0).toLong() + 1
            // Idle power saving: with no hand in view for a while, run the detector on 1 of every 3 frames.
            val skip = idleSince > 0.0 && t - idleSince >= IDLE_AFTER_S && (++idleCount % IDLE_STRIDE != 0)
            var lm: DoubleArray? = null
            if (!skip) {
                val bmp = uprightBitmap(image)
                lm = trk.detect(bmp, now)
            }
            val inferMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
            val res = classifier.update(HandFrame(t, lm))
            if (res.handPresent) { idleSince = 0.0; idleCount = 0 } else if (idleSince == 0.0) idleSince = t

            if (lastFrameNs != 0L) {
                val dt = (t0 - lastFrameNs) / 1e9
                if (dt > 0) fps = if (fps == 0.0) 1.0 / dt else 0.9 * fps + 0.1 / dt
            }
            lastFrameNs = t0

            handleCalibration(t, lm)

            res.event?.let { ev ->
                if (scrollEnabled) {
                    val next = (ev.direction == SwipeDirection.UP) != classifier.config.invertDirection
                    val svc = AirSwipeAccessibilityService.instance
                    if (svc == null) {
                        lastActionError = "Turn on the AirSwipe accessibility service to scroll."
                    } else {
                        if (svc.swipe(next)) {
                            lastActionError = null
                            lastAction = if (next) "Next item" else "Previous item"
                        } else {
                            lastActionError = "Android did not accept the swipe (another gesture was still running, or this screen blocks it)."
                        }
                    }
                }
            }

            frameCount++
            if (frameCount % 3 == 0 || res.event != null) {
                publish(SessionStatus(
                    running = true, state = res.state.name.lowercase(), pose = res.pose.name.lowercase(),
                    confidence = res.confidence, fps = fps, inferMs = inferMs, paused = classifier.paused,
                    handPresent = res.handPresent, lastAction = lastAction,
                    scrollBlockedReason = lastActionError, calibration = calMessage,
                    calibrationDone = calDone,
                ))
            }
            errorStreak = 0
        } catch (t: Throwable) {
            // A single bad frame is tolerated; a persistent failure ends the session cleanly instead of
            // leaving the camera running behind an "error" screen.
            if (++errorStreak >= 5) {
                publish(SessionStatus(error = "Processing stopped: ${t.message}"))
                ContextCompat.getMainExecutor(this).execute { shutdown(keepError = true) }
            }
        } finally {
            image.close()
        }
    }

    private var calMessage: String? = null
    private var calDone = false

    private fun handleCalibration(t: Double, lm: DoubleArray?) {
        if (calibrateRequested) {
            calibrateRequested = false
            calibrator = Calibrator(); calT0 = t; scrollEnabled = false; calDone = false
        }
        val cal = calibrator ?: return
        val elapsed = t - calT0
        if (cal.phase == "still" && elapsed >= CAL_STILL_S) cal.beginSwipes()
        cal.add(HandFrame(t, lm))
        if (elapsed < CAL_TOTAL_S) {
            calMessage = if (cal.phase == "still") "Hold your hand still in view…"
            else "Now swipe up and down a few times, naturally."
            return
        }
        val result = cal.result()
        calibrator = null; scrollEnabled = true; calDone = true
        calMessage = result.message
        if (result.ok) {
            val updated = classifier.config.copy(calibratedTravel = result.calibratedTravel)
            classifier.config = updated
            Prefs(this).save(updated)
        }
    }

    // Two bitmaps are reused for every frame (no per-frame allocation or GC pressure).
    private var rawBitmap: Bitmap? = null
    private var uprightBmp: Bitmap? = null
    private val rotateMatrix = Matrix()

    private fun uprightBitmap(image: ImageProxy): Bitmap {
        val w = image.width
        val h = image.height
        val plane = image.planes[0]
        var raw = rawBitmap
        if (raw == null || raw.width != w || raw.height != h) {
            raw?.recycle()
            raw = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            rawBitmap = raw
        }
        if (plane.rowStride == w * 4) {
            plane.buffer.rewind()
            raw.copyPixelsFromBuffer(plane.buffer)
        } else {
            // padded rows: let CameraX do the conversion (rare, slower)
            val converted = image.toBitmap()
            Canvas(raw).drawBitmap(converted, 0f, 0f, null)
            converted.recycle()
        }
        val rotation = image.imageInfo.rotationDegrees
        if (rotation == 0) return raw
        val swap = rotation == 90 || rotation == 270
        val ow = if (swap) h else w
        val oh = if (swap) w else h
        var up = uprightBmp
        if (up == null || up.width != ow || up.height != oh) {
            up?.recycle()
            up = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888)
            uprightBmp = up
        }
        rotateMatrix.reset()
        rotateMatrix.postRotate(rotation.toFloat())
        when (rotation) {
            90 -> rotateMatrix.postTranslate(h.toFloat(), 0f)
            180 -> rotateMatrix.postTranslate(w.toFloat(), h.toFloat())
            270 -> rotateMatrix.postTranslate(0f, w.toFloat())
        }
        Canvas(up).drawBitmap(raw, rotateMatrix, null)
        return up
    }

    private fun publish(s: SessionStatus) { _status.postValue(s) }

    // ------------------------------------------------------------------ notification
    private fun buildNotification(): Notification {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(NotificationChannel(CHANNEL_ID, getString(R.string.channel_name),
            NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE)
        val stop = PendingIntent.getService(this, 1,
            Intent(this, GestureService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle(getString(R.string.notif_title))
            .setContentText(getString(R.string.notif_text))
            .setContentIntent(open)
            .setOngoing(true)
            .addAction(0, getString(R.string.notif_stop), stop)
            .build()
    }

    companion object {
        const val ACTION_STOP = "app.airswipe.action.STOP"
        private const val CHANNEL_ID = "airswipe_session"
        private const val NOTIFICATION_ID = 1
        private const val CAL_STILL_S = 2.0
        private const val IDLE_AFTER_S = 1.5
        private const val IDLE_STRIDE = 3
        private const val CAL_TOTAL_S = 8.0

        fun start(context: Context) =
            ContextCompat.startForegroundService(context, Intent(context, GestureService::class.java))

        fun stop(context: Context) =
            context.startService(Intent(context, GestureService::class.java).setAction(ACTION_STOP))
    }
}
