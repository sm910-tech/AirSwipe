package app.airswipe.service

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Path
import android.os.SystemClock
import android.provider.Settings
import android.view.accessibility.AccessibilityEvent

/**
 * Performs vertical swipes with dispatchGesture. It never reads screen content and is only
 * active after the user enables it in Android's accessibility settings.
 */
class AirSwipeAccessibilityService : AccessibilityService() {

    @Volatile private var busyUntil = 0L

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onUnbind(intent: Intent?): Boolean {
        if (instance === this) instance = null
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        if (instance === this) instance = null
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit
    override fun onInterrupt() = Unit

    /** [next] = true swipes the finger up (content moves up, e.g. next Short/Reel). */
    fun swipe(next: Boolean, onDone: ((Boolean) -> Unit)? = null): Boolean {
        // A second gesture would cancel the one in flight and leave the app half-scrolled.
        if (SystemClock.elapsedRealtime() < busyUntil) return false
        busyUntil = SystemClock.elapsedRealtime() + SWIPE_MS + 120L
        val dm = resources.displayMetrics
        val w = dm.widthPixels.toFloat()
        val h = dm.heightPixels.toFloat()
        val startY = if (next) h * 0.72f else h * 0.28f
        val endY = if (next) h * 0.28f else h * 0.72f
        val path = Path().apply {
            moveTo(w * 0.5f, startY)
            lineTo(w * 0.5f, endY)
        }
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0L, SWIPE_MS))
            .build()
        val callback = object : GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) { busyUntil = 0L; onDone?.invoke(true) }
            override fun onCancelled(gestureDescription: GestureDescription?) { busyUntil = 0L; onDone?.invoke(false) }
        }
        val accepted = dispatchGesture(gesture, callback, null)
        if (!accepted) busyUntil = 0L
        return accepted
    }

    /** Lets the user switch the service off from inside AirSwipe. */
    fun turnOff() {
        disableSelf()
    }

    companion object {
        private const val SWIPE_MS = 220L

        @Volatile var instance: AirSwipeAccessibilityService? = null
            private set

        /** Reads the system setting, so it is also correct before the service has connected. */
        fun isEnabled(context: Context): Boolean {
            val me = ComponentName(context, AirSwipeAccessibilityService::class.java).flattenToString()
            val enabled = Settings.Secure.getString(
                context.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
            ) ?: return false
            return enabled.split(':').any { it.equals(me, ignoreCase = true) }
        }
    }
}
