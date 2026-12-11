package app.airswipe.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.min

/** Live proximity + ambient-light status. Either sensor may be missing; that is not an error. */
class SensorMonitor(context: Context) : SensorEventListener {
    private val sm = context.applicationContext.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val proximity: Sensor? = sm.getDefaultSensor(Sensor.TYPE_PROXIMITY)
    private val light: Sensor? = sm.getDefaultSensor(Sensor.TYPE_LIGHT)

    val proximityAvailable: Boolean get() = proximity != null
    val lightAvailable: Boolean get() = light != null

    /** null = unknown (no sensor, or no reading yet). */
    @Volatile var near: Boolean? = null
        private set
    @Volatile var lux: Float? = null
        private set
    @Volatile var proximityCm: Float? = null
        private set

    var onChange: (() -> Unit)? = null

    fun start() {
        proximity?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_NORMAL) }
        light?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_NORMAL) }
    }

    fun stop() {
        sm.unregisterListener(this)
        near = null
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_PROXIMITY -> {
                val v = event.values[0]
                proximityCm = v
                // Many phones only report two values (0 and max range): "near" is anything below
                // the smaller of 5 cm and the sensor's range.
                near = v < min(5f, event.sensor.maximumRange)
            }
            Sensor.TYPE_LIGHT -> lux = event.values[0]
        }
        onChange?.invoke()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        const val LOW_LIGHT_LUX = 10f

        fun lightLabel(lux: Float?): String = when {
            lux == null -> "waiting for reading"
            lux < LOW_LIGHT_LUX -> "%.0f lx · dark, tracking may be unreliable".format(lux)
            lux < 200 -> "%.0f lx · dim".format(lux)
            else -> "%.0f lx · bright".format(lux)
        }
    }
}
