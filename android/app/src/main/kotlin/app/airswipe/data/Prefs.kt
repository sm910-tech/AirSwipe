package app.airswipe.data

import android.content.Context
import app.airswipe.gesture.GestureConfig
import app.airswipe.gesture.ProximityMode

/** Small SharedPreferences wrapper. Only user settings are stored; no camera data ever is. */
class Prefs(context: Context) {
    private val sp = context.applicationContext.getSharedPreferences("airswipe", Context.MODE_PRIVATE)

    fun load(): GestureConfig {
        val cal = sp.getFloat(KEY_CAL, -1f)
        val mode = runCatching { ProximityMode.valueOf(sp.getString(KEY_PROX, "DISABLED")!!) }
            .getOrDefault(ProximityMode.DISABLED)
        return GestureConfig(
            sensitivity = sp.getFloat(KEY_SENS, 0.5f).toDouble(),
            cooldownS = sp.getFloat(KEY_COOL, 0.8f).toDouble(),
            invertDirection = sp.getBoolean(KEY_INV, false),
            calibratedTravel = if (cal > 0f) cal.toDouble() else null,
            proximityMode = mode,
        ).validated()
    }

    fun save(c: GestureConfig) {
        sp.edit()
            .putFloat(KEY_SENS, c.sensitivity.toFloat())
            .putFloat(KEY_COOL, c.cooldownS.toFloat())
            .putBoolean(KEY_INV, c.invertDirection)
            .putFloat(KEY_CAL, (c.calibratedTravel ?: -1.0).toFloat())
            .putString(KEY_PROX, c.proximityMode.name)
            .apply()
    }

    private companion object {
        const val KEY_SENS = "sensitivity"; const val KEY_COOL = "cooldown"; const val KEY_INV = "invert"
        const val KEY_CAL = "calibrated_travel"; const val KEY_PROX = "proximity_mode"
    }
}
