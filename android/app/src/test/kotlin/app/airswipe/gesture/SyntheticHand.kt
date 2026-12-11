package app.airswipe.gesture

import kotlin.math.cos
import kotlin.math.sin
import java.util.Random

/** Synthetic hands/motion mirroring desktop/tests/synthetic.py. */
object SyntheticHand {
    const val DT = 1.0 / 30.0

    fun make(cx: Double, cy: Double, pose: String = "point", L: Double = 0.12, angle: Double = 0.0): DoubleArray {
        val px = DoubleArray(21); val py = DoubleArray(21)
        val mcpX = doubleArrayOf(-0.3, -0.1, 0.1, 0.3)
        val ext = when (pose) { "open" -> intArrayOf(1, 1, 1, 1); "fist" -> intArrayOf(0, 0, 0, 0); else -> intArrayOf(1, 0, 0, 0) }
        for (k in 0 until 4) {
            val b = 5 + 4 * k; val x = mcpX[k] * L
            px[b] = x; py[b] = -L
            val ys = if (ext[k] == 1) doubleArrayOf(-1.45, -1.70, -1.95) else doubleArrayOf(-1.35, -1.10, -0.85)
            for (j in 0 until 3) { px[b + 1 + j] = x; py[b + 1 + j] = ys[j] * L }
        }
        val th = arrayOf(-0.2 to -0.2, -0.5 to -0.45, -0.7 to -0.65, -0.85 to -0.80)
        for (j in 0 until 4) { px[1 + j] = th[j].first * L; py[1 + j] = th[j].second * L }
        if (angle != 0.0) for (i in 0 until 21) {
            val x = px[i]; val y = py[i]
            px[i] = cos(angle) * x - sin(angle) * y; py[i] = sin(angle) * x + cos(angle) * y
        }
        val ids = intArrayOf(0, 5, 9, 13, 17)
        val mx = ids.map { px[it] }.average(); val my = ids.map { py[it] }.average()
        val out = DoubleArray(42)
        for (i in 0 until 21) { out[2 * i] = px[i] + cx - mx; out[2 * i + 1] = py[i] + cy - my }
        return out
    }

    private fun minJerk(s: Double) = 10 * s * s * s - 15 * s * s * s * s + 6 * s * s * s * s * s

    class Stream(var t: Double = 1.0, var x: Double = 0.5, var y: Double = 0.5, var pose: String = "point",
                 private val noise: Double = 0.0, seed: Long = 7) {
        val frames = ArrayList<HandFrame>()
        private val rng = Random(seed)
        private fun emit(px: Double, py: Double, p: String? = null, hand: Boolean = true) {
            frames.add(HandFrame(t, if (hand) {
                val jx = if (noise > 0) rng.nextGaussian() * noise else 0.0
                val jy = if (noise > 0) rng.nextGaussian() * noise else 0.0
                make(px + jx, py + jy, p ?: pose)
            } else null))
            t += DT
        }
        fun hold(sec: Double, p: String? = null) = apply { repeat(maxOf(1, Math.round(sec * 30).toInt())) { emit(x, y, p) } }
        fun move(dx: Double, dy: Double, sec: Double, p: String? = null) = apply {
            val n = maxOf(2, Math.round(sec * 30).toInt()); val x0 = x; val y0 = y
            for (i in 1..n) { val s = minJerk(i.toDouble() / n); emit(x0 + dx * s, y0 + dy * s, p) }
            x = x0 + dx; y = y0 + dy
        }
        fun drift(dy: Double, sec: Double) = apply {
            val n = Math.round(sec * 30).toInt(); val y0 = y
            for (i in 1..n) emit(x, y0 + dy * i / n)
            y = y0 + dy
        }
        fun gap(sec: Double) = apply { repeat(Math.round(sec * 30).toInt()) { emit(x, y, hand = false) } }
        fun jumpTo(nx: Double, ny: Double) = apply { x = nx; y = ny }
        fun raw(lm: DoubleArray?) = apply { frames.add(HandFrame(t, lm)); t += DT }
    }

    fun run(c: GestureClassifier, frames: List<HandFrame>) = frames.map { c.update(it) }
    fun events(r: List<GestureResult>) = r.mapNotNull { it.event }
}
