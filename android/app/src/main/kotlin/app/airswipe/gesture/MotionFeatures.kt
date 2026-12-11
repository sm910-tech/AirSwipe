package app.airswipe.gesture

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/* Port of desktop/gesture_engine/features.py + learned.py (inference only). */

const val N_FEATURES = 12
private const val REF_PALM = 0.12

class SwipeCandidate(
    val direction: SwipeDirection, val start: Int, val travel: Double, val duration: Double,
    val speed: Double, val consistency: Double, val dx: Double, val domRatio: Double, val segN: Int,
)

internal fun segmentStart(excursion: DoubleArray): Int {
    var peak = Double.NEGATIVE_INFINITY
    for (v in excursion) if (v > peak) peak = v
    val eps = max(0.004, 0.03 * peak)
    var idx = 0
    for (i in excursion.indices) if (excursion[i] >= peak - eps) idx = i
    return idx
}

fun findCandidate(ts: DoubleArray, xs: DoubleArray, ys: DoubleArray): SwipeCandidate? {
    val n = ts.size
    if (n < 2) return null
    val up = DoubleArray(n - 1) { ys[it] - ys[n - 1] }
    val down = DoubleArray(n - 1) { ys[n - 1] - ys[it] }
    val iu = segmentStart(up); val idn = segmentStart(down)
    val direction: SwipeDirection; val i: Int; val travel: Double; val sign: Double
    if (up[iu] >= down[idn]) { direction = SwipeDirection.UP; i = iu; travel = up[iu]; sign = -1.0 }
    else { direction = SwipeDirection.DOWN; i = idn; travel = down[idn]; sign = 1.0 }
    if (travel <= 0) return null
    val duration = ts[n - 1] - ts[i]
    if (duration <= 1e-6) return null
    var fwd = 0.0; var total = 0.0
    for (j in i until n - 1) {
        val d = (ys[j + 1] - ys[j]) * sign
        total += abs(d); if (d > 0) fwd += d
    }
    val consistency = if (total > 1e-9) fwd / total else 0.0
    val dx = abs(xs[n - 1] - xs[i])
    return SwipeCandidate(direction, i, travel, duration, travel / duration, consistency, dx,
        travel / max(dx, 1e-6), n - i)
}

fun swipeFeatures(ts: DoubleArray, xs: DoubleArray, ys: DoubleArray, c: SwipeCandidate,
                  palmLen: Double, spatialScale: Double = 1.0): DoubleArray {
    val sign = if (c.direction == SwipeDirection.UP) -1.0 else 1.0
    val i = c.start
    val n = ts.size
    val m = n - i                              // segment length
    val steps = DoubleArray(m - 1) { (ys[i + it + 1] - ys[i + it]) * sign }
    val dts = DoubleArray(m - 1) { max(ts[i + it + 1] - ts[i + it], 1e-3) }
    val peak = when {
        steps.size >= 2 -> {
            var best = Double.NEGATIVE_INFINITY
            for (k in 0 until steps.size - 1) best = max(best, (steps[k] + steps[k + 1]) / (dts[k] + dts[k + 1]))
            best
        }
        steps.size == 1 -> steps[0] / dts[0]
        else -> 0.0
    }
    // first segment index whose time >= end - 0.1 (numpy searchsorted, side = left)
    val target = ts[n - 1] - 0.1
    var j = 0
    while (j < m && ts[i + j] < target) j++
    j = min(j, m - 2)
    val endDt = ts[n - 1] - ts[i + j]
    val endSpeed = if (endDt > 0.03) (ys[n - 1] - ys[i + j]) * sign / endDt else c.speed
    val endRatio = (endSpeed / max(c.speed, 1e-3)).coerceIn(-1.0, 3.0)
    var absSum = 0.0
    for (s in steps) absSum += abs(s)
    val tort = min(4.0, absSum / max(c.travel, 1e-6))
    var preOpp: Double
    if (sign < 0) { var mn = Double.POSITIVE_INFINITY; for (k in 0..i) mn = min(mn, ys[k]); preOpp = max(0.0, ys[i] - mn) }
    else { var mx = Double.NEGATIVE_INFINITY; for (k in 0..i) mx = max(mx, ys[k]); preOpp = max(0.0, mx - ys[i]) }
    var xmin = Double.POSITIVE_INFINITY; var xmax = Double.NEGATIVE_INFINITY
    for (k in i until n) { xmin = min(xmin, xs[k]); xmax = max(xmax, xs[k]) }
    var ymin = Double.POSITIVE_INFINITY; var ymax = Double.NEGATIVE_INFINITY
    for (k in 0 until n) { ymin = min(ymin, ys[k]); ymax = max(ymax, ys[k]) }
    val s = spatialScale
    return doubleArrayOf(
        c.travel * s, (c.travel / max(palmLen, 0.03)) * REF_PALM, c.duration, c.speed * s,
        c.consistency, ln(c.domRatio.coerceIn(1.0, 150.0)), endRatio, peak * s, tort,
        preOpp * s, (xmax - xmin) * s, (ymax - ymin) * s,
    )
}

/** Small MLP: standardise -> [Dense+ReLU]* -> Dense -> sigmoid. Weights are (in x out), row-major per layer. */
class MotionModel(
    private val mean: DoubleArray, private val std: DoubleArray,
    private val weights: List<Array<DoubleArray>>, private val biases: List<DoubleArray>,
) {
    fun predict(features: DoubleArray): Double {
        var x = DoubleArray(features.size) { (features[it] - mean[it]) / std[it] }
        for (k in weights.indices) {
            val w = weights[k]; val b = biases[k]
            val out = DoubleArray(b.size) { o ->
                var acc = b[o]
                for (i in x.indices) acc += x[i] * w[i][o]
                acc
            }
            if (k < weights.size - 1) for (o in out.indices) if (out[o] < 0) out[o] = 0.0
            x = out
        }
        val z = x[0].coerceIn(-30.0, 30.0)
        return 1.0 / (1.0 + exp(-z))
    }
}
