package app.airswipe.gesture

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/*
 * Kotlin port of desktop/gesture_engine (see shared/gesture_spec/GESTURE_SPEC.md).
 * Pure Kotlin: no Android imports, so it runs in plain JVM unit tests.
 */

enum class SwipeDirection { UP, DOWN }
enum class Pose { OPEN_PALM, FIST, OTHER, UNKNOWN }
enum class GestureState { NO_HAND, TRACKING, COOLDOWN, PAUSED, PROXIMITY_PAUSED, SIGNAL_LOST, INVALID }
enum class ProximityMode { DISABLED, NEAR_PAUSES, NEAR_ACTIVATES }

/** [landmarks] = 21 points as interleaved x,y (size 42), normalised image coordinates, y down. */
class HandFrame(val t: Double, val landmarks: DoubleArray?)

data class ScrollEvent(val direction: SwipeDirection, val confidence: Double,
                       val travel: Double, val speed: Double, val t: Double)

data class GestureResult(
    val state: GestureState,
    val pose: Pose = Pose.UNKNOWN,
    val confidence: Double = 0.0,
    val event: ScrollEvent? = null,
    val active: Boolean = true,
    val handPresent: Boolean = false,
    val handLeftFrame: Boolean = false,
    val palmX: Double = Double.NaN,
    val palmY: Double = Double.NaN,
    val poseHold: Double = 0.0,
    val reason: String = "",
)

private fun clamp(v: Double, lo: Double, hi: Double) = max(lo, min(hi, v))
private fun lerp(a: Double, b: Double, t: Double) = a + (b - a) * t
private fun clip01(v: Double) = if (v < 0) 0.0 else if (v > 1) 1.0 else v

data class GestureConfig(
    val sensitivity: Double = 0.5,
    val cooldownS: Double = 0.8,
    val invertDirection: Boolean = false,
    val calibratedTravel: Double? = null,
    val proximityMode: ProximityMode = ProximityMode.DISABLED,
    val confirmFrames: Int = 2,
    val confirmS: Double = 0.03,
    val useLearned: Boolean = true,
    val windowS: Double = 0.5,
    val minSamples: Int = 4,
    val minDurationS: Double = 0.08,
    val minConsistency: Double = 0.7,
    val dominance: Double = 1.5,
    val minConfidence: Double = 0.55,
    val smoothingAlpha: Double = 0.5,
    val lossTimeoutS: Double = 0.30,
    val maxGapS: Double = 0.20,
    val rearmStillS: Double = 0.12,
    val stillSpeed: Double = 0.15,
    val poseHoldS: Double = 0.6,
    val poseMaxSpeed: Double = 0.25,
) {
    fun minTravel(): Double {
        val base = lerp(TRAVEL_LOW, TRAVEL_HIGH, sensitivity)
        val cal = calibratedTravel ?: return base
        val ref = lerp(TRAVEL_LOW, TRAVEL_HIGH, 0.5)
        return clamp(cal * base / ref, 0.03, 0.5)
    }

    fun minSpeed(): Double {
        val base = lerp(SPEED_LOW, SPEED_HIGH, sensitivity)
        val cal = calibratedTravel ?: return base
        val ref = lerp(TRAVEL_LOW, TRAVEL_HIGH, 0.5)
        return base * clamp(cal / ref, 0.4, 1.5)
    }

    fun modelThreshold(): Double = lerp(MODEL_THR_LOW, MODEL_THR_HIGH, sensitivity)

    fun spatialScale(): Double {
        val cal = calibratedTravel ?: return 1.0
        return clamp(TRAVEL_REF / cal, 0.6, 2.5)
    }

    fun validated(): GestureConfig = copy(
        sensitivity = clamp(sensitivity, 0.0, 1.0),
        cooldownS = clamp(cooldownS, 0.2, 3.0),
        smoothingAlpha = clamp(smoothingAlpha, 0.1, 1.0),
        minSamples = max(2, minSamples),
        windowS = clamp(windowS, 0.2, 1.5),
        calibratedTravel = calibratedTravel?.let { clamp(it, 0.03, 0.5) },
    )

    companion object {
        const val TRAVEL_LOW = 0.30
        const val TRAVEL_HIGH = 0.08
        const val SPEED_LOW = 0.80
        const val SPEED_HIGH = 0.30
        const val MODEL_THR_LOW = 0.98
        const val MODEL_THR_HIGH = 0.80
        const val TRAVEL_REF = 0.19
    }
}

object HandGeometry {
    const val POINTS = 21
    private val FINGERS = arrayOf(intArrayOf(5, 6, 7, 8), intArrayOf(9, 10, 11, 12),
        intArrayOf(13, 14, 15, 16), intArrayOf(17, 18, 19, 20))
    private val PALM_IDS = intArrayOf(0, 5, 9, 13, 17)
    private const val EXTENDED_MARGIN = 0.15

    /** Returns the same array when usable, otherwise null. */
    fun validate(lm: DoubleArray?): DoubleArray? {
        if (lm == null || lm.size != POINTS * 2) return null
        for (v in lm) {
            if (v.isNaN() || v.isInfinite() || v < -0.25 || v > 1.25) return null
        }
        if (palmLength(lm) < 0.01) return null
        return lm
    }

    fun palmLength(lm: DoubleArray) = hypot(lm[18] - lm[0], lm[19] - lm[1])  // wrist -> middle MCP

    fun palmCenter(lm: DoubleArray): Pair<Double, Double> {
        var x = 0.0; var y = 0.0
        for (i in PALM_IDS) { x += lm[2 * i]; y += lm[2 * i + 1] }
        return Pair(x / PALM_IDS.size, y / PALM_IDS.size)
    }

    private fun dist(lm: DoubleArray, i: Int) = hypot(lm[2 * i] - lm[0], lm[2 * i + 1] - lm[1])

    fun classifyPose(lm: DoubleArray): Pose {
        val scale = palmLength(lm)
        var extended = 0; var curled = 0
        for (f in FINGERS) {
            val dTip = dist(lm, f[3]); val dPip = dist(lm, f[1])
            if (dTip > dPip + EXTENDED_MARGIN * scale) extended++
            else if (dTip < dPip) curled++
        }
        return if (extended == 4) Pose.OPEN_PALM else if (curled == 4) Pose.FIST else Pose.OTHER
    }
}

/** [model] = learned motion model; pass null to use the rule-based fallback. */
class GestureClassifier(config: GestureConfig = GestureConfig(),
                        var model: MotionModel? = DefaultMotionModel.model) {
    private class Sample(val t: Double, val x: Double, val y: Double)

    var config: GestureConfig = config.validated()
        set(value) { field = value.validated() }

    var paused = false
        private set
    @Volatile private var near: Boolean? = null

    private val trail = ArrayDeque<Sample>()
    private var xs = Double.NaN
    private var ys = Double.NaN
    private var hasPos = false
    private var lastValidT: Double? = null
    private var lastT: Double? = null
    private var armed = true
    private var cooldownUntil = Double.NEGATIVE_INFINITY
    private var stillAcc = 0.0
    private var conf = 0.0
    private var holdStart: Double? = null
    private var latched: Pose? = null
    private var last = GestureResult(GestureState.NO_HAND)
    private var palm = 0.12
    private var hits = 0
    private var hitDir: SwipeDirection? = null
    private var hitT0 = 0.0
    private var dt = 1.0 / 30.0

    val usesLearnedModel: Boolean get() = model != null && config.useLearned

    fun reset() {
        hits = 0; hitDir = null; hitT0 = 0.0; dt = 1.0 / 30.0
        trail.clear(); hasPos = false; lastValidT = null; lastT = null; armed = true
        cooldownUntil = Double.NEGATIVE_INFINITY; stillAcc = 0.0; conf = 0.0
        holdStart = null; latched = null; last = GestureResult(GestureState.NO_HAND)
    }

    fun pause() { paused = true }
    fun resume() { paused = false; armed = false; stillAcc = 0.0 }

    /** true = hand near sensor, false = far, null = no sensor / unknown. */
    fun setProximity(isNear: Boolean?) { near = isNear }

    private fun proximityGateOpen(): Boolean {
        val n = near
        return when {
            config.proximityMode == ProximityMode.DISABLED || n == null -> true
            config.proximityMode == ProximityMode.NEAR_PAUSES -> !n
            else -> n
        }
    }

    val active: Boolean get() = !paused && proximityGateOpen()

    fun update(frame: HandFrame): GestureResult {
        val t = frame.t
        val lt = lastT
        if (t.isNaN() || t.isInfinite() || (lt != null && t <= lt)) {
            return last.copy(event = null, active = active, handLeftFrame = false,
                reason = "ignored: non-monotonic timestamp")
        }
        lastT = t
        val lm = HandGeometry.validate(frame.landmarks)
        last = if (lm == null) onNoHand(t, frame.landmarks != null) else onHand(t, lm)
        return last
    }

    private fun maxGap() = max(config.maxGapS, 2.5 * dt)
    private fun lossTimeout() = max(config.lossTimeoutS, 4.0 * dt)

    private fun onNoHand(t: Double, invalid: Boolean): GestureResult {
        val cfg = config
        val lv = lastValidT
        if (lv == null) {
            conf = 0.0
            return GestureResult(if (invalid) GestureState.INVALID else GestureState.NO_HAND,
                active = active, reason = if (invalid) "invalid landmarks" else "")
        }
        if (t - lv <= lossTimeout()) {
            conf *= 0.8
            return GestureResult(GestureState.SIGNAL_LOST, last.pose, conf, null, active, true,
                false, last.palmX, last.palmY, reason = "tracking dropout (holding)")
        }
        clearMotion(); hits = 0; lastValidT = null; holdStart = null; latched = null
        armed = true; stillAcc = 0.0; conf = 0.0
        return GestureResult(if (invalid) GestureState.INVALID else GestureState.NO_HAND,
            active = active, handLeftFrame = true, reason = "hand left the frame")
    }

    private fun onHand(t: Double, lm: DoubleArray): GestureResult {
        val cfg = config
        val prevT = lastValidT
        if (prevT != null && t - prevT > maxGap()) clearMotion()
        else if (prevT != null) dt += 0.1 * (min(t - prevT, 0.5) - dt)
        val (cx, cy) = HandGeometry.palmCenter(lm)
        palm += 0.1 * (HandGeometry.palmLength(lm) - palm)
        if (!hasPos) { xs = cx; ys = cy; hasPos = true } else {
            xs += cfg.smoothingAlpha * (cx - xs)
            ys += cfg.smoothingAlpha * (cy - ys)
        }
        lastValidT = t
        trail.addLast(Sample(t, xs, ys))
        while (trail.isNotEmpty() && t - trail.first().t > cfg.windowS) trail.removeFirst()

        val pose = HandGeometry.classifyPose(lm)
        val speed = recentSpeed()
        val hold = updatePose(t, pose, speed)

        if (paused) return inactive(GestureState.PAUSED, pose, hold)
        if (!proximityGateOpen()) return inactive(GestureState.PROXIMITY_PAUSED, pose, hold)

        if (t < cooldownUntil) {
            hits = 0
            conf = 0.0
            return GestureResult(GestureState.COOLDOWN, pose, 0.0, null, true, true, false, xs, ys, hold, "cooldown")
        }
        if (!armed) {
            val dt = if (prevT != null) t - prevT else 0.0
            stillAcc = if (speed != null && speed < cfg.stillSpeed) stillAcc + dt else 0.0
            if (stillAcc >= cfg.rearmStillS) {
                armed = true
                trail.clear(); trail.addLast(Sample(t, xs, ys))
            } else {
                conf = 0.0
                return GestureResult(GestureState.COOLDOWN, pose, 0.0, null, true, true, false, xs, ys, hold,
                    "waiting for hand to settle")
            }
        }
        val (event, score) = evaluateSwipe(t)
        conf = 0.6 * conf + 0.4 * score
        if (event != null) {
            cooldownUntil = t + cfg.cooldownS
            armed = false; stillAcc = 0.0; trail.clear()
            return GestureResult(GestureState.COOLDOWN, pose, event.confidence, event, true, true, false,
                xs, ys, hold, "swipe " + event.direction.name.lowercase())
        }
        return GestureResult(GestureState.TRACKING, pose, conf, null, true, true, false, xs, ys, hold)
    }

    private fun inactive(state: GestureState, pose: Pose, hold: Double): GestureResult {
        hits = 0
        armed = false; stillAcc = 0.0; conf = 0.0
        return GestureResult(state, pose, 0.0, null, false, true, false, xs, ys, hold)
    }

    private fun clearMotion() { trail.clear(); hasPos = false; hits = 0 }

    private fun recentSpeed(span: Double = 0.12): Double? {
        if (trail.size < 2) return null
        val newest = trail.last()
        var old: Sample? = null
        for (s in trail) { if (newest.t - s.t <= span) { old = s; break } }
        if (old == null || old === newest) old = trail[trail.size - 2]
        val dt = newest.t - old.t
        if (dt < 0.04) return null
        return hypot(newest.x - old.x, newest.y - old.y) / dt
    }

    private fun updatePose(t: Double, pose: Pose, speed: Double?): Double {
        val cfg = config
        if (latched != null && pose != latched) latched = null
        val target = if (paused) Pose.FIST else Pose.OPEN_PALM
        val stationary = speed != null && speed <= cfg.poseMaxSpeed
        if (pose == target && stationary && latched == null) {
            if (holdStart == null) holdStart = t
            val held = t - holdStart!!
            if (held >= cfg.poseHoldS) {
                if (paused) resume() else pause()
                latched = pose; holdStart = null
                return 1.0
            }
            return clip01(held / cfg.poseHoldS)
        }
        holdStart = null
        return 0.0
    }

    private fun evaluateSwipe(t: Double): Pair<ScrollEvent?, Double> {
        val cfg = config
        val n = trail.size
        if (n < cfg.minSamples) return Pair(null, 0.0)
        val ts = DoubleArray(n); val x = DoubleArray(n); val y = DoubleArray(n)
        var k = 0
        var ymin = Double.POSITIVE_INFINITY; var ymax = Double.NEGATIVE_INFINITY
        for (s in trail) { ts[k] = s.t; x[k] = s.x; y[k] = s.y; ymin = min(ymin, s.y); ymax = max(ymax, s.y); k++ }
        if (ymax - ymin < 0.02) return Pair(null, 0.0)          // idle: nothing can qualify
        val cand = findCandidate(ts, x, y) ?: return Pair(null, 0.0)
        val m = model
        return if (m != null && cfg.useLearned) evaluateLearned(t, ts, x, y, cand, m) else evaluateRules(t, cand)
    }

    private fun evaluateLearned(t: Double, ts: DoubleArray, x: DoubleArray, y: DoubleArray,
                                c: SwipeCandidate, m: MotionModel): Pair<ScrollEvent?, Double> {
        val cfg = config
        val scale = cfg.spatialScale()
        if (!(c.segN >= max(cfg.minSamples, 4) && c.duration >= max(cfg.minDurationS, 0.08) &&
                c.travel * scale >= 0.04 && c.speed * scale >= 0.12)) {
            hits = 0
            return Pair(null, 0.0)
        }
        val p = m.predict(swipeFeatures(ts, x, y, c, palm, scale))
        if (p >= cfg.modelThreshold()) {
            if (hitDir == c.direction && hits > 0) hits++ else { hits = 1; hitT0 = t }
            hitDir = c.direction
            if (hits >= max(1, cfg.confirmFrames) && t - hitT0 >= cfg.confirmS - 1e-9) {
                hits = 0
                return Pair(ScrollEvent(c.direction, p, c.travel, c.speed, t), p)
            }
            return Pair(null, p)
        }
        hits = 0
        return Pair(null, p)
    }

    private fun evaluateRules(t: Double, c: SwipeCandidate): Pair<ScrollEvent?, Double> {
        val cfg = config
        val minTravel = cfg.minTravel(); val minSpeed = cfg.minSpeed()
        val score = 0.40 * clip01(c.travel / (1.5 * minTravel)) +
            0.25 * clip01(c.speed / (1.5 * minSpeed)) +
            0.25 * clip01((c.consistency - 0.5) / 0.5) +
            0.10 * clip01(c.domRatio / (2.0 * cfg.dominance))
        val passes = c.segN >= cfg.minSamples && c.duration >= cfg.minDurationS && c.travel >= minTravel &&
            c.speed >= minSpeed && c.consistency >= cfg.minConsistency && c.domRatio >= cfg.dominance &&
            score >= cfg.minConfidence
        return if (passes) Pair(ScrollEvent(c.direction, score, c.travel, c.speed, t), score) else Pair(null, score)
    }
}

data class CalibrationResult(val ok: Boolean, val jitter: Double = 0.0, val typicalTravel: Double = 0.0,
                             val calibratedTravel: Double? = null, val message: String = "")

/** Phase "still": hold the hand steady. Phase "swipe": swipe up/down a few times. */
class Calibrator(private val alpha: Double = 0.5, private val windowS: Double = 0.5) {
    var phase = "still"
        private set
    private val stillY = ArrayList<Double>()
    private val swipeT = ArrayList<Double>()
    private val swipeY = ArrayList<Double>()
    private var ema = Double.NaN

    fun beginSwipes() { phase = "swipe"; ema = Double.NaN }

    fun add(frame: HandFrame) {
        val lm = HandGeometry.validate(frame.landmarks) ?: return
        val y = HandGeometry.palmCenter(lm).second
        if (phase == "still") stillY.add(y) else {
            ema = if (ema.isNaN()) y else ema + alpha * (y - ema)
            swipeT.add(frame.t); swipeY.add(ema)
        }
    }

    fun result(): CalibrationResult {
        if (stillY.size < 20 || swipeY.size < 20)
            return CalibrationResult(false, message = "Not enough hand data. Keep your hand in view and try again.")
        val diffs = DoubleArray(stillY.size - 1) { stillY[it + 1] - stillY[it] }
        val mean = diffs.average()
        val jitter = sqrt(diffs.sumOf { (it - mean) * (it - mean) } / diffs.size) / sqrt(2.0)
        val ranges = DoubleArray(swipeY.size)
        var lo = 0
        for (i in swipeY.indices) {
            while (swipeT[i] - swipeT[lo] > windowS) lo++
            var mx = Double.NEGATIVE_INFINITY; var mn = Double.POSITIVE_INFINITY
            for (j in lo..i) { mx = max(mx, swipeY[j]); mn = min(mn, swipeY[j]) }
            ranges[i] = mx - mn
        }
        ranges.sort()
        val typical = ranges[min(ranges.size - 1, (0.9 * (ranges.size - 1)).toInt())]
        if (typical < max(0.06, 8 * jitter))
            return CalibrationResult(false, jitter, typical,
                message = "Swipes were too small or too shaky. Make larger, clearer movements.")
        val travel = clamp(max(0.5 * typical, 6 * jitter), 0.05, 0.35)
        return CalibrationResult(true, jitter, typical, travel,
            "Calibrated: swipe size %.2f, noise %.4f.".format(typical, jitter))
    }
}
