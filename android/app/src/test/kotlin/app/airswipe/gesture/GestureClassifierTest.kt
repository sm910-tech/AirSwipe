package app.airswipe.gesture

import app.airswipe.gesture.SyntheticHand.Stream
import app.airswipe.gesture.SyntheticHand.events
import app.airswipe.gesture.SyntheticHand.run
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GestureClassifierTest {
    @Test fun upwardSwipeIsRecognised() {
        val ev = events(run(GestureClassifier(), Stream(y = 0.65).hold(0.4).move(0.0, -0.30, 0.30).hold(0.4).frames))
        assertEquals(1, ev.size); assertEquals(SwipeDirection.UP, ev[0].direction)
        assertTrue(ev[0].confidence in 0.55..1.0)
    }

    @Test fun downwardSwipeIsRecognised() {
        val ev = events(run(GestureClassifier(), Stream(y = 0.35).hold(0.4).move(0.0, 0.30, 0.30).hold(0.4).frames))
        assertEquals(listOf(SwipeDirection.DOWN), ev.map { it.direction })
    }

    @Test fun smallMovementRejected() {
        val s = Stream().hold(0.3).move(0.0, -0.04, 0.25).hold(0.3).move(0.0, 0.04, 0.25).hold(0.3)
        assertEquals(0, events(run(GestureClassifier(), s.frames)).size)
    }

    @Test fun slowDriftAndHorizontalAndDiagonalRejected() {
        assertEquals(0, events(run(GestureClassifier(), Stream(y = 0.7).hold(0.3).drift(-0.25, 3.0).hold(0.3).frames)).size)
        assertEquals(0, events(run(GestureClassifier(), Stream(x = 0.3).hold(0.3).move(0.35, 0.0, 0.3).hold(0.3).frames)).size)
        assertEquals(0, events(run(GestureClassifier(), Stream(x = 0.3, y = 0.6).hold(0.3).move(0.3, -0.25, 0.3).hold(0.3).frames)).size)
    }

    @Test fun jitterNeverTriggers() {
        for (seed in 0L until 5L) {
            assertEquals(0, events(run(GestureClassifier(), Stream(noise = 0.006, seed = seed).hold(8.0).frames)).size)
            assertEquals(0, events(run(GestureClassifier(), Stream(noise = 0.02, seed = seed).hold(8.0).frames)).size)
        }
    }

    @Test fun singleNoisyFrameDoesNotTrigger() {
        val s = Stream().hold(0.5).raw(SyntheticHand.make(0.5, 0.15)).raw(SyntheticHand.make(0.5, 0.5)).hold(0.5)
        assertEquals(0, events(run(GestureClassifier(), s.frames)).size)
    }

    @Test fun shortDropoutBridgedLongLossResets() {
        val c = GestureClassifier()
        val r = run(c, Stream(y = 0.65).hold(0.4).move(0.0, -0.12, 0.12).gap(0.1).move(0.0, -0.18, 0.12).hold(0.2).frames)
        assertTrue(r.any { it.state == GestureState.SIGNAL_LOST })
        val c2 = GestureClassifier()
        val r2 = run(c2, Stream(y = 0.7).hold(0.4).gap(0.6).jumpTo(0.5, 0.3).hold(0.5).frames)
        assertEquals(0, events(r2).size); assertTrue(r2.any { it.handLeftFrame })
    }

    @Test fun cooldownAndReturnStroke() {
        val s = Stream(y = 0.7).hold(0.3).move(0.0, -0.30, 0.25).hold(0.2).jumpTo(0.5, 0.7).hold(0.15).move(0.0, -0.30, 0.25).hold(0.1)
        assertEquals(1, events(run(GestureClassifier(), s.frames)).size)
        val s2 = Stream(y = 0.7).hold(0.3).move(0.0, -0.30, 0.25).move(0.0, 0.30, 0.3).hold(0.5)
        assertEquals(listOf(SwipeDirection.UP), events(run(GestureClassifier(), s2.frames)).map { it.direction })
        val s3 = Stream(y = 0.7).hold(0.3).move(0.0, -0.30, 0.25).hold(0.3).jumpTo(0.5, 0.7).hold(0.9).move(0.0, -0.30, 0.25).hold(0.3)
        assertEquals(2, events(run(GestureClassifier(), s3.frames)).size)
    }

    @Test fun invalidLandmarksIgnoredAndRecovered() {
        val bad = listOf<DoubleArray?>(DoubleArray(40), DoubleArray(42) { Double.NaN }, DoubleArray(42) { Double.POSITIVE_INFINITY },
            DoubleArray(42) { 5.0 }, DoubleArray(42) { 0.5 })
        for (b in bad) {
            val res = GestureClassifier().update(HandFrame(1.0, b))
            assertEquals(GestureState.INVALID, res.state); assertEquals(null, res.event)
        }
        val s = Stream(y = 0.65).hold(0.2).raw(DoubleArray(42) { Double.NaN }).raw(null).hold(0.4).move(0.0, -0.30, 0.3).hold(0.2)
        assertEquals(1, events(run(GestureClassifier(), s.frames)).size)
    }

    @Test fun nonMonotonicTimestampsIgnored() {
        val c = GestureClassifier()
        c.update(HandFrame(5.0, SyntheticHand.make(0.5, 0.5)))
        val r = c.update(HandFrame(4.0, SyntheticHand.make(0.5, 0.1)))
        assertEquals(null, r.event); assertTrue(r.reason.contains("non-monotonic"))
    }

    @Test fun proximityUnavailableNeverBlocks() {
        val c = GestureClassifier(GestureConfig(proximityMode = ProximityMode.NEAR_PAUSES))
        c.setProximity(null); assertTrue(c.active)
        assertEquals(1, events(run(c, Stream(y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.2).frames)).size)
    }

    @Test fun nearPausesThenFarResumes() {
        val c = GestureClassifier(GestureConfig(proximityMode = ProximityMode.NEAR_PAUSES))
        c.setProximity(true)
        val s = Stream(y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.3)
        val r = run(c, s.frames)
        assertEquals(0, events(r).size); assertEquals(GestureState.PROXIMITY_PAUSED, r.last().state)
        c.setProximity(false)
        assertEquals(1, events(run(c, Stream(t = s.t, y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.2).frames)).size)
    }

    @Test fun nearActivatesRequiresNear() {
        val c = GestureClassifier(GestureConfig(proximityMode = ProximityMode.NEAR_ACTIVATES))
        c.setProximity(false)
        val s = Stream(y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.3)
        assertEquals(0, events(run(c, s.frames)).size)
        c.setProximity(true)
        assertEquals(1, events(run(c, Stream(t = s.t, y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.2).frames)).size)
    }

    @Test fun openPalmPausesAndFistResumes() {
        val c = GestureClassifier()
        val s = Stream(y = 0.65, pose = "open").hold(1.0)
        run(c, s.frames); assertTrue(c.paused)
        val s2 = Stream(t = s.t, y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.3)
        assertEquals(0, events(run(c, s2.frames)).size)
        val s3 = Stream(t = s2.t, y = 0.65, pose = "fist").hold(1.0)
        run(c, s3.frames); assertFalse(c.paused)
        assertEquals(1, events(run(c, Stream(t = s3.t, y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.2).frames)).size)
    }

    @Test fun briefOrSingleFramePalmDoesNotPause() {
        val c = GestureClassifier()
        run(c, Stream(pose = "open").hold(0.3).frames); assertFalse(c.paused)
        val c2 = GestureClassifier()
        run(c2, Stream().hold(0.5).raw(SyntheticHand.make(0.5, 0.5, "open")).hold(0.5).frames); assertFalse(c2.paused)
    }

    @Test fun poseClassificationIsRotationInvariant() {
        for (a in doubleArrayOf(0.0, 0.6, -0.9, 1.57, 3.0)) {
            assertEquals(Pose.OPEN_PALM, HandGeometry.classifyPose(SyntheticHand.make(0.5, 0.5, "open", angle = a)))
            assertEquals(Pose.FIST, HandGeometry.classifyPose(SyntheticHand.make(0.5, 0.5, "fist", angle = a)))
            assertEquals(Pose.OTHER, HandGeometry.classifyPose(SyntheticHand.make(0.5, 0.5, "point", angle = a)))
        }
    }

    @Test fun sensitivityChangesThreshold() {
        fun frames() = Stream(y = 0.6).hold(0.3).move(0.0, -0.14, 0.3).hold(0.3).frames
        // rule fallback: strict rejects, eager accepts
        assertEquals(0, events(run(GestureClassifier(GestureConfig(sensitivity = 0.1), null), frames())).size)
        assertEquals(1, events(run(GestureClassifier(GestureConfig(sensitivity = 0.95), null), frames())).size)
        // learned model: sensitivity can only make it stricter, and a tiny movement never fires
        val strict = events(run(GestureClassifier(GestureConfig(sensitivity = 0.1)), frames())).size
        val eager = events(run(GestureClassifier(GestureConfig(sensitivity = 0.95)), frames())).size
        assertEquals(1, eager); assertTrue(strict <= eager)
        val tiny = Stream(y = 0.6).hold(0.3).move(0.0, -0.05, 0.3).hold(0.3).frames
        assertEquals(0, events(run(GestureClassifier(GestureConfig(sensitivity = 1.0)), tiny)).size)
    }

    @Test fun learnedModelMatchesPythonReference() {
        assertTrue(GestureClassifier().usesLearnedModel)
        assertTrue(ParityVectors.all.size >= 10)
        for (v in ParityVectors.all) {
            val c = findCandidate(v.ts, v.xs, v.ys)!!
            val f = swipeFeatures(v.ts, v.xs, v.ys, c, 0.12, 1.0)
            for (i in f.indices) assertTrue("feature $i: ${f[i]} vs ${v.features[i]}", Math.abs(f[i] - v.features[i]) <= 1e-6 * (1 + Math.abs(v.features[i])))
            val p = DefaultMotionModel.model.predict(f)
            assertTrue("p $p vs ${v.probability}", Math.abs(p - v.probability) < 1e-6)
        }
    }

    @Test fun learnedAndRulesBothHandleBasicSwipes() {
        for (model in listOf<MotionModel?>(DefaultMotionModel.model, null)) {
            val up = events(run(GestureClassifier(GestureConfig(), model), Stream(y = 0.65).hold(0.4).move(0.0, -0.30, 0.3).hold(0.4).frames))
            assertEquals(listOf(SwipeDirection.UP), up.map { it.direction })
            val dn = events(run(GestureClassifier(GestureConfig(), model), Stream(y = 0.35).hold(0.4).move(0.0, 0.30, 0.3).hold(0.4).frames))
            assertEquals(listOf(SwipeDirection.DOWN), dn.map { it.direction })
            assertEquals(0, events(run(GestureClassifier(GestureConfig(), model), Stream(noise = 0.006).hold(6.0).frames)).size)
        }
    }

    @Test fun calibrationMeasuresAndAppliesToSmallUser() {
        val cal = Calibrator()
        val s = Stream(y = 0.65, noise = 0.002).hold(2.0)
        s.frames.forEach { cal.add(it) }
        cal.beginSwipes()
        val s2 = Stream(t = s.t, y = 0.65, noise = 0.002)
        repeat(4) { s2.move(0.0, -0.14, 0.3).hold(0.15).move(0.0, 0.14, 0.3).hold(0.15) }
        s2.frames.forEach { cal.add(it) }
        val res = cal.result()
        assertTrue(res.ok); assertNotNull(res.calibratedTravel); assertTrue(res.calibratedTravel!! < 0.1)
        val cfg = GestureConfig(calibratedTravel = res.calibratedTravel)
        for (model in listOf<MotionModel?>(DefaultMotionModel.model, null)) {
            val ev = events(run(GestureClassifier(cfg, model), Stream(y = 0.6).hold(0.3).move(0.0, -0.14, 0.3).hold(0.3).frames))
            assertEquals(1, ev.size)
        }
        assertFalse(Calibrator().result().ok)
    }

    @Test fun eventsMatchThePythonEngineOnSimulatedSessions() {
        var totalEvents = 0
        for (case in EventParity.all) {
            val (ts, xs, ys) = case.data
            for ((label, model, expected) in listOf(
                Triple("learned", DefaultMotionModel.model as MotionModel?, case.learned),
                Triple("rules", null as MotionModel?, case.rules))) {
                val clf = GestureClassifier(GestureConfig(), model)
                val got = ArrayList<Pair<Double, Int>>()
                for (k in ts.indices) {
                    val lm = if (xs[k].isNaN()) null else SyntheticHand.make(xs[k], ys[k], "point", 0.12)
                    val r = clf.update(HandFrame(ts[k], lm))
                    r.event?.let { got.add(Pair(ts[k], if (it.direction == SwipeDirection.UP) 1 else 0)) }
                }
                assertEquals("${case.name} [$label] events", expected.map { it.second }, got.map { it.second })
                for (i in got.indices) assertTrue("${case.name} [$label] time", Math.abs(got[i].first - expected[i].first) < 1e-9)
                totalEvents += got.size
            }
        }
        assertTrue("parity corpus must contain real events", totalEvents >= 20)
    }
}
