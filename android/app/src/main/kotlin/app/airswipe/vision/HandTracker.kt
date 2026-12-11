package app.airswipe.vision

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker

/** MediaPipe Hand Landmarker (CPU). Inference is local; frames are never stored. */
class HandTracker(context: Context, modelAsset: String = MODEL_ASSET) : AutoCloseable {
    private val landmarker: HandLandmarker
    private var lastTs = -1L

    init {
        val base = BaseOptions.builder()
            .setModelAssetPath(modelAsset)
            .setDelegate(Delegate.CPU)
            .build()
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.VIDEO)
            .setNumHands(1)
            .setMinHandDetectionConfidence(0.5f)
            .setMinHandPresenceConfidence(0.5f)
            .setMinTrackingConfidence(0.5f)
            .build()
        landmarker = HandLandmarker.createFromOptions(context.applicationContext, options)
    }

    /** Returns 21 interleaved x,y values (size 42) in upright image coordinates, or null. */
    fun detect(bitmap: Bitmap, timestampMs: Long): DoubleArray? {
        val ts = if (timestampMs <= lastTs) lastTs + 1 else timestampMs
        lastTs = ts
        val result = landmarker.detectForVideo(BitmapImageBuilder(bitmap).build(), ts)
        val hand = result.landmarks().firstOrNull() ?: return null
        if (hand.size < 21) return null
        val out = DoubleArray(42)
        for (i in 0 until 21) {
            out[2 * i] = hand[i].x().toDouble()
            out[2 * i + 1] = hand[i].y().toDouble()
        }
        return out
    }

    override fun close() {
        runCatching { landmarker.close() }
    }

    companion object {
        const val MODEL_ASSET = "hand_landmarker.task"
    }
}
