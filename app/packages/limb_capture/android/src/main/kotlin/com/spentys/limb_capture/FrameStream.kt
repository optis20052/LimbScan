package com.spentys.limb_capture

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/** The walk-around scan's frame stream: small grey copies of the camera frames, ~10 a second, each named by its capture
 *  time in the motion sensors' clock (`f_<frame.timestamp>.jpg`), as the sensor sees them (landscape). The server
 *  places each on the photos' model (limbscan/frames.py): a dense camera path, from which the motion sensors give the
 *  size with gravity as the ruler (limbscan/viscale.py). No AR tracking involved. */
class FrameStream(private val dir: File, @Volatile var periodNs: Long = 100_000_000L, private val targetW: Int = 640) {
    private val exec = Executors.newSingleThreadExecutor()
    private val pending = AtomicInteger(0)
    private var lastT = 0L
    private var metaWritten = false
    // one line per kept frame: when its exposure started and how long the sensor took to read it out. A picture is
    // taken over exposure + readout (tens of ms): the camera's position in it is that of the middle of that span, not
    // of the timestamp, and the span changes with the light. Without it the size from a wave was off by up to 10 %.
    private val times = File(dir.apply { mkdirs() }, "frames.csv").bufferedWriter().apply {
        write("t_ns,sensor_ts,exposure_ns,skew_ns,focus_dpt,af_state\n")
    }
    val count = AtomicInteger(0)
    private val free = java.util.ArrayDeque<ByteArray>()  // reused full-size luma copies (12 MB each at 4000x3000)

    private fun take(n: Int): ByteArray = synchronized(free) { free.pollFirst()?.takeIf { it.size == n } } ?: ByteArray(n)
    private fun give(b: ByteArray) { synchronized(free) { if (free.size < 4) free.addLast(b) } }

    /** True when a frame taken at [t] (ns) should be kept: one per period, and never more than 4 waiting. */
    fun wants(t: Long) = t - lastT >= periodNs && pending.get() < 4

    /** Copies the luma plane (on the caller's thread: ~1 ms), then shrinks and encodes it on the stream's own thread.
     *  f, c, dims: the CPU image's intrinsics (focal length, principal point, size in pixels). */
    fun offer(image: Image, t: Long, f: FloatArray, c: FloatArray, dims: IntArray, info: FrameInfo,
              camera: Map<String, Any> = emptyMap()) {
        lastT = t
        synchronized(times) {
            times.write("$t,${info.sensorTs},${info.exposureNs},${info.skewNs},${info.focus},${info.afState}\n")
        }
        val w = image.width; val h = image.height
        val plane = image.planes[0]; val buf = plane.buffer; val rs = plane.rowStride; val ps = plane.pixelStride
        val raw = take(w * h)
        if (ps == 1) {
            for (row in 0 until h) { buf.position(row * rs); buf.get(raw, row * w, w) }
        } else {
            for (row in 0 until h) for (col in 0 until w) raw[row * w + col] = buf.get(row * rs + col * ps)
        }
        val k = maxOf(1, Math.round(w / targetW.toFloat()))
        if (!metaWritten) {
            metaWritten = true
            // box-averaged by k: pixel centres x' = (x + 0.5) / k - 0.5; the image keeps whole k x k blocks, even sizes
            val ow = (w / k) and 1.inv(); val oh = (h / k) and 1.inv()
            val sx = dims[0].toFloat() / w; val sy = dims[1].toFloat() / h  // (intrinsics are for dims; normally = w x h)
            val m = JSONObject()
                .put("w", ow).put("h", oh)
                .put("K", JSONArray(listOf(f[0] / sx / k, f[1] / sy / k, (c[0] / sx + 0.5) / k - 0.5, (c[1] / sy + 0.5) / k - 0.5)))
                .put("source", JSONArray(listOf(w, h))).put("factor", k)
            for ((key, v) in camera) m.put(key, v)
            File(dir, "frames.json").writeText(m.toString())
        }
        pending.incrementAndGet()
        exec.execute {
            try { encode(raw, w, h, k, t) } catch (e: Throwable) {
                android.util.Log.w("LimbCapture", "stream frame failed: $e")
            } finally { give(raw); pending.decrementAndGet() }
        }
    }

    private fun encode(raw: ByteArray, w: Int, h: Int, k: Int, t: Long) {
        val ow = (w / k) and 1.inv(); val oh = (h / k) and 1.inv()
        val nv21 = ByteArray(ow * oh * 3 / 2)
        val kk = k * k
        for (r in 0 until oh) {
            val r0 = r * k
            for (cc in 0 until ow) {
                val c0 = cc * k
                var s = 0
                for (dy in 0 until k) {
                    val base = (r0 + dy) * w + c0
                    for (dx in 0 until k) s += raw[base + dx].toInt() and 0xff
                }
                nv21[r * ow + cc] = (s / kk).toByte()
            }
        }
        java.util.Arrays.fill(nv21, ow * oh, nv21.size, 128.toByte())  // no colour
        FileOutputStream(File(dir, "f_$t.jpg")).use {
            YuvImage(nv21, ImageFormat.NV21, ow, oh, null).compressToJpeg(Rect(0, 0, ow, oh), 85, it)
        }
        count.incrementAndGet()
    }

    /** Waits for the last frames to be written. Call off the main thread. */
    fun stop() {
        exec.shutdown()
        exec.awaitTermination(15, TimeUnit.SECONDS)
        synchronized(times) { times.close() }
    }
}

/** What the camera says about one frame (ARCore image metadata; -1 / NaN where the phone does not report it). */
class FrameInfo(val sensorTs: Long = -1, val exposureNs: Long = -1, val skewNs: Long = -1, val focus: Float = Float.NaN,
                val afState: Int = -1)
