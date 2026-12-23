package com.spentys.limb_capture

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread

/** Which way the back camera looks, from the phone's own gyro + gravity fusion (TYPE_GAME_ROTATION_VECTOR: no compass,
 *  no camera, so it works when AR tracking does not). For the walk-around scan's progress ring. Events (<= 30 a second):
 *  `{type: orient, fwd: [x, y, z], up: [x, y, z], rate: rad/s, shake: m/s2, t: ns}` in a world frame with z up (the
 *  heading drifts slowly; only changes within one scan matter); shake: how hard the phone is moved (~0.5 s rms). */
class Orientation(context: Context, private val emit: (Map<String, Any>) -> Unit) : SensorEventListener {
    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val thread = HandlerThread("orient").apply { start() }
    private val r = FloatArray(9)
    private var prevT = 0L
    private var prevQ: FloatArray? = null
    private var lastEmit = 0L
    private var rate = 0.0

    private var shake2 = 0.0  // smoothed squared acceleration (gravity removed), m2/s4
    private var shakeT = 0L

    init {
        val h = Handler(thread.looper)
        val s = sm.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) ?: sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        s?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, h) }
        sm.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, h) }
    }

    override fun onSensorChanged(e: SensorEvent) {
        if (e.sensor.type == Sensor.TYPE_LINEAR_ACCELERATION) {
            // how hard the phone is being moved (the walk-around scan's wave step): ~0.5 s average
            val a2 = (e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble()
            val dt = if (shakeT == 0L) 0.0 else ((e.timestamp - shakeT) * 1e-9).coerceIn(0.0, 0.2)
            shakeT = e.timestamp
            val k = dt / 0.5
            shake2 += k.coerceAtMost(1.0) * (a2 - shake2)
            return
        }
        val q = FloatArray(4)
        SensorManager.getQuaternionFromVector(q, e.values)  // w, x, y, z
        val prev = prevQ
        if (prev != null && e.timestamp > prevT) {
            // angle between successive orientations, smoothed: how fast the phone turns
            val dot = Math.abs(q[0] * prev[0] + q[1] * prev[1] + q[2] * prev[2] + q[3] * prev[3]).coerceAtMost(1f)
            val w = 2.0 * Math.acos(dot.toDouble()) / ((e.timestamp - prevT) * 1e-9)
            rate = 0.8 * rate + 0.2 * w
        }
        prevQ = q; prevT = e.timestamp
        if (e.timestamp - lastEmit < 33_000_000L) return
        lastEmit = e.timestamp
        SensorManager.getRotationMatrixFromVector(r, e.values)  // device -> world (x east-ish, y north-ish, z up)
        // back camera looks along the device's -z; the device's y is the top of the phone
        val fwd = listOf(-r[2].toDouble(), -r[5].toDouble(), -r[8].toDouble())
        val up = listOf(r[1].toDouble(), r[4].toDouble(), r[7].toDouble())
        emit(mapOf("type" to "orient", "fwd" to fwd, "up" to up, "rate" to rate, "shake" to Math.sqrt(shake2), "t" to e.timestamp))
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    fun stop() {
        sm.unregisterListener(this)
        thread.quitSafely()
    }
}
