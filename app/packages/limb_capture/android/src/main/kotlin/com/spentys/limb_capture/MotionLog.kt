package com.spentys.limb_capture

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import com.google.ar.core.Pose
import java.io.File
import java.io.PrintWriter
import java.util.zip.GZIPOutputStream

/** The phone's raw motion during a scan, for the server to check the model's size against the accelerometer: it does not
 *  depend on the size ARCore settled on when tracking started. Lines: `a|g t x y z` (m/s2, rad/s) and
 *  `p t tx ty tz qx qy qz qw` (camera pose, ARCore world); t in nanoseconds. */
class MotionLog(context: Context, private val file: File) : SensorEventListener {
    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val thread = HandlerThread("motion").apply { start() }
    private val out = PrintWriter(GZIPOutputStream(file.outputStream().buffered()).bufferedWriter())
    private var open = true

    init {
        val handler = Handler(thread.looper)
        val accel = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED) ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val gyro = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED) ?: sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        accel?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST, handler) }
        gyro?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST, handler) }
    }

    override fun onSensorChanged(e: SensorEvent) {
        val tag = when (e.sensor.type) {
            Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_ACCELEROMETER_UNCALIBRATED -> 'a'
            else -> 'g'
        }
        synchronized(this) { if (open) out.println("$tag ${e.timestamp} ${e.values[0]} ${e.values[1]} ${e.values[2]}") }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    fun pose(t: Long, p: Pose) {
        synchronized(this) {
            if (open) out.println("p $t ${p.tx()} ${p.ty()} ${p.tz()} ${p.qx()} ${p.qy()} ${p.qz()} ${p.qw()}")
        }
    }

    /** Ends the log; returns its path. */
    fun stop(): String {
        sm.unregisterListener(this)
        synchronized(this) { open = false; out.close() }
        thread.quitSafely()
        return file.path
    }
}
