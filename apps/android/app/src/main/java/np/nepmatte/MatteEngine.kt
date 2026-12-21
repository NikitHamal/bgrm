package np.nepmatte

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

interface MatteProcessor : AutoCloseable {
    fun alpha(src: Bitmap): FloatArray
    fun composite(src: Bitmap, alpha: FloatArray, bg: Int?): Bitmap
}

/**
 * On-device matting with ONNX Runtime Mobile. Model I/O contract (see nepmatte/export.py):
 *   input  "image": float32 [1,3,H,W], RGB 0..255 (normalisation baked into the graph)
 *   output "alpha": float32 [1,1,H,W], 0..1
 * Model files are static-shape: nepmatte_s1_512x384.fp16.onnx etc. (put in app/src/main/assets/).
 */
class MatteEngine(context: Context, assetName: String = "nepmatte_s1_512x384.fp16.onnx", useNnapi: Boolean = false) : MatteProcessor {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val closed = AtomicBoolean(false)
    val h: Int
    val w: Int

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(min(4, Runtime.getRuntime().availableProcessors()))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // XNNPACK is the reliable fast path on low-end ARM CPUs; NNAPI is opt-in (vendor drivers vary a lot).
            if (useNnapi) runCatching { addNnapi() } else runCatching { addXnnpack(mapOf("intra_op_num_threads" to "2")) }
        }
        val bytes = context.assets.open(assetName).use { it.readBytes() }
        session = env.createSession(bytes, opts)
        val shape = (session.inputInfo["image"]!!.info as ai.onnxruntime.TensorInfo).shape
        h = shape[2].toInt(); w = shape[3].toInt()
    }

    /** Returns alpha (0..1) at the *source bitmap* resolution. */
    override fun alpha(src: Bitmap): FloatArray {
        val s = min(h.toFloat() / src.height, w.toFloat() / src.width)
        val nh = max(1, (src.height * s).roundToInt()); val nw = max(1, (src.width * s).roundToInt())
        val top = (h - nh) / 2; val left = (w - nw) / 2
        val small = Bitmap.createScaledBitmap(src, nw, nh, true)
        val px = IntArray(nw * nh).also { small.getPixels(it, 0, nw, 0, 0, nw, nh) }
        val n = h * w
        val buf = FloatBuffer.allocate(3 * n)
        // letterbox with edge replication
        for (y in 0 until h) for (x in 0 until w) {
            val sy = (y - top).coerceIn(0, nh - 1); val sx = (x - left).coerceIn(0, nw - 1)
            val c = px[sy * nw + sx]
            val i = y * w + x
            buf.put(i, Color.red(c).toFloat()); buf.put(n + i, Color.green(c).toFloat()); buf.put(2 * n + i, Color.blue(c).toFloat())
        }
        val out = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, h.toLong(), w.toLong())).use { t ->
            session.run(mapOf("image" to t)).use { r -> (r[0].value as Array<Array<Array<FloatArray>>>)[0][0] }
        }
        // crop + bilinear upsample to source size
        val a = FloatArray(src.width * src.height)
        for (y in 0 until src.height) {
            val fy = ((y + 0.5f) * nh / src.height - 0.5f).coerceIn(0f, nh - 1f); val y0 = fy.toInt(); val y1 = min(nh - 1, y0 + 1); val wy = fy - y0
            for (x in 0 until src.width) {
                val fx = ((x + 0.5f) * nw / src.width - 0.5f).coerceIn(0f, nw - 1f); val x0 = fx.toInt(); val x1 = min(nw - 1, x0 + 1); val wx = fx - x0
                val v00 = out[top + y0][left + x0]; val v01 = out[top + y0][left + x1]
                val v10 = out[top + y1][left + x0]; val v11 = out[top + y1][left + x1]
                a[y * src.width + x] = ((v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy).coerceIn(0f, 1f)
            }
        }
        return a
    }

    /** Composite on a flat colour (ARGB int) or transparent (bg == null). Cheap edge decontamination: pull edge colours toward the interior. */
    override fun composite(src: Bitmap, alpha: FloatArray, bg: Int?): Bitmap = Companion.composite(src, alpha, bg)

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            session.close()
        }
    }

    companion object {
        /**
         * Creates a [MatteEngine] on [dispatcher] (default [Dispatchers.IO]) and releases the
         * [OrtSession] cleanly if the coroutine is cancelled during startup or before resumption.
         */
        suspend fun create(
            context: Context,
            assetName: String = "nepmatte_s1_512x384.fp16.onnx",
            useNnapi: Boolean = false,
            dispatcher: CoroutineDispatcher = Dispatchers.IO,
        ): MatteEngine {
            val appContext = context.applicationContext ?: context
            return createSafelyOnDispatcher(dispatcher) {
                MatteEngine(appContext, assetName, useNnapi)
            }
        }

        internal suspend fun <T : AutoCloseable> createSafelyOnDispatcher(
            dispatcher: CoroutineDispatcher,
            factory: () -> T,
        ): T {
            val created = AtomicReference<T?>(null)
            try {
                return withContext(dispatcher) {
                    ensureActive()
                    val instance = factory()
                    created.set(instance)
                    if (!isActive) {
                        created.getAndSet(null)?.let { runCatching { it.close() } }
                        ensureActive()
                    }
                    instance
                }
            } catch (t: Throwable) {
                created.getAndSet(null)?.let { instance ->
                    withContext(NonCancellable + dispatcher) {
                        runCatching { instance.close() }
                    }
                }
                throw t
            }
        }

        /** Composite on a flat colour (ARGB int) or transparent (bg == null). Cheap edge decontamination: pull edge colours toward the interior. */
        fun composite(src: Bitmap, alpha: FloatArray, bg: Int?): Bitmap {
            val w = src.width; val h = src.height
            val px = IntArray(w * h).also { src.getPixels(it, 0, w, 0, 0, w, h) }
            val outPx = IntArray(w * h)
            for (i in px.indices) {
                val a = alpha[i]; val c = px[i]
                if (bg == null) { outPx[i] = Color.argb((a * 255).roundToInt(), Color.red(c), Color.green(c), Color.blue(c)); continue }
                val r = (a * Color.red(c) + (1 - a) * Color.red(bg)).roundToInt()
                val g = (a * Color.green(c) + (1 - a) * Color.green(bg)).roundToInt()
                val b = (a * Color.blue(c) + (1 - a) * Color.blue(bg)).roundToInt()
                outPx[i] = Color.rgb(r, g, b)
            }
            return Bitmap.createBitmap(outPx, w, h, Bitmap.Config.ARGB_8888)
        }
    }
}
