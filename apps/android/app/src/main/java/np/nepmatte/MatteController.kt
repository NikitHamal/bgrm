package np.nepmatte

import android.graphics.Bitmap
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Coordinates asynchronous model initialization, photo matting, cancellable background compositing,
 * and race-free disposal off the Android main thread.
 */
internal class MatteController(
    private val scope: CoroutineScope,
    initialBg: Int,
    private val engineFactory: suspend () -> MatteProcessor,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val nanoTime: () -> Long = System::nanoTime,
) {
    private val engineRef = AtomicReference<MatteProcessor?>(null)
    private val disposed = AtomicBoolean(false)

    private var initJob: Job? = null
    private var photoJob: Job? = null
    private var compositeJob: Job? = null

    private var source: Bitmap? = null
    private var alpha: FloatArray? = null

    var isReady by mutableStateOf(false)
        private set

    var selectedBg by mutableIntStateOf(initialBg)
        private set

    var result by mutableStateOf<Bitmap?>(null)
        private set

    var info by mutableStateOf("Loading model...")
        private set

    suspend fun initialize() {
        if (disposed.get() || engineRef.get() != null) return
        initJob = currentCoroutineContext()[Job]
        info = "Loading model..."
        try {
            val created = engineFactory()
            engineRef.set(created)
            if (disposed.get()) {
                engineRef.getAndSet(null)?.let { engine ->
                    withContext(NonCancellable + ioDispatcher) {
                        runCatching { engine.close() }
                    }
                }
                return
            }
            isReady = true
            info = "Pick a student photo"
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            isReady = false
            info = "Failed to load model: ${t.message ?: t::class.simpleName}"
        }
    }

    fun onPhotoSelected(decodeBitmap: () -> Bitmap): Job? {
        val currentEngine = engineRef.get() ?: return null
        if (disposed.get()) return null
        compositeJob?.cancel()
        val previousPhotoJob = photoJob
        val job = scope.launch {
            previousPhotoJob?.cancelAndJoin()
            info = "Removing background..."
            val t0 = nanoTime()
            val bgAtStart = selectedBg
            try {
                val (bmp, matte, composited) = withContext(defaultDispatcher) {
                    ensureActive()
                    val src = decodeBitmap()
                    ensureActive()
                    val a = currentEngine.alpha(src)
                    ensureActive()
                    val out = currentEngine.composite(src, a, bgAtStart)
                    Triple(src, a, out)
                }
                ensureActive()
                compositeJob?.cancel()
                source = bmp
                alpha = matte
                result = composited
                info = "Done in ${(nanoTime() - t0) / 1_000_000} ms (on-device)"
                if (selectedBg != bgAtStart) {
                    launchComposite(selectedBg)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                info = "Failed to process photo: ${t.message ?: t::class.simpleName}"
            }
        }
        photoJob = job
        return job
    }

    fun onSelectBackground(newBg: Int): Job? {
        selectedBg = newBg
        compositeJob?.cancel()
        return launchComposite(newBg)
    }

    private fun launchComposite(targetBg: Int): Job? {
        if (disposed.get()) return null
        val currentEngine = engineRef.get() ?: return null
        val currentSource = source ?: return null
        val currentAlpha = alpha ?: return null
        val job = scope.launch {
            try {
                val composited = withContext(defaultDispatcher) {
                    ensureActive()
                    currentEngine.composite(currentSource, currentAlpha, targetBg)
                }
                ensureActive()
                if (selectedBg == targetBg && !disposed.get()) {
                    result = composited
                }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                info = "Failed to composite background: ${t.message ?: t::class.simpleName}"
            }
        }
        compositeJob = job
        return job
    }

    fun dispose(): Job? {
        if (!disposed.compareAndSet(false, true)) return null
        val init = initJob
        val photo = photoJob
        val composite = compositeJob
        composite?.cancel()
        photo?.cancel()
        init?.cancel()
        return CoroutineScope(SupervisorJob() + ioDispatcher).launch {
            init?.join()
            photo?.join()
            composite?.join()
            engineRef.getAndSet(null)?.let { engine ->
                runCatching { engine.close() }
            }
        }
    }
}
