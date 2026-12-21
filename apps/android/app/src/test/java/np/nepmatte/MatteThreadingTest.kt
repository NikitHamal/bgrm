package np.nepmatte

import android.graphics.Bitmap
import android.graphics.Color
import java.io.FileNotFoundException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.math.roundToInt

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28])
class MatteThreadingTest {

    private fun newNamedDispatcher(name: String) =
        Executors.newSingleThreadExecutor { r -> Thread(r, name).apply { isDaemon = true } }
            .asCoroutineDispatcher()

    private fun makeSourceBitmap(): Bitmap {
        val pixels = intArrayOf(
            Color.rgb(200, 100, 50),
            Color.rgb(40, 220, 120),
            Color.rgb(10, 20, 240),
            Color.rgb(255, 255, 0),
        )
        return Bitmap.createBitmap(pixels, 2, 2, Bitmap.Config.ARGB_8888)
    }

    @Test
    fun compositePreservesExactOpaqueAndTransparentPixels() {
        val src = makeSourceBitmap()
        val alpha = floatArrayOf(0.0f, 0.25f, 0.75f, 1.0f)
        val bg = 0xFF1C4ABE.toInt()

        val opaqueOut = MatteEngine.composite(src, alpha, bg)
        assertEquals(Bitmap.Config.ARGB_8888, opaqueOut.config)
        assertEquals(2, opaqueOut.width)
        assertEquals(2, opaqueOut.height)

        val srcPx = IntArray(4).also { src.getPixels(it, 0, 2, 0, 0, 2, 2) }
        val opaquePx = IntArray(4).also { opaqueOut.getPixels(it, 0, 2, 0, 0, 2, 2) }
        for (i in srcPx.indices) {
            val a = alpha[i]
            val c = srcPx[i]
            val expectedR = (a * Color.red(c) + (1 - a) * Color.red(bg)).roundToInt()
            val expectedG = (a * Color.green(c) + (1 - a) * Color.green(bg)).roundToInt()
            val expectedB = (a * Color.blue(c) + (1 - a) * Color.blue(bg)).roundToInt()
            assertEquals("Opaque pixel $i mismatch", Color.rgb(expectedR, expectedG, expectedB), opaquePx[i])
        }

        val transparentOut = MatteEngine.composite(src, alpha, null)
        assertEquals(Bitmap.Config.ARGB_8888, transparentOut.config)
        val transparentPx = IntArray(4).also { transparentOut.getPixels(it, 0, 2, 0, 0, 2, 2) }
        for (i in srcPx.indices) {
            val a = alpha[i]
            val c = srcPx[i]
            val expected = Color.argb((a * 255).roundToInt(), Color.red(c), Color.green(c), Color.blue(c))
            assertEquals("Transparent pixel $i mismatch", expected, transparentPx[i])
        }
    }

    @Test
    fun initializationRunsOffMainThreadAndHandlesErrors() {
        runBlocking {
        val mainDispatcher = newNamedDispatcher("test-main")
        val ioDispatcher = newNamedDispatcher("test-io")
        val defaultDispatcher = newNamedDispatcher("test-default")
        val scope = CoroutineScope(SupervisorJob() + mainDispatcher)
        try {
            val initThread = AtomicReference<String>()
            val gate = CompletableDeferred<Unit>()
            val fakeEngine = FakeMatteProcessor()

            val controller = MatteController(
                scope = scope,
                initialBg = 0xFFFFFFFF.toInt(),
                engineFactory = {
                    withContext(ioDispatcher) {
                        initThread.set(Thread.currentThread().name)
                        gate.await()
                        fakeEngine
                    }
                },
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
            )

            assertFalse(controller.isReady)
            assertEquals("Loading model...", controller.info)

            val initJob = scope.launch { controller.initialize() }
            gate.complete(Unit)
            initJob.join()

            assertTrue("Expected test-io thread, got: ${initThread.get()}", initThread.get().startsWith("test-io"))
            assertTrue(controller.isReady)
            assertEquals("Pick a student photo", controller.info)

            controller.dispose()?.join()
            assertEquals(1, fakeEngine.closeCount.get())

            // Error path: missing model asset surfaces clear status without crashing
            val failingController = MatteController(
                scope = scope,
                initialBg = 0xFFFFFFFF.toInt(),
                engineFactory = {
                    withContext(ioDispatcher) {
                        throw FileNotFoundException("nepmatte_s1_512x384.fp16.onnx")
                    }
                },
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
            )

            scope.launch { failingController.initialize() }.join()
            assertFalse(failingController.isReady)
            assertTrue(
                "Expected error message in info, got: ${failingController.info}",
                failingController.info.contains("Failed to load model") &&
                    failingController.info.contains("nepmatte_s1_512x384.fp16.onnx"),
            )
            failingController.dispose()?.join()
        } finally {
            scope.cancel()
            mainDispatcher.close()
            ioDispatcher.close()
            defaultDispatcher.close()
        }
        }
    }

    @Test
    fun photoSelectionAndSwatchTapsRunOffMainThreadAndCancelSupersededJobs() {
        runBlocking {
        val mainDispatcher = newNamedDispatcher("test-main")
        val ioDispatcher = newNamedDispatcher("test-io")
        val defaultDispatcher = newNamedDispatcher("test-default")
        val scope = CoroutineScope(SupervisorJob() + mainDispatcher)
        try {
            val decodeThread = AtomicReference<String>()
            val alphaThread = AtomicReference<String>()
            val compositeThreads = CopyOnWriteArrayList<String>()
            val firstSwatchStarted = CountDownLatch(1)
            val releaseFirstSwatch = CountDownLatch(1)

            val white = 0xFFFFFFFF.toInt()
            val blue = 0xFF1C4ABE.toInt()
            val sky = 0xFF6EA0EB.toInt()
            val red = 0xFFC81419.toInt()

            val fakeEngine = FakeMatteProcessor(
                onAlpha = { alphaThread.set(Thread.currentThread().name) },
                onComposite = { bg ->
                    compositeThreads.add(Thread.currentThread().name)
                    if (bg == blue) {
                        firstSwatchStarted.countDown()
                        releaseFirstSwatch.await(2, TimeUnit.SECONDS)
                    }
                },
            )

            val controller = MatteController(
                scope = scope,
                initialBg = white,
                engineFactory = { fakeEngine },
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
            )

            scope.launch { controller.initialize() }.join()
            assertTrue(controller.isReady)

            val src = makeSourceBitmap()
            val photoJob = withContext(mainDispatcher) {
                controller.onPhotoSelected {
                    decodeThread.set(Thread.currentThread().name)
                    src
                }
            }
            assertNotNull(photoJob)
            photoJob!!.join()

            assertTrue("Expected test-default thread, got: ${decodeThread.get()}", decodeThread.get().startsWith("test-default"))
            assertTrue("Expected test-default thread, got: ${alphaThread.get()}", alphaThread.get().startsWith("test-default"))
            assertEquals(1, compositeThreads.size)
            assertTrue("Expected test-default thread, got: ${compositeThreads[0]}", compositeThreads[0].startsWith("test-default"))
            assertNotNull(controller.result)

            // Rapidly tap Blue -> Sky -> Red while Blue is still running
            val blueJob = withContext(mainDispatcher) { controller.onSelectBackground(blue) }
            assertEquals(blue, controller.selectedBg)
            assertTrue("First swatch composite did not start", firstSwatchStarted.await(2, TimeUnit.SECONDS))

            val skyJob = withContext(mainDispatcher) { controller.onSelectBackground(sky) }
            assertEquals(sky, controller.selectedBg)

            val redJob = withContext(mainDispatcher) { controller.onSelectBackground(red) }
            assertEquals(red, controller.selectedBg)

            releaseFirstSwatch.countDown()
            blueJob?.join()
            skyJob?.join()
            redJob?.join()

            assertTrue("Blue job should be cancelled", blueJob!!.isCancelled)
            assertTrue("Sky job should be cancelled", skyJob!!.isCancelled)
            assertFalse("Red job should complete normally", redJob!!.isCancelled)
            assertTrue("All composite calls must run on test-default, got: $compositeThreads", compositeThreads.all { it.startsWith("test-default") })

            // Verify final displayed bitmap matches the last tapped swatch (Red)
            val expectedRed = MatteEngine.composite(src, floatArrayOf(0.0f, 0.5f, 0.75f, 1.0f), red)
            val expectedPx = IntArray(4).also { expectedRed.getPixels(it, 0, 2, 0, 0, 2, 2) }
            val actualPx = IntArray(4).also { controller.result!!.getPixels(it, 0, 2, 0, 0, 2, 2) }
            assertEquals(expectedPx.toList(), actualPx.toList())

            controller.dispose()?.join()
        } finally {
            scope.cancel()
            mainDispatcher.close()
            ioDispatcher.close()
            defaultDispatcher.close()
        }
        }
    }

    @Test
    fun disposeWaitsForActiveAlphaBeforeClosingAndHandlesInFlightInit() {
        runBlocking {
        val mainDispatcher = newNamedDispatcher("test-main")
        val ioDispatcher = newNamedDispatcher("test-io")
        val defaultDispatcher = newNamedDispatcher("test-default")
        val scope = CoroutineScope(SupervisorJob() + mainDispatcher)
        try {
            // 1. Dispose while engine.alpha() is actively running must NOT race close() with alpha()
            val alphaStarted = CountDownLatch(1)
            val releaseAlpha = CountDownLatch(1)
            val alphaActive = AtomicBoolean(false)
            val closedWhileAlphaActive = AtomicBoolean(false)

            val engineDuringAlpha = FakeMatteProcessor(
                onAlpha = {
                    alphaActive.set(true)
                    alphaStarted.countDown()
                    releaseAlpha.await(2, TimeUnit.SECONDS)
                    alphaActive.set(false)
                },
                onClose = {
                    if (alphaActive.get()) closedWhileAlphaActive.set(true)
                },
            )

            val controller = MatteController(
                scope = scope,
                initialBg = 0xFFFFFFFF.toInt(),
                engineFactory = { engineDuringAlpha },
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
            )
            scope.launch { controller.initialize() }.join()

            val src = makeSourceBitmap()
            withContext(mainDispatcher) { controller.onPhotoSelected { src } }
            assertTrue("Alpha did not start", alphaStarted.await(2, TimeUnit.SECONDS))

            val disposeJob = withContext(mainDispatcher) { controller.dispose() }
            // Give cleanup coroutine a moment to prove it is waiting for alpha to finish
            Thread.sleep(50)
            assertEquals("Engine must not close while alpha is still running", 0, engineDuringAlpha.closeCount.get())

            releaseAlpha.countDown()
            disposeJob?.join()
            assertFalse("close() raced with active alpha()", closedWhileAlphaActive.get())
            assertEquals(1, engineDuringAlpha.closeCount.get())

            // 2. Dispose while initialization is still in flight closes the engine cleanly
            val initStarted = CountDownLatch(1)
            val releaseInit = CountDownLatch(1)
            val engineDuringInit = FakeMatteProcessor()

            val initController = MatteController(
                scope = scope,
                initialBg = 0xFFFFFFFF.toInt(),
                engineFactory = {
                    MatteEngine.createSafelyOnDispatcher(ioDispatcher) {
                        initStarted.countDown()
                        releaseInit.await(2, TimeUnit.SECONDS)
                        engineDuringInit
                    }
                },
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
            )

            val initJob = scope.launch { initController.initialize() }
            assertTrue("Init did not start", initStarted.await(2, TimeUnit.SECONDS))

            val initDisposeJob = withContext(mainDispatcher) { initController.dispose() }
            releaseInit.countDown()
            initJob.join()
            initDisposeJob?.join()

            assertEquals("Engine created during cancelled init must be closed", 1, engineDuringInit.closeCount.get())
        } finally {
            scope.cancel()
            mainDispatcher.close()
            ioDispatcher.close()
            defaultDispatcher.close()
        }
        }
    }

    private class FakeMatteProcessor(
        private val onAlpha: () -> Unit = {},
        private val onComposite: (Int?) -> Unit = {},
        private val onClose: () -> Unit = {},
    ) : MatteProcessor {
        val closeCount = AtomicInteger(0)

        override fun alpha(src: Bitmap): FloatArray {
            onAlpha()
            return floatArrayOf(0.0f, 0.5f, 0.75f, 1.0f)
        }

        override fun composite(src: Bitmap, alpha: FloatArray, bg: Int?): Bitmap {
            onComposite(bg)
            return MatteEngine.composite(src, alpha, bg)
        }

        override fun close() {
            onClose()
            closeCount.incrementAndGet()
        }
    }
}
