package np.nepmatte

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val Backgrounds = listOf("White" to 0xFFFFFFFF.toInt(), "Blue" to 0xFF1C4ABE.toInt(), "Sky" to 0xFF6EA0EB.toInt(), "Red" to 0xFFC81419.toInt())

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { MaterialTheme { Surface(Modifier.fillMaxSize()) { MatteScreen() } } }
    }
}

@Composable
fun MatteScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val engine = remember { MatteEngine(ctx) }            // choose S0/S1/S2 asset by device class in production
    DisposableEffect(Unit) { onDispose { engine.close() } }
    var source by remember { mutableStateOf<Bitmap?>(null) }
    var alpha by remember { mutableStateOf<FloatArray?>(null) }
    var bg by remember { mutableStateOf(Backgrounds[0].second) }
    var result by remember { mutableStateOf<Bitmap?>(null) }
    var info by remember { mutableStateOf("Pick a student photo") }

    fun redraw() { val s = source; val a = alpha; if (s != null && a != null) result = engine.composite(s, a, bg) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            info = "Removing background..."
            val t0 = System.nanoTime()
            val (bmp, a) = withContext(Dispatchers.Default) {
                val src = ImageDecoder.decodeBitmap(ImageDecoder.createSource(ctx.contentResolver, uri)) { d, _, _ ->
                    d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE; d.setTargetSampleSize(2)   // cap decode size on low-RAM phones
                }
                src to engine.alpha(src)
            }
            source = bmp; alpha = a; redraw()
            info = "Done in ${(System.nanoTime() - t0) / 1_000_000} ms (on-device)"
        }
    }

    Column(Modifier.padding(16.dp).fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("NepMatte", style = MaterialTheme.typography.headlineSmall)
        Text(info, style = MaterialTheme.typography.bodySmall)
        Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
            result?.let { Image(it.asImageBitmap(), contentDescription = "result", modifier = Modifier.fillMaxHeight()) }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Backgrounds.forEach { (name, c) ->
                Box(Modifier.size(40.dp).clip(CircleShape).background(Color(c)).border(2.dp, if (bg == c) Color.Black else Color.LightGray, CircleShape)
                    .clickable { bg = c; redraw() })
            }
        }
        Button(onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) { Text("Choose photo") }
    }
}
